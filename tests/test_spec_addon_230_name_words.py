"""SPEC-ADDON-230: a candidate that is a word of the file's own name is not suggested.
Invariants I1 to I4.

Real search DB and real ``suggested_tags`` / ``rejected_tags`` rows; the core DB is the
stand-in of ``ai_tag_index_db`` with a ``title`` column (``ai_tag_name_db``). The worker
is driven through ``AutoTagsWorker._process_file`` and nothing else: the spec names no
function of the word builder, so the rule is measured by what the row ends up holding.
Only the seams below the channels (CLIP scoring, TF-IDF keywords, the k-NN neighbour
lookup) and the LLM are replaced, and a fake honours the count it is asked for.
"""

from __future__ import annotations

import logging

import pytest

from app.workers import auto_tags as at
from tests.ai_tag_name_db import (  # noqa: F401
    DRIVE, FILE, TagCandidates, llm_returning, named, rw, run_worker_through_channels,
    run_worker_with_candidates, stub_channels, warnings_naming, world, search_index,
)

# ---------------------------------------------------------------------------
# I1 and I2: what counts as a name word
# ---------------------------------------------------------------------------

# (id, core path, core title, candidates the channels produced, what the row keeps)
NAME_RULE = [
    pytest.param(
        "旅行/京都/金閣寺.mp4", None, ["京都", "金閣寺", "旅行", "海"], ["海"],
        id="folders-and-file-name-of-the-spec-example",
    ),
    pytest.param(
        "party.mp4", None, ["party", "art", "part", "arty"], ["art", "part", "arty"],
        id="a-word-inside-a-name-word-is-kept",
    ),
    pytest.param(
        "category.mp4", None, ["cat", "category", "gory"], ["cat", "gory"],
        id="a-name-word-containing-the-candidate-does-not-drop-it",
    ),
    pytest.param(
        "clip.mp4", "おでかけ子ザメ", ["おでかけ子ザメ", "子ザメ", "おでかけ", "ザメ"],
        ["子ザメ", "おでかけ", "ザメ"],
        id="a-whole-run-of-the-title-drops-and-part-of-a-run-is-kept",
    ),
    pytest.param(
        "summer_trip-2024.mp4", None,
        ["summer", "trip", "2024", "summer_trip-2024", "summer_trip", "trip-2024",
         "summer trip"],
        ["summer_trip", "trip-2024", "summer trip"],
        id="underscore-and-hyphen-end-a-run",
    ),
    pytest.param(
        "report.final.pdf", None, ["report.final", "report", "final", "pdf", "final.pdf"],
        ["pdf", "final.pdf"],
        id="only-the-last-extension-is-cut",
    ),
    pytest.param(
        "README", None, ["readme", "read", "me"], ["read", "me"],
        id="a-file-name-without-an-extension-is-a-whole-component",
    ),
    pytest.param(
        "ＡＢＣ/clip.mp4", None, ["abc", "ABC", "ａｂｃ", "xyz"], ["xyz"],
        id="nfkc-full-width-folder",
    ),
    pytest.param(
        "ﾊﾟｰﾃｨｰ/clip.mp4", None, ["パーティー", "other"], ["other"],
        id="nfkc-half-width-katakana-folder",
    ),
    pytest.param(
        "Straße/clip.mp4", None, ["STRASSE", "strasse", "Straße", "other"], ["other"],
        id="case-folding-not-lower-casing",
    ),
    pytest.param(
        "party.mp4", None, [" Party ", "PARTY", "art"], ["art"],
        id="candidate-is-trimmed-and-case-folded",
    ),
    pytest.param(
        "2024/trip.mp4", None, ["2024", "24", "trip", "2024trip"], ["24", "2024trip"],
        id="numbers-make-runs",
    ),
    pytest.param(
        "New York/clip.mp4", None, ["new york", "new", "york", "newyork", "York City"],
        ["newyork", "York City"],
        id="a-space-ends-a-run-and-the-whole-component-is-a-word",
    ),
    pytest.param(
        "v1.2/clip.mp4", None, ["v1.2", "v1", "2", "v1.2.3"], ["v1.2.3"],
        id="a-dot-inside-a-folder-name-ends-a-run",
    ),
    pytest.param(
        "clip.mp4", "Summer Trip 2024",
        ["summer trip 2024", "summer", "trip", "2024", "summer trip"], ["summer trip"],
        id="title-words",
    ),
    pytest.param(
        "clip.mp4", "Vol.2: Kyoto", ["vol.2: kyoto", "vol", "2", "kyoto", "vol.2"],
        ["vol.2"],
        id="title-with-punctuation",
    ),
    pytest.param(
        "a1/b2/c3/d4.mp4", None, ["a1", "b2", "c3", "d4", "e5"], ["e5"],
        id="every-folder-of-a-deep-path",
    ),
    pytest.param(
        "clip.mp4", None, ["clip", "title", "null", "none"], ["title", "null", "none"],
        id="no-folders-and-a-null-title-add-only-the-file-name",
    ),
    pytest.param(
        "clip.mp4", None, ["clip", DRIVE, "drives", FILE], [DRIVE, "drives", FILE],
        id="drive-name-indexed-path-and-id-are-not-name-words",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "title", "produced", "kept"), NAME_RULE)
async def test_spec_addon_230_i1_i2_a_name_word_is_dropped_and_nothing_else(
    monkeypatch, rw, use_llm, path, title, produced, kept,
):
    """SPEC-ADDON-230 I1 and I2: whole normalized words only, no vocabulary."""
    named(rw, FILE, path, title)
    core_before = rw.core.snapshot()

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm, TagCandidates(clip=produced, tfidf=[]),
    )

    assert rw.row(FILE) == (kept, "pending")
    assert rw.rej.all() == set()
    assert rw.core.snapshot() == core_before
    assert rw.core.writes() == []


@pytest.mark.asyncio
async def test_spec_addon_230_i1_the_core_title_is_read_and_the_indexed_title_is_not(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 I1 and Checked-no-action: the name search reads core, and the
    indexed title is refreshed only when a file moves."""
    named(rw, FILE, "clip.mp4", "fresh", indexed_title="stale")

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm, TagCandidates(clip=["stale", "fresh", "other"], tfidf=[]),
    )

    assert rw.row(FILE) == (["stale", "other"], "pending")


@pytest.mark.asyncio
async def test_spec_addon_230_i1_the_core_path_is_read_and_the_indexed_path_is_not(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 I1: the indexed ``file_path`` is absolute and names the drive's
    mount; the core path is drive-relative."""
    named(rw, FILE, "旅行/clip.mp4")
    rw.index.sql(
        "UPDATE indexed_files SET filename = 'other.mp4', "
        "file_path = '/drives/family/elsewhere/other.mp4' WHERE file_id = :f",
        f=FILE,
    )

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm,
        TagCandidates(clip=["旅行", "clip", "elsewhere", "other"], tfidf=[]),
    )

    assert rw.row(FILE) == (["elsewhere", "other"], "pending")


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["knn", "clip", "tfidf"])
async def test_spec_addon_230_i1_a_name_word_is_dropped_whichever_channel_produced_it(
    monkeypatch, rw, use_llm, channel,
):
    """SPEC-ADDON-230 I1."""
    named(rw, FILE, "京都/clip.mp4")
    produced = TagCandidates(**{
        "clip": [], "tfidf": [], "knn": [], channel: ["京都", "sunset"],
    })

    await run_worker_with_candidates(monkeypatch, rw, use_llm, produced)

    assert rw.row(FILE) == (["sunset"], "pending")


@pytest.mark.asyncio
async def test_spec_addon_230_i1_a_name_word_the_llm_returned_is_dropped(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 item 1.3: the final filter covers the LLM's output."""
    named(rw, FILE, "京都/金閣寺.mp4")

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm, TagCandidates(clip=["sunset"], tfidf=[]),
        llm=llm_returning(["京都", "Sunset", "金閣寺", "ocean"]),
    )

    assert rw.row(FILE) == (["Sunset", "ocean"], "pending")


@pytest.mark.asyncio
async def test_spec_addon_230_item_7_a_tfidf_name_word_is_not_a_reference_for_the_llm(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 item 7: the LLM's reference candidates are the channels' output,
    so a name word of TF-IDF no longer reaches the prompt."""
    named(rw, FILE, "kyotoword/clip.md")
    stub_channels(monkeypatch, tfidf=["kyotoword", "otherword"])
    prompts: list[str] = []

    await run_worker_through_channels(
        monkeypatch, rw, use_llm, llm=llm_returning(["otherword"], prompts),
    )

    assert len(prompts) == 1
    assert "otherword" in prompts[0]
    assert "kyotoword" not in prompts[0]


@pytest.mark.asyncio
async def test_spec_addon_230_i1_a_rejection_and_a_name_word_are_both_dropped_and_only_the_rejection_is_recorded(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 I1 with SPEC-ADDON-226 I3: the filter writes nothing to
    ``rejected_tags``, so a name word does not become a vote against the tag."""
    named(rw, FILE, "京都/clip.mp4")
    rw.rej.add(FILE, "beach")

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm,
        TagCandidates(clip=["京都", "beach", "sunset"], tfidf=[]),
    )

    assert rw.row(FILE) == (["sunset"], "pending")
    assert rw.rej.all() == {(FILE, "beach")}


@pytest.mark.asyncio
async def test_spec_addon_230_failure_when_every_candidate_is_a_name_word_no_row_is_written(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 Failure cases: as when every candidate is rejected. The file is
    left without a row and no rejection is recorded."""
    named(rw, FILE, "京都/金閣寺.mp4", "旅行")

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm,
        TagCandidates(clip=["京都"], tfidf=["金閣寺"], knn=["旅行"]),
    )

    assert rw.row(FILE) is None
    assert rw.rej.all() == set()
    assert rw.rows() == {}


# ---------------------------------------------------------------------------
# I3: a name word does not take a place from another candidate
# ---------------------------------------------------------------------------

NAMES = ["w1", "w2", "w3", "w4"]
OTHERS = [f"o{n:02d}" for n in range(1, 13)]


def _four_name_words(rw, mime_type):
    """Four distinct normalized name words: two folders, the file name and the title."""
    named(rw, FILE, "w1/w2/w3.mp4", "w4", mime_type=mime_type)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["clip", "tfidf", "knn"])
async def test_spec_addon_230_i3_each_channel_drops_name_words_before_its_cut(
    monkeypatch, rw, use_llm, channel,
):
    """SPEC-ADDON-230 I3: with four name words ranked above twelve others, the ten
    others still fill the row, as a rejection leaves room (SPEC-ADDON-226 I3)."""
    _four_name_words(rw, "text/markdown" if channel == "tfidf" else "video/mp4")
    ranked = NAMES + OTHERS
    stub_channels(monkeypatch, **{channel: ranked})

    await run_worker_through_channels(monkeypatch, rw, use_llm)

    assert rw.row(FILE) == (OTHERS[:10], "pending")
    assert rw.rej.all() == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["clip", "tfidf", "knn"])
async def test_spec_addon_230_i3_name_words_and_rejections_each_leave_room(
    monkeypatch, rw, use_llm, channel,
):
    """SPEC-ADDON-230 I3 with SPEC-ADDON-226 I3: the room for the two adds up."""
    _four_name_words(rw, "text/markdown" if channel == "tfidf" else "video/mp4")
    rw.rej.add(FILE, "o01")
    rw.rej.add(FILE, "o02")
    stub_channels(monkeypatch, **{channel: NAMES + OTHERS})

    await run_worker_through_channels(monkeypatch, rw, use_llm)

    assert rw.row(FILE) == (OTHERS[2:12], "pending")


@pytest.mark.asyncio
async def test_spec_addon_230_i3_a_name_word_leaves_room_for_the_next_knn_candidate(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 I3 through the real k-NN function: ``tag_knn`` is asked for more
    and its output for given arguments is its own. The seams are the ones
    ``test_tag_knn`` stubs; the worker reads the real ``rejected_tags`` table."""
    import numpy as np

    from app.workers import tag_knn

    named(rw, FILE, "t00/t01.mp4", mime_type="video/mp4")
    neighbours = [(f"n{i:02d}", 0.99 - 0.01 * i) for i in range(14)]
    names = [f"t{j:02d}" for j in range(12)]
    tags_by_file = {
        fid: [name for j, name in enumerate(names) if i <= 13 - j]
        for i, (fid, _sim) in enumerate(neighbours)
    }
    monkeypatch.setattr(
        tag_knn, "_average_clip_vector",
        lambda fid, vectors=None: np.array([1.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(tag_knn, "_query_nearest_file_ids", lambda q, src, k, drive: neighbours)
    monkeypatch.setattr(tag_knn, "_load_tags_for_files", lambda ids, drive: tags_by_file)
    monkeypatch.setattr(at, "load_file_clip_vectors", lambda file_id: [])
    monkeypatch.setattr(at, "score_file_concepts", lambda *a, **k: [])
    monkeypatch.setattr(at, "get_tfidf_keywords_for_file", lambda *a, **k: [])

    await run_worker_through_channels(monkeypatch, rw, use_llm)

    assert rw.row(FILE) == ([f"t{j:02d}" for j in range(2, 12)], "pending")


# ---------------------------------------------------------------------------
# I4: core cannot be read
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["raises", "tables-missing", "no-row"])
async def test_spec_addon_230_i4_without_the_core_row_the_worker_generates_as_before(
    monkeypatch, rw, use_llm, caplog, failing,
):
    """SPEC-ADDON-230 I4 and Failure cases: the suggestions are written with the name
    word in them, a warning is logged, and nothing else is written."""
    named(rw, FILE, "京都/clip.mp4", core_row=failing != "no-row")
    if failing != "no-row":
        rw.core.mode = failing
    caplog.set_level(logging.WARNING)

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm, TagCandidates(clip=["京都", "clip", "sunset"], tfidf=[]),
    )

    assert rw.row(FILE) == (["京都", "clip", "sunset"], "pending")
    assert rw.rej.all() == set()
    assert rw.core.writes() == []
    assert [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and r.name.startswith("app")
    ]


@pytest.mark.asyncio
async def test_spec_addon_230_i4_the_name_rule_applies_once_the_core_row_can_be_read(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-230 I4: the control for the failure cases above, same candidates."""
    named(rw, FILE, "京都/clip.mp4")

    await run_worker_with_candidates(
        monkeypatch, rw, use_llm, TagCandidates(clip=["京都", "clip", "sunset"], tfidf=[]),
    )

    assert rw.row(FILE) == (["sunset"], "pending")
