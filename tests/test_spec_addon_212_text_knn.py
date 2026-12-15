"""SPEC-ADDON-212 items 1-4, I1, I2, I3, and the revised SPEC-ADDON-203 I2 and
SPEC-ADDON-025 I5 / I6: on a keyed ``vec_text`` the text channel of ``search()``, the
image query's documents leg and Ask's coarse retrieval read only the request drive's
rows.

Rows are unit vectors, so a row at L2 distance ``d`` from the query scores
``1 - d^2 / 2``. ``hand_key`` puts the table in the keyed state the spec defines, so
each test fails on its own assertion until the KNNs carry the drive.
"""

from __future__ import annotations

import dataclasses

import pytest

import app.database as database
from app import search as search_mod
from app.config import SearchConfig
from app.rag import coarse_retriever as cr_mod
from tests.frame_text_split_db import TEXT_PARTITIONS, set_mixed, set_split
from tests.search_endpoint_db import (  # noqa: F401
    api,
    patch_everywhere,
    search_index,
)
from tests.text_drive_db import (
    AUDIO,
    DOC,
    HOME,
    NULL,
    OTHER,
    PICTURE,
    THIRD,
    VIDEO,
    Texts,
    distance,
    hand_key,
    is_keyed,
    score_at,
    unkey,
)
from tests.vec_partition_db import at_distance, unit

RRF_CANDIDATES = 50
MARKER_STATES = ["split", "no-marker"]

PERMISSIVE = dict(score_gap_threshold=0.0, min_score_text=-1.0, score_cutoff_margin=10.0)


def _use_search_config(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**kwargs)),
    )


def _enter(index, state: str) -> None:
    (set_split if state == "split" else set_mixed)(index)


def _scores(matches) -> dict[str, float]:
    return {m.embedding_id: m.score for m in matches}


def _channel(index, limit, *, drive=HOME, **kwargs) -> dict[str, float]:
    return _scores(search_mod._vector_search_text(
        unit(index.dim("vec_text"), 0), limit, mode="precision", drive=drive, **kwargs,
    ))


@pytest.fixture()
def embedded(search_index, monkeypatch):  # noqa: F811
    patch_everywhere(
        monkeypatch, "embed_query", lambda *_a, **_k: unit(search_index.dim("vec_text"), 0),
    )
    patch_everywhere(
        monkeypatch, "embed_text_clip",
        lambda *_a, **_k: unit(search_index.dim("vec_clip"), 0),
    )
    return search_index


def _result_ids(response) -> list[str]:
    return [r.file_id if not isinstance(r, dict) else r["file_id"] for r in response.results]


# Own rows of the request drive, each in a text partition: (etype, mime, distance).
OWN = [
    ("whisper", VIDEO, 0.40),
    ("metadata", VIDEO, 0.41),
    ("text_content", DOC, 0.42),
    ("whisper", VIDEO, 0.43),
    ("tfidf_keywords", VIDEO, 0.44),
    ("text_content", DOC, 0.45),
    ("metadata", DOC, 0.46),
    ("vision_description", PICTURE, 0.47),
    ("whisper", AUDIO, 0.48),
    ("text_content", DOC, 0.49),
    ("whisper", VIDEO, 0.50),
    ("metadata", VIDEO, 0.51),
]


def _crowd(texts: Texts, n_per_partition: int, *, axis0: int, prefix: str,
           near: float = 0.05, **row_kwargs) -> None:
    """``n_per_partition`` rows in every text partition, all nearer than ``OWN``."""
    mime_for = {"vision_description": PICTURE, "text_content": DOC}
    i = 0
    for etype in TEXT_PARTITIONS:
        for j in range(n_per_partition):
            texts.row(
                f"{prefix}_{etype}_{j // 10}", etype,
                at_distance(texts.dim, near + 0.0005 * j, axis0 + i),
                mime=mime_for.get(etype, VIDEO), **row_kwargs,
            )
            i += 1


# ---------------------------------------------------------------------------
# I2 / item 1 / revised SPEC-ADDON-203 I2 and SPEC-ADDON-025 I6: the text channel's
# depth counts the request drive's rows only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [1, 5, 12, 30])
@pytest.mark.parametrize("state", MARKER_STATES)
def test_spec_addon_212_i2_the_text_channel_with_a_drive_takes_the_drives_own_nearest_rows(
    search_index, monkeypatch, state, limit,  # noqa: F811
):
    """Another drive's rows, and the drive's own rows with a NULL row drive, are nearer
    than every own row in every text partition, more of them than ``limit``."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    _enter(search_index, state)
    hand_key(search_index)
    t = Texts(search_index)
    own = {}
    for i, (etype, mime, d) in enumerate(OWN):
        own[t.row(f"own{i}", etype, at_distance(t.dim, d, 10 + i), mime=mime)] = score_at(d)
    _crowd(t, limit + 5, axis0=1000, drive=OTHER, prefix="other")
    _crowd(t, limit + 5, axis0=3000, row_drive=NULL, prefix="nullhome")
    t.commit()

    got = _channel(search_index, limit)

    nearest = sorted(own, key=lambda e: -own[e])[:limit]
    assert set(got) == set(nearest)
    for emb in nearest:
        assert got[emb] == pytest.approx(own[emb], abs=1e-4)


@pytest.mark.parametrize("state", MARKER_STATES)
def test_spec_addon_212_i2_a_drive_with_no_text_rows_gets_no_text_candidates(
    search_index, monkeypatch, state,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    _enter(search_index, state)
    hand_key(search_index)
    t = Texts(search_index)
    _crowd(t, 3, axis0=1000, drive=OTHER, prefix="other")
    t.commit()

    assert _channel(search_index, 10, drive=THIRD) == {}
    assert _channel(search_index, 10, drive=OTHER)


@pytest.mark.parametrize("state", MARKER_STATES)
def test_spec_addon_212_item_4_the_unkeyed_state_and_a_call_without_a_drive_keep_todays_all_drive_knn(
    search_index, monkeypatch, state,  # noqa: F811
):
    """The same rows in both states: keyed with a drive, the drive's own nearest;
    unkeyed with a drive, and keyed without one, every drive's nearest as before."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    _enter(search_index, state)
    limit = 5
    t = Texts(search_index)
    own = {}
    for i, (etype, mime, d) in enumerate(OWN):
        own[t.row(f"own{i}", etype, at_distance(t.dim, d, 10 + i), mime=mime)] = score_at(d)
    _crowd(t, limit + 5, axis0=1000, drive=OTHER, prefix="other")
    t.commit()

    keyed_with_drive = _channel(search_index, limit)
    keyed_without_drive = _channel(search_index, limit, drive=None)
    unkey(search_index)
    unkeyed_with_drive = _channel(search_index, limit)
    unkeyed_without_drive = _channel(search_index, limit, drive=None)

    assert set(keyed_with_drive) == set(sorted(own, key=lambda e: -own[e])[:limit])
    assert unkeyed_with_drive == unkeyed_without_drive
    assert keyed_without_drive == unkeyed_without_drive
    assert not set(unkeyed_without_drive) & set(own)


@pytest.mark.parametrize("state", MARKER_STATES)
def test_spec_addon_212_i2_a_file_constraint_keeps_todays_sql_and_finds_null_and_stale_rows(
    search_index, monkeypatch, state,  # noqa: F811
):
    """The scoped path carries no drive: a constrained file's row with a NULL or a
    stale row drive is still a candidate in the keyed state."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    _enter(search_index, state)
    hand_key(search_index)
    t = Texts(search_index)
    null_row = t.row("nullfile", "whisper", at_distance(t.dim, 0.20, 1), mime=VIDEO,
                     row_drive=NULL)
    stale_row = t.row("stalefile", "text_content", at_distance(t.dim, 0.25, 2),
                      row_drive=THIRD)
    plain_row = t.row("plainfile", "metadata", at_distance(t.dim, 0.30, 3), mime=VIDEO)
    t.row("outside", "whisper", at_distance(t.dim, 0.10, 4), mime=VIDEO)
    t.commit()

    got = _channel(search_index, 10,
                   file_id_constraint=["nullfile", "stalefile", "plainfile"])

    assert set(got) == {null_row, stale_row, plain_row}


# ---------------------------------------------------------------------------
# I3: the text channel of search() matches an index of the drive's own files
# ---------------------------------------------------------------------------


def _own_documents(t: Texts, scores) -> None:
    for i, s in enumerate(scores):
        t.row(f"d{i}", "text_content", at_distance(t.dim, distance(s), 10 + i),
              chunk_index=0)


@pytest.mark.parametrize("state", MARKER_STATES)
def test_spec_addon_212_i3_another_drives_flat_crowd_changes_neither_the_candidates_nor_the_flat_set_decision(
    search_index, embedded, monkeypatch, state,  # noqa: F811
):
    """60 rows of another drive, flat and nearer than everything, more than
    ``rrf_candidates``: judged with them, the drive's standout would be discarded."""
    _use_search_config(
        monkeypatch, score_gap_threshold=0.02, min_score_text=-1.0, score_cutoff_margin=0.10,
    )
    _enter(search_index, state)
    hand_key(search_index)
    t = Texts(search_index)
    _own_documents(t, [0.95, 0.80, 0.79, 0.78, 0.77, 0.76, 0.75, 0.74, 0.73, 0.72])
    t.commit()
    alone = _result_ids(search_mod.search("budget", drive=HOME))
    assert alone

    for i in range(RRF_CANDIDATES + 10):
        t.row(f"o{i // 5}", "text_content", at_distance(t.dim, distance(0.97 - 1e-5 * i), 500 + i),
              drive=OTHER, chunk_index=i)
    t.commit()

    assert _result_ids(search_mod.search("budget", drive=HOME)) == alone


@pytest.mark.parametrize("state", MARKER_STATES)
def test_spec_addon_212_i3_another_drives_nearer_rows_do_not_take_the_drives_text_matches(
    search_index, embedded, monkeypatch, state,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    _enter(search_index, state)
    hand_key(search_index)
    t = Texts(search_index)
    for i, (etype, mime, d) in enumerate(OWN):
        t.row(f"own{i}", etype, at_distance(t.dim, d, 10 + i), mime=mime)
    t.commit()
    alone = _result_ids(search_mod.search("budget", drive=HOME))
    assert alone

    _crowd(t, RRF_CANDIDATES + 10, axis0=1000, drive=OTHER, prefix="other")
    t.commit()

    assert _result_ids(search_mod.search("budget", drive=HOME)) == alone


# ---------------------------------------------------------------------------
# I1 / states: a stale or NULL row drive can hide a file, never show another's
# ---------------------------------------------------------------------------


def test_spec_addon_212_i1_search_returns_only_the_drives_active_files_and_null_rows_wait_for_the_repair(
    search_index, embedded, monkeypatch,  # noqa: F811
):
    from app.indexer import repair_unkeyed_vec_rows

    _use_search_config(monkeypatch, **PERMISSIVE)
    hand_key(search_index)
    t = Texts(search_index)
    t.row("stale_other", "text_content", at_distance(t.dim, 0.10, 1), drive=OTHER,
          row_drive=HOME)
    t.row("inactive_home", "text_content", at_distance(t.dim, 0.11, 2), active=False)
    t.row("null_home", "text_content", at_distance(t.dim, 0.12, 3), row_drive=NULL)
    t.row("own", "text_content", at_distance(t.dim, 0.30, 4))
    t.commit()

    before = _result_ids(search_mod.search("budget", drive=HOME))

    assert before == ["own"]
    assert "stale_other" not in _result_ids(search_mod.search("budget", drive=OTHER))

    repair_unkeyed_vec_rows()

    after = _result_ids(search_mod.search("budget", drive=HOME))
    assert after == ["null_home", "own"]


# ---------------------------------------------------------------------------
# Item 1: /search/compare passes its drive
# ---------------------------------------------------------------------------


def test_spec_addon_212_item_1_search_compare_counts_only_the_drives_text_vector_rows(
    api, search_index, embedded, monkeypatch,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    hand_key(search_index)
    t = Texts(search_index)
    for i in range(3):
        t.row(f"own{i}", "text_content", at_distance(t.dim, 0.40 + 0.01 * i, 10 + i))
    t.commit()

    def text_vector_count():
        response = api("/search/compare", {"q": "budget"}, drive=HOME)
        assert response.status_code == 200, response.text
        return response.json()["source_counts"]["text_vector"]

    alone = text_vector_count()
    assert alone == 3

    _crowd(t, RRF_CANDIDATES + 10, axis0=1000, drive=OTHER, prefix="other")
    t.commit()

    assert text_vector_count() == alone


# ---------------------------------------------------------------------------
# Item 2 / I1 / I2: the image query's documents leg
# ---------------------------------------------------------------------------


def _documents_leg(index, drive=HOME) -> list[tuple]:
    vec = unit(index.dim("vec_text"), 0).tobytes()
    return [
        (key, round(score, 6))
        for key, score in search_mod._drive_text_neighbours(database._search_engine, vec, drive)
    ]


def test_spec_addon_212_item_2_the_documents_leg_finds_the_drives_documents_behind_another_drives_crowd(
    search_index,
):
    """4,200 document chunks of another drive, nearer than the drive's own: more than
    sqlite-vec's largest ``k``, so only a KNN constrained to the drive reaches them.
    A stale row of another drive's file and a NULL-drive row of the drive change
    nothing."""
    hand_key(search_index)
    t = Texts(search_index)
    for i in range(4):
        t.row(f"d{i}", "text_content", at_distance(t.dim, 0.40 + 0.02 * i, i), chunk_index=0)
    t.commit()
    alone = _documents_leg(search_index)
    assert len(alone) == 4, alone

    for i in range(4_200):
        t.row(f"o{i // 50}", "text_content", at_distance(t.dim, 0.02 + 0.3 * i / 4_200, 10_000 + i),
              drive=OTHER, chunk_index=i)
    t.row("stale_other", "text_content", at_distance(t.dim, 0.01, 9_000), drive=OTHER,
          row_drive=HOME, chunk_index=0)
    t.row("null_home", "text_content", at_distance(t.dim, 0.01, 9_001), row_drive=NULL,
          chunk_index=0)
    t.commit()

    assert _documents_leg(search_index) == alone


# ---------------------------------------------------------------------------
# Item 3 / I1 / I2 / revised SPEC-ADDON-025 I5: Ask's coarse retrieval
# ---------------------------------------------------------------------------


@pytest.fixture()
def coarse_query(search_index, monkeypatch):  # noqa: F811
    dim = search_index.dim("vec_text")
    monkeypatch.setattr(cr_mod, "embed_query", lambda *_a, **_k: unit(dim, 0))
    hand_key(search_index)
    return search_index


def _over_fetch(top_k):
    return max(top_k * 50, 500)


@pytest.mark.asyncio
async def test_spec_addon_212_item_3_coarse_retrieval_shortlists_the_drives_metadata_behind_another_drives_crowd(
    coarse_query,
):
    top_k = 5
    t = Texts(coarse_query)
    for i in range(_over_fetch(top_k) + 10):
        t.row(f"x{i}", "metadata", at_distance(t.dim, 0.05 + 0.1 * i / 600, 1000 + i),
              mime=VIDEO, drive=OTHER)
    t.row("stale_other", "metadata", at_distance(t.dim, 0.04, 1), mime=VIDEO, drive=OTHER,
          row_drive=HOME)
    t.row("null_home", "metadata", at_distance(t.dim, 0.04, 2), mime=VIDEO, row_drive=NULL)
    t.row("inactive_home", "metadata", at_distance(t.dim, 0.04, 3), mime=VIDEO, active=False)
    t.row("m0", "metadata", at_distance(t.dim, 0.30, 4), mime=VIDEO)
    t.row("m1", "metadata", at_distance(t.dim, 0.35, 5), mime=VIDEO)
    t.commit()

    result = await cr_mod.coarse_retrieve("q", drive=HOME, top_k=top_k)

    assert result.file_ids == ("m0", "m1")
    assert list(result.scores) == pytest.approx([score_at(0.30), score_at(0.35)], abs=1e-4)


@pytest.mark.asyncio
async def test_spec_addon_212_item_3_coarse_retrieval_reads_exactly_the_over_fetch_nearest_rows_of_the_drive(
    coarse_query,
):
    """``over_fetch - 1`` metadata rows of one file of the drive, then two more files:
    the first is the ``over_fetch``-th row of the drive and is reached, the second is
    not. Another drive's rows, nearer than all, take no slot."""
    top_k = 10
    k = _over_fetch(top_k)
    t = Texts(coarse_query)
    for i in range(k + 20):
        t.row(f"x{i // 50}", "metadata", at_distance(t.dim, 0.02 + 0.05 * i / k, 5000 + i),
              mime=VIDEO, drive=OTHER)
    for i in range(k - 1):
        t.row("many", "metadata", at_distance(t.dim, 0.10 + 0.1 * i / k, 20_000 + i), mime=VIDEO)
    t.row("last_in", "metadata", at_distance(t.dim, 0.25, 1), mime=VIDEO)
    t.row("first_out", "metadata", at_distance(t.dim, 0.26, 2), mime=VIDEO)
    t.commit()

    result = await cr_mod.coarse_retrieve("q", drive=HOME, top_k=top_k)

    assert result.file_ids == ("many", "last_in")


@pytest.mark.asyncio
async def test_spec_addon_212_item_4_coarse_retrieval_in_the_unkeyed_state_keeps_todays_all_drive_knn(
    search_index, monkeypatch,  # noqa: F811
):
    """The same rows in both states: keyed, the drive's metadata behind another drive's
    crowd; unkeyed, the crowd fills ``over_fetch`` as before the change."""
    dim = search_index.dim("vec_text")
    monkeypatch.setattr(cr_mod, "embed_query", lambda *_a, **_k: unit(dim, 0))
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    top_k = 5
    t = Texts(search_index)
    for i in range(_over_fetch(top_k) + 10):
        t.row(f"x{i}", "metadata", at_distance(dim, 0.05 + 0.1 * i / 600, 1000 + i),
              mime=VIDEO, drive=OTHER)
    t.row("m0", "metadata", at_distance(dim, 0.30, 4), mime=VIDEO)
    t.commit()

    keyed = await cr_mod.coarse_retrieve("q", drive=HOME, top_k=top_k)
    unkey(search_index)
    unkeyed = await cr_mod.coarse_retrieve("q", drive=HOME, top_k=top_k)

    assert keyed.file_ids == ("m0",)
    assert unkeyed.file_ids == ()
