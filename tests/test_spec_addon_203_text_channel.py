"""SPEC-ADDON-203 items 1-5, I1, I2, I3 and the revised SPEC-ADDON-025 I6: the text
vector channel of ``search()`` never supports a result with a frame-text vector, and
in the split state takes its candidates from the text partitions only.

Distances are L2 between unit vectors from ``unit(dim, 0)``, so a row at distance
``d`` scores ``1 - d^2 / 2``. States:

- mixed: no marker; frame text in ``text_content``.
- split: marker; frame text in ``frame_text``.
- leftovers: marker; frame text in both.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from app import search as search_mod
from app.config import SearchConfig
from tests.frame_text_split_db import (
    AUDIO,
    DOC,
    HOME,
    LOFT_MIME,
    NULL,
    PICTURE,
    TEXT_PARTITIONS,
    VIDEO,
    Row,
    add_rows,
    set_mixed,
    set_split,
)
from tests.matching_core_double import MatchingCore, install
from tests.search_endpoint_db import (  # noqa: F401
    Seed,
    api,
    patch_everywhere,
    search_index,
)
from tests.vec_partition_db import at_distance, unit

STATES = ["mixed", "split", "leftovers"]

PERMISSIVE = dict(score_gap_threshold=0.0, min_score_text=-1.0, score_cutoff_margin=10.0)

LOOSE_SEARCH = dict(
    score_gap_threshold=0.0,
    score_cutoff_ratio=0.0,
    score_cutoff_margin=10.0,
    min_score_text=0.0,
    min_score_clip=0.0,
    min_score_clip_thumbnail=0.0,
)


def _score(d: float) -> float:
    return 1.0 - d * d / 2.0


def _distance(score: float) -> float:
    return float(np.sqrt(2.0 * (1.0 - score)))


def _use_search_config(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**kwargs)),
    )


def _enter(index, state: str) -> None:
    (set_mixed if state == "mixed" else set_split)(index)


def _frame_partition(state: str, n: int) -> str:
    if state == "mixed":
        return "text_content"
    if state == "split":
        return "frame_text"
    return "text_content" if n % 2 == 0 else "frame_text"


@pytest.fixture()
def embedded(search_index, monkeypatch):  # noqa: F811
    patch_everywhere(
        monkeypatch, "embed_query",
        lambda *_a, **_k: unit(search_index.dim("vec_text"), 0),
    )
    patch_everywhere(
        monkeypatch, "embed_text_clip",
        lambda *_a, **_k: unit(search_index.dim("vec_clip"), 0),
    )


@pytest.fixture()
def loose(monkeypatch, make_settings):
    patch_everywhere(
        monkeypatch, "settings", make_settings(search=SearchConfig(**LOOSE_SEARCH)),
    )


# ---------------------------------------------------------------------------
# I2 / items 1, 2, 4: the vector candidates of the unscoped text channel
# ---------------------------------------------------------------------------

# (emb_id, file_id, mime, etype, distance). Every frame-text row is a video's or a
# .loft's ``text_content`` row.
LAYOUT = [
    ("fr0", "fv0", VIDEO, "text_content", 0.100),
    ("vvs0", "sv0", VIDEO, "video_visual_scene", 0.105),
    ("doc0", "d0", DOC, "text_content", 0.110),
    ("fr1", "fv1", VIDEO, "text_content", 0.120),
    ("pic0", "p0", PICTURE, "text_content", 0.130),
    ("fr2", "fl0", LOFT_MIME, "text_content", 0.140),
    ("wh0", "w0", VIDEO, "whisper", 0.150),
    ("fr3", "fv0", VIDEO, "text_content", 0.160),
    ("meta0", "m0", VIDEO, "metadata", 0.170),
    ("fr4", "fv1", VIDEO, "text_content", 0.180),
    ("tk0", "w0", VIDEO, "tfidf_keywords", 0.190),
    ("fr5", "fl0", LOFT_MIME, "text_content", 0.200),
    ("vd0", "p0", PICTURE, "vision_description", 0.220),
    ("doc1", "d1", DOC, "text_content", 0.250),
    ("wh1", "a0", AUDIO, "whisper", 0.300),
    ("meta1", "d0", DOC, "metadata", 0.350),
    ("doc2", "d0", DOC, "text_content", 0.400),
    ("pic1", "p1", PICTURE, "text_content", 0.450),
    ("wh2", "w0", VIDEO, "whisper", 0.500),
]
SPARSE = {"tk0", "vd0"}


def _layout_rows(index, state: str, *, sparse: bool) -> list[Row]:
    dim = index.dim("vec_text")
    rows = []
    frames = 0
    for axis, (emb_id, file_id, mime, etype, d) in enumerate(LAYOUT):
        if not sparse and emb_id in SPARSE:
            continue
        row = Row(file_id, mime, emb_id, etype, at_distance(dim, d, axis))
        if row.is_frame_text:
            row = dataclasses.replace(row, partition=_frame_partition(state, frames))
            frames += 1
        rows.append(row)
    return rows


def _d(row: Row) -> float:
    return dict((e, d) for e, *_, d in LAYOUT)[row.emb_id]


def _expected(rows: list[Row], state: str, limit: int, scene: bool) -> dict[str, float]:
    allowed = set(TEXT_PARTITIONS) | ({"video_visual_scene"} if scene else set())
    if state == "mixed":
        nearest = sorted(rows, key=_d)[:limit]
        kept = [r for r in nearest if r.etype in allowed and not r.is_frame_text]
    else:
        asked = []
        for partition in allowed:
            asked += sorted(
                [r for r in rows if r.stored_partition == partition], key=_d,
            )[:limit]
        kept = sorted([r for r in asked if not r.is_frame_text], key=_d)[:limit]
    return {r.emb_id: _score(_d(r)) for r in kept}


def _scores(matches) -> dict[str, float]:
    return {m.embedding_id: m.score for m in matches}


@pytest.mark.parametrize("sparse", [True, False], ids=["every-partition", "two-partitions-empty"])
@pytest.mark.parametrize("scene", [False, True], ids=["scene-off", "scene-on"])
@pytest.mark.parametrize("limit", [1, 5, 10, 30])
@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_i2_the_text_channel_candidates_are_the_nearest_rows_of_the_text_partitions(
    search_index, monkeypatch, state, limit, scene, sparse,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    _enter(search_index, state)
    rows = _layout_rows(search_index, state, sparse=sparse)
    add_rows(search_index, rows)

    got = _scores(search_mod._vector_search_text(
        unit(search_index.dim("vec_text"), 0), limit, mode="precision",
        include_video_visual_scene=scene,
    ))

    expected = _expected(rows, state, limit, scene)
    assert set(got) == set(expected)
    for emb_id, score in expected.items():
        assert got[emb_id] == pytest.approx(score, abs=1e-4)


@pytest.mark.parametrize("scene", [False, True], ids=["scene-off", "scene-on"])
@pytest.mark.parametrize("limit", [1, 3, 30])
@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_i2_with_a_file_constraint_the_candidates_are_the_constrained_files_nearest_text_rows(
    search_index, monkeypatch, state, limit, scene,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    _enter(search_index, state)
    rows = _layout_rows(search_index, state, sparse=True)
    add_rows(search_index, rows)
    constraint = ["fv0", "fl0", "sv0", "d0", "w0", "p1"]

    got = _scores(search_mod._vector_search_text(
        unit(search_index.dim("vec_text"), 0), limit, mode="precision",
        include_video_visual_scene=scene, file_id_constraint=constraint,
    ))

    allowed = set(TEXT_PARTITIONS) | ({"video_visual_scene"} if scene else set())
    kept = sorted(
        [r for r in rows
         if r.file_id in constraint and r.etype in allowed and not r.is_frame_text],
        key=_d,
    )[:limit]
    assert set(got) == {r.emb_id for r in kept}


def test_spec_addon_203_i3_in_the_split_state_a_row_without_a_partition_value_is_not_a_candidate(
    search_index, monkeypatch,  # noqa: F811
):
    """Every KNN the text channel issues carries a partition constraint, so a row
    stored without a partition value is out of its reach."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    set_split(search_index)
    dim = search_index.dim("vec_text")
    add_rows(search_index, [
        Row("d9", DOC, "unkeyed_doc", "text_content", at_distance(dim, 0.05, 1), partition=NULL),
        Row("d0", DOC, "doc0", "text_content", at_distance(dim, 0.20, 2)),
        Row("w0", VIDEO, "wh0", "whisper", at_distance(dim, 0.30, 3)),
    ])

    got = _scores(search_mod._vector_search_text(unit(dim, 0), 10, mode="precision"))

    assert set(got) == {"doc0", "wh0"}


@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_item_2_a_flat_frame_text_crowd_does_not_change_what_the_gates_keep(
    search_index, monkeypatch, state,  # noqa: F811
):
    """30 frame-text rows, fewer than ``limit``, all nearer than the documents: in
    the mixed and leftover states the KNN fetches them, and the gates still run on
    the documents alone."""
    _use_search_config(
        monkeypatch, score_gap_threshold=0.02, min_score_text=-1.0, score_cutoff_margin=0.10,
    )
    _enter(search_index, state)
    dim = search_index.dim("vec_text")
    scores = [0.95, 0.80, 0.79, 0.78, 0.77, 0.76, 0.75, 0.74, 0.73, 0.72]
    add_rows(search_index, [
        Row(f"d{i}", DOC, f"doc{i}", "text_content", at_distance(dim, _distance(s), i))
        for i, s in enumerate(scores)
    ])
    before = _scores(search_mod._vector_search_text(unit(dim, 0), 50, mode="precision"))
    assert before

    add_rows(search_index, [
        Row(f"fv{i // 10}", VIDEO, f"fr{i}", "text_content",
            at_distance(dim, _distance(0.970 - 0.00003 * i), 1000 + i),
            partition=_frame_partition(state, i))
        for i in range(30)
    ])

    after = _scores(search_mod._vector_search_text(unit(dim, 0), 50, mode="precision"))

    assert set(after) == set(before)


# ---------------------------------------------------------------------------
# I1 / item 5: no result rests on a frame-text vector alone; keyword hits stay
# ---------------------------------------------------------------------------


def _i1_world(index, state: str) -> list[str]:
    dim = index.dim("vec_text")
    seed = Seed(index)
    add_rows(index, [
        Row("vecvid", VIDEO, "txt_vecvid_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.97), 1), partition=_frame_partition(state, 0),
            chunk_index=0, preview="stall price board"),
        Row("vecloft", LOFT_MIME, "txt_vecloft_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.96), 2), partition=_frame_partition(state, 1),
            chunk_index=0, preview="stall price board"),
        Row("kwvid", VIDEO, "txt_kwvid_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.80), 3), partition=_frame_partition(state, 2),
            chunk_index=0, preview="warehouse sign"),
        Row("doc", DOC, "txt_doc_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.93), 4), chunk_index=0, preview="stored note"),
    ])
    seed.text_chunk("kwvid", 0, "warehouse sign")
    index.sql(
        "INSERT INTO video_frame_texts(file_id, chunk_index, start_time, end_time, text) "
        "VALUES ('kwvid', 0, 30.0, 40.0, 'warehouse sign')"
    )
    return ["vecvid", "vecloft", "kwvid", "doc"]


def _result_ids(response) -> set[str]:
    return {r.file_id if not isinstance(r, dict) else r["file_id"] for r in response.results}


CALLERS = [
    pytest.param(dict(mode="precision"), id="precision"),
    pytest.param(dict(mode="recall"), id="recall"),
    pytest.param(dict(mode="precision", include_scene_clip=True), id="scene-on"),
    pytest.param(dict(mode="precision", file_id_scope="all"), id="file_id_scope"),
    pytest.param(dict(mode="recall", file_id_constraint="all"), id="file_id_constraint"),
]


@pytest.mark.parametrize("caller", CALLERS)
@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_i1_search_lists_no_video_through_a_frame_text_vector_alone(
    search_index, embedded, loose, state, caller,  # noqa: F811
):
    _enter(search_index, state)
    files = _i1_world(search_index, state)
    kwargs = {k: (files if v == "all" else v) for k, v in caller.items()}

    response = search_mod.search("warehouse", drive=HOME, **kwargs)

    ids = _result_ids(response)
    assert {"kwvid", "doc"} <= ids
    assert not ids & {"vecvid", "vecloft"}


@pytest.fixture()
def no_hydration(monkeypatch):
    async def _none(_ids):
        return {}

    patch_everywhere(monkeypatch, "hydrate_files", _none)


@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_i1_only_a_keyword_match_gives_a_screen_text_passage(
    api, search_index, embedded, loose, no_hydration, state,  # noqa: F811
):
    """``tvid`` is a hit by its transcript; its only frame-text support is a vector,
    so it has no screen-text passage."""
    _enter(search_index, state)
    _i1_world(search_index, state)
    dim = search_index.dim("vec_text")
    add_rows(search_index, [
        Row("tvid", VIDEO, "txt_tvid_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.95), 9), partition=_frame_partition(state, 3),
            chunk_index=0, preview="stall price board"),
    ])
    search_index.sql(
        "INSERT INTO video_frame_texts(file_id, chunk_index, start_time, end_time, text) "
        "VALUES ('tvid', 0, 50.0, 60.0, 'stall price board')"
    )
    Seed(search_index).transcript("tvid", 0, "warehouse", times=(10.0, 20.0))

    response = api("/search", {"passages": "true", "q": "warehouse"})

    assert response.status_code == 200, response.text
    hits = {r["file_id"]: r for r in response.json()["results"]}
    assert "vecvid" not in hits and "vecloft" not in hits
    screen = [p for p in hits["kwvid"]["passages"] if p["kind"] == "screen_text"]
    assert len(screen) == 1 and screen[0]["keyword"] is True
    assert [p["kind"] for p in hits["tvid"]["passages"]] == ["utterance"]


# ---------------------------------------------------------------------------
# Item 3: the scoped path with a filter
# ---------------------------------------------------------------------------


@pytest.fixture()
def core(monkeypatch):
    return install(monkeypatch, MatchingCore())


def _filtered(api, limit=50) -> list[str]:  # noqa: F811
    response = api("/search", {
        "q": "budget", "filter": json.dumps({"tags": ["x"]}), "limit": limit,
    })
    assert response.status_code == 200, response.text
    return [r["file_id"] for r in response.json()["results"]]


def _scope_docs(index, n: int, *, axis0: int = 0) -> list[str]:
    dim = index.dim("vec_text")
    scores = [0.99 - i * 1e-3 for i in range(50)] + [0.90] * (n - 50)
    add_rows(index, [
        Row(f"s{i}", DOC, f"txt_s{i}_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(s), axis0 + i), chunk_index=0)
        for i, s in enumerate(scores)
    ])
    return [f"s{i}" for i in range(n)]


def _scope_frames(index, n: int, state: str, *, axis0: int) -> list[str]:
    dim = index.dim("vec_text")
    add_rows(index, [
        Row(f"fv{i}", VIDEO, f"txt_fv{i}_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.995 - i * 1e-6), axis0 + i),
            partition=_frame_partition(state, i), chunk_index=0)
        for i in range(n)
    ])
    return [f"fv{i}" for i in range(n)]


@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_item_3_frame_text_rows_do_not_count_toward_the_exact_read_threshold(
    api, search_index, core, embedded, monkeypatch, state,  # noqa: F811
):
    """20,000 scope rows that are not frame text, plus the scope's frame text: the
    exact read still runs, so 4,200 out-of-scope rows nearer than everything cannot
    hide the scope."""
    _use_search_config(monkeypatch, score_gap_threshold=0.0, score_cutoff_margin=10.0)
    _enter(search_index, state)
    docs = _scope_docs(search_index, search_mod._SCOPE_EXACT_ROWS)
    frames = _scope_frames(search_index, 100, state, axis0=30_000)
    dim = search_index.dim("vec_text")
    add_rows(search_index, [
        Row(f"out{i}", DOC, f"txt_out{i}_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.9999 - i * 1e-7), 40_000 + i), chunk_index=0)
        for i in range(4200)
    ])
    core.file_ids = docs + frames

    assert _filtered(api) == [f"s{i}" for i in range(50)]


@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_item_3_the_widened_scoped_knn_drops_frame_text_before_the_cut(
    api, search_index, core, embedded, monkeypatch, state,  # noqa: F811
):
    _use_search_config(monkeypatch, score_gap_threshold=0.0, score_cutoff_margin=10.0)
    _enter(search_index, state)
    docs = _scope_docs(search_index, search_mod._SCOPE_EXACT_ROWS + 1)
    frames = _scope_frames(search_index, 100, state, axis0=30_000)
    core.file_ids = docs + frames

    assert _filtered(api) == [f"s{i}" for i in range(50)]


@pytest.mark.parametrize("state", STATES)
def test_spec_addon_203_item_2_the_scoped_margin_is_measured_from_the_best_row_that_is_not_frame_text(
    api, search_index, core, embedded, monkeypatch, state,  # noqa: F811
):
    _use_search_config(monkeypatch, score_gap_threshold=0.0, score_cutoff_margin=0.05)
    _enter(search_index, state)
    dim = search_index.dim("vec_text")
    add_rows(search_index, [
        Row("fv0", VIDEO, "txt_fv0_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.99), 1), partition=_frame_partition(state, 0),
            chunk_index=0),
        Row("top", DOC, "txt_top_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.90), 2), chunk_index=0),
        Row("next", DOC, "txt_next_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.87), 3), chunk_index=0),
    ])
    core.file_ids = ["fv0", "top", "next"]

    assert set(_filtered(api)) == {"top", "next"}


def test_spec_addon_203_i3_the_widened_scoped_knn_in_the_split_state_skips_rows_without_a_partition_value(
    api, search_index, core, embedded, monkeypatch,  # noqa: F811
):
    _use_search_config(monkeypatch, score_gap_threshold=0.0, score_cutoff_margin=10.0)
    set_split(search_index)
    docs = _scope_docs(search_index, search_mod._SCOPE_EXACT_ROWS + 1)
    dim = search_index.dim("vec_text")
    add_rows(search_index, [
        Row("unkeyed", DOC, "txt_unkeyed_0_aaaaaaaa", "text_content",
            at_distance(dim, _distance(0.999), 30_000), partition=NULL, chunk_index=0),
    ])
    core.file_ids = docs + ["unkeyed"]

    assert _filtered(api) == [f"s{i}" for i in range(50)]
