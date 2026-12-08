"""SPEC-ADDON-203 items 6-7, I8 and I11: "Similar" for a document, the image query's
documents leg, and Ask's two per-file vector reads.

Distances are L2 between unit vectors from ``unit(dim, 0)``. A crowd is a block of
rows nearer to the query than every row the test expects.
"""

from __future__ import annotations

import pytest

import app.database as database
from app import search as search_mod
from app.models import TranscriptChunk
from tests.frame_text_split_db import (
    DOC,
    HOME,
    PICTURE,
    VIDEO,
    Row,
    add_rows,
    set_mixed,
    set_split,
)
from tests.vec_partition_db import (  # noqa: F401
    at_distance,
    search_index,
    start,
    unit,
)

ASK_CROWD = 4_500  # above sqlite-vec's largest k (4096), so no global KNN reaches past it


def _crowd(index, n, *, mime, etype, prefix, partition=None, near=0.02, far=0.25,
           rows_per_file=50, axis0=10_000):
    dim = index.dim("vec_text")
    add_rows(index, [
        Row(
            f"{prefix}{i // rows_per_file}", mime, f"e_{prefix}{i}", etype,
            at_distance(dim, near + (far - near) * i / max(n - 1, 1), axis0 + i),
            partition=partition, chunk_index=i,
        )
        for i in range(n)
    ])


# ---------------------------------------------------------------------------
# I8: "Similar" for a document
# ---------------------------------------------------------------------------

LIMIT = 7


def _similar() -> list[tuple[str, float]]:
    return [
        (r["file_id"], round(r["score"], 6))
        for r in search_mod._find_similar_by_embedding("src", "text_content", LIMIT, HOME)
    ]


def test_spec_addon_203_i8_similar_for_a_document_lists_documents_and_pictures_past_a_frame_text_crowd(
    search_index,
):
    dim = search_index.dim("vec_text")
    set_mixed(search_index)
    add_rows(search_index, [Row("src", DOC, "e_src", "text_content", unit(dim, 0))])
    add_rows(search_index, [
        Row(f"c{i}", DOC, f"e_c{i}", "text_content", at_distance(dim, 0.30 + 0.02 * i, i))
        for i in range(5)
    ] + [
        Row(f"p{i}", PICTURE, f"e_p{i}", "text_content",
            at_distance(dim, 0.41 + 0.02 * i, 20 + i))
        for i in range(2)
    ])
    before = _similar()
    assert {f for f, _ in before} == {"c0", "c1", "c2", "c3", "c4", "p0", "p1"}

    _crowd(search_index, search_mod._NEIGHBOUR_FETCH_MAX + 10, mime=VIDEO,
           etype="text_content", prefix="frame")
    start()

    assert _similar() == before


@pytest.mark.parametrize("state", ["mixed", "split_with_leftovers"])
def test_spec_addon_203_i8_similar_for_a_document_never_lists_a_video_through_frame_text_in_text_content(
    search_index, state,
):
    dim = search_index.dim("vec_text")
    (set_mixed if state == "mixed" else set_split)(search_index)
    add_rows(search_index, [Row("src", DOC, "e_src", "text_content", unit(dim, 0))])
    add_rows(search_index, [
        Row("near_video", VIDEO, "e_near_video", "text_content", at_distance(dim, 0.10, 1),
            partition="text_content", chunk_index=0),
        Row("doc", DOC, "e_doc", "text_content", at_distance(dim, 0.30, 2)),
    ])

    assert {f for f, _ in _similar()} == {"doc"}


# ---------------------------------------------------------------------------
# I8 / item 6: the image query's documents leg
# ---------------------------------------------------------------------------


def _documents_leg(index) -> list[tuple[str, float]]:
    vec = unit(index.dim("vec_text"), 0).tobytes()
    return [
        (key, round(score, 6))
        for key, score in search_mod._drive_text_neighbours(database._search_engine, vec, HOME)
    ]


def test_spec_addon_203_i8_the_documents_leg_returns_its_documents_past_a_frame_text_crowd(
    search_index,
):
    dim = search_index.dim("vec_text")
    set_mixed(search_index)
    add_rows(search_index, [
        Row(f"d{i}", DOC, f"e_d{i}", "text_content", at_distance(dim, 0.40 + 0.02 * i, i),
            chunk_index=0)
        for i in range(4)
    ])
    before = _documents_leg(search_index)
    assert len(before) == 4, before

    _crowd(search_index, 4_100, mime=VIDEO, etype="text_content", prefix="frame")
    start()

    assert _documents_leg(search_index) == before


# ---------------------------------------------------------------------------
# I11 / item 7: Ask's per-file vector reads
# ---------------------------------------------------------------------------


def _doc_id(file_id: str, chunk: int) -> str:
    """The id shape the document and frame-text writers give a chunk's row."""
    return f"txt_{file_id}_{chunk}_aaaaaaaa"


def _document_read(file_id: str, top_n: int, dim: int) -> list[int]:
    from app.rag.context import _fetch_document_chunks_by_vector

    return list(_fetch_document_chunks_by_vector(file_id, unit(dim, 0), top_n))


def _transcript_read(file_id: str, top_n: int, dim: int) -> list[tuple[str, float, float]]:
    from app.rag.context import _fetch_transcript_chunks_by_vector

    return list(_fetch_transcript_chunks_by_vector(file_id, unit(dim, 0), top_n))


@pytest.mark.parametrize("state", ["split", "mixed"])
@pytest.mark.parametrize("top_n", [1, 2, 3])
def test_spec_addon_203_i11_the_document_read_reaches_the_file_behind_a_crowd_of_another_partition(
    search_index, state, top_n,
):
    dim = search_index.dim("vec_text")
    (set_split if state == "split" else set_mixed)(search_index)
    add_rows(search_index, [
        Row("tdoc", DOC, _doc_id("tdoc", i), "text_content",
            at_distance(dim, 0.40 + 0.05 * i, 100 + i), chunk_index=i)
        for i in range(3)
    ] + [
        Row("odoc", DOC, _doc_id("odoc", 7), "text_content", at_distance(dim, 0.35, 200),
            chunk_index=7),
    ])
    _crowd(search_index, ASK_CROWD, mime=VIDEO, etype="whisper", prefix="speech")

    got = _document_read("tdoc", top_n, dim)

    assert sorted(got) == list(range(top_n))


def test_spec_addon_203_i11_the_document_read_returns_no_frame_text_row_in_the_split_state(
    search_index,
):
    dim = search_index.dim("vec_text")
    set_split(search_index)
    add_rows(search_index, [
        Row("fvid", VIDEO, _doc_id("fvid", i), "text_content", at_distance(dim, 0.10 + 0.05 * i, i),
            partition="frame_text", chunk_index=i)
        for i in range(2)
    ] + [
        Row("tdoc", DOC, _doc_id("tdoc", 0), "text_content", at_distance(dim, 0.50, 50), chunk_index=0),
    ])

    assert _document_read("fvid", 2, dim) == []
    assert _document_read("tdoc", 2, dim) == [0]


def _transcript(index, file_id: str, i: int, d: float, axis: int) -> Row:
    start_s = 10.0 * i
    with database.get_search_db() as s:
        s.add(TranscriptChunk(
            file_id=file_id, chunk_index=i, text=f"utterance {i}",
            timestamp_start=start_s, timestamp_end=start_s + 5.0,
        ))
    return Row(
        file_id, VIDEO, f"wh_{file_id}_{i}_aaaaaaaa", "whisper", at_distance(index.dim("vec_text"), d, axis),
        start=start_s, end=start_s + 5.0, preview=f"utterance {i}",
    )


@pytest.mark.parametrize("state", ["split", "mixed"])
@pytest.mark.parametrize("top_n", [1, 2])
def test_spec_addon_203_i11_the_transcript_read_reaches_the_file_behind_a_crowd_of_another_partition(
    search_index, state, top_n,
):
    dim = search_index.dim("vec_text")
    (set_split if state == "split" else set_mixed)(search_index)
    add_rows(search_index, [Row("tvid", VIDEO, "meta_tvid", "metadata", unit(dim, 5))])
    rows = [_transcript(search_index, "tvid", i, 0.40 + 0.05 * i, 300 + i) for i in range(3)]
    rows.append(_transcript(search_index, "ovid", 0, 0.35, 400))
    add_rows(search_index, rows)
    _crowd(search_index, ASK_CROWD, mime=DOC, etype="text_content", prefix="doc")

    got = _transcript_read("tvid", top_n, dim)

    assert sorted((s, e) for _, s, e in got) == [(10.0 * i, 10.0 * i + 5.0) for i in range(top_n)]
