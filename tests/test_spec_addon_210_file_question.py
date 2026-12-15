"""SPEC-ADDON-210 I9 (and the revised SPEC-ADDON-171 I4 / SPEC-ADDON-053 I2): over the
budget, a video's frame-text row is ranked by its covering embedding.

The covering embedding of a row is, among the video's ``text_content`` embeddings whose
``timestamp_start`` is at most the row's ``start_time``, the one with the latest start;
ties go to the smallest ``chunk_index``, then the smallest id. Every case below is built
so that ranking by the embedding with the row's own ``chunk_index`` sends other rows.
"""

from __future__ import annotations

import pytest

import app.database as database
from app.models import Embedding
from app.rag.file_question import load_material
from tests.file_question_doubles import DRIVE, toward
from tests.file_question_vision_doubles import addon, db  # noqa: F401 - fixtures
from tests.frame_repeat_doubles import ask_frame_chunk
from tests.search_endpoint_db import patch_everywhere
from tests.vec_partition_db import search_index  # noqa: F401 - the fixture

VIDEO = "vid000000210"


def _texts(material) -> list[str]:
    assert material is not None
    return [chunk.text for chunk in material.chunks]


def _row(db, chunk: int, start: float, body: str) -> None:
    ask_frame_chunk(db, VIDEO, chunk, start, start + 5.0, body, cos=None)


def _window(db, emb_id: str, chunk: int, start: float, cos: float) -> None:
    with database.get_search_db() as s:
        s.add(Embedding(
            id=emb_id, file_id=VIDEO, embedding_type="text_content",
            vector_table="vec_text", content_preview="x", chunk_index=chunk,
            timestamp_start=start, timestamp_end=start + 5.0,
        ))
    db.db.index.put_vector(
        "vec_text", emb_id, toward(db.db.dim, cos), partition="frame_text",
        drive=DRIVE,
    )


@pytest.fixture()
def video(db, monkeypatch):  # noqa: F811
    db.file(VIDEO, mime="video/mp4")
    patch_everywhere(monkeypatch, "embed_query", lambda _text: toward(db.db.dim, 1.0))
    return db


A, B, C, D = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)


def test_spec_addon_210_i9_a_row_inside_a_window_takes_the_window_vector(video, addon):  # noqa: F811
    """Row b (chunk 1) has no embedding of its own chunk; window 0 covers it."""
    _row(video, 0, 0.0, A)
    _row(video, 1, 10.0, B)
    _row(video, 2, 20.0, C)
    _window(video, f"txt_{VIDEO}_0_00000000", 0, 0.0, 0.9)
    _window(video, f"txt_{VIDEO}_2_00000001", 2, 20.0, 0.5)

    material = load_material(VIDEO, DRIVE, "question", budget=80)

    assert _texts(material) == [A, B]
    assert material.partial is True


def test_spec_addon_210_i9_a_row_before_every_embedding_ranks_after_every_embedded_row(
    video, addon,  # noqa: F811
):
    """Row a starts before every embedding; the embedding with its chunk_index starts
    later, so it does not cover row a."""
    _row(video, 0, 0.0, A)
    _row(video, 1, 10.0, B)
    _row(video, 2, 20.0, C)
    _window(video, f"txt_{VIDEO}_0_00000000", 0, 5.0, 0.9)
    _window(video, f"txt_{VIDEO}_1_00000001", 1, 15.0, 0.1)

    material = load_material(VIDEO, DRIVE, "question", budget=80)

    assert _texts(material) == [B, C]


def test_spec_addon_210_i9_equal_starts_go_to_the_smallest_chunk_index(video, addon):  # noqa: F811
    _row(video, 0, 0.0, A)
    _row(video, 4, 10.0, B)
    _window(video, f"txt_{VIDEO}_0_00000000", 0, 0.0, 0.5)
    _window(video, f"txt_{VIDEO}_1_00000001", 1, 10.0, 0.9)
    _window(video, f"txt_{VIDEO}_4_00000002", 4, 10.0, 0.1)

    material = load_material(VIDEO, DRIVE, "question", budget=40)

    assert _texts(material) == [B]


def test_spec_addon_210_i9_equal_starts_and_chunks_go_to_the_smallest_id(video, addon):  # noqa: F811
    _row(video, 0, 0.0, A)
    _row(video, 4, 10.0, B)
    _window(video, f"txt_{VIDEO}_0_00000000", 0, 0.0, 0.5)
    _window(video, f"txt_{VIDEO}_1_00000002", 1, 10.0, 0.1)
    _window(video, f"txt_{VIDEO}_1_00000001", 1, 10.0, 0.9)

    material = load_material(VIDEO, DRIVE, "question", budget=40)

    assert _texts(material) == [B]


def test_spec_addon_210_section_3_under_per_chunk_vectors_a_segment_takes_its_first_chunks_vector(
    video, addon,  # noqa: F811
):
    """Per-chunk embeddings of one segment all start at the segment's start, so every
    chunk of it is covered by the first chunk's embedding."""
    ask_frame_chunk(video, VIDEO, 0, 0.0, 10.0, A, cos=None)
    ask_frame_chunk(video, VIDEO, 1, 0.0, 10.0, B, cos=None)
    _row(video, 2, 20.0, C)
    _window(video, f"txt_{VIDEO}_0", 0, 0.0, 0.2)
    _window(video, f"txt_{VIDEO}_1", 1, 0.0, 0.9)
    _window(video, f"txt_{VIDEO}_2", 2, 20.0, 0.5)

    material = load_material(VIDEO, DRIVE, "question", budget=80)

    assert _texts(material) == [A, C]


def test_spec_addon_210_i9_a_video_within_the_budget_is_sent_whole_in_file_order(
    video, addon,  # noqa: F811
):
    """Paired with an over-budget question on the same rows, which the covering
    embedding ranks."""
    _row(video, 0, 0.0, A)
    _row(video, 1, 10.0, B)
    _row(video, 2, 20.0, C)
    _row(video, 3, 30.0, D)
    _window(video, f"txt_{VIDEO}_0_00000000", 0, 0.0, 0.1)
    _window(video, f"txt_{VIDEO}_2_00000001", 2, 20.0, 0.9)

    whole = load_material(VIDEO, DRIVE, "question", budget=160)
    over = load_material(VIDEO, DRIVE, "question", budget=80)

    assert _texts(whole) == [A, B, C, D]
    assert whole.partial is False
    assert _texts(over) == [C, D]
    assert over.partial is True


def test_spec_addon_210_i9_a_transcript_embedding_never_covers_a_frame_text_row(
    video, addon,  # noqa: F811
):
    """A whisper embedding starts between window 0 and row b; row b is still covered
    by window 0, and row c by the window that starts at its own start."""
    spoken = "t" * 40
    video.on(VIDEO).transcript(spoken, start=10.0, end=15.0, cos=0.9)
    _row(video, 0, 0.0, A)
    _row(video, 1, 20.0, B)
    _row(video, 2, 30.0, C)
    _window(video, f"txt_{VIDEO}_0_00000000", 0, 0.0, 0.1)
    _window(video, f"txt_{VIDEO}_5_00000001", 5, 30.0, 0.5)

    material = load_material(VIDEO, DRIVE, "question", budget=80)

    assert sorted(_texts(material)) == sorted([spoken, C])
