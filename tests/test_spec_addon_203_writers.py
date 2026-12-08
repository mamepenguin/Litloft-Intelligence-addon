"""SPEC-ADDON-203 item 8 and I5, revised SPEC-ADDON-022 I3 / I9: a frame-text vector
written by this build is in ``frame_text``; a document or picture ``text_content``
vector is in ``text_content``."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.frame_text_split_db import (
    DOC,
    LOFT_MIME,
    NULL,
    PICTURE,
    VIDEO,
    Row,
    add_rows,
    derived_partition,
)
from tests.loft_media_world import LoftWorld
from tests.ocr_fixtures import pillow_real  # noqa: F401 - the usefixtures marker resolves it
from tests.test_spec_addon_111_frame_scan_task import _encode
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    search_index,
)
from tests.youtube_frame_doubles import needs_ffmpeg, youtube  # noqa: F401 - fixtures


def _repair():
    from app.indexer import repair_unkeyed_vec_rows

    return repair_unkeyed_vec_rows()


# ---------------------------------------------------------------------------
# NULL-partition repair (revised SPEC-ADDON-022 I9)
# ---------------------------------------------------------------------------


def test_spec_addon_203_i5_the_null_partition_repair_puts_each_row_in_its_derived_partition(
    search_index,
):
    dim = search_index.dim("vec_text")
    rows = [
        Row("vid1", VIDEO, "txt_vid1_0", "text_content", random_vector(dim, 1), partition=NULL),
        Row("vid1", VIDEO, "wh_vid1_0", "whisper", random_vector(dim, 2), partition=NULL),
        Row("loft1", LOFT_MIME, "txt_loft1_0", "text_content", random_vector(dim, 3),
            partition=NULL),
        Row("doc1", DOC, "txt_doc1_0", "text_content", random_vector(dim, 4), partition=NULL),
        Row("pic1", PICTURE, "txt_pic1_0", "text_content", random_vector(dim, 5),
            partition=NULL),
        Row("ghost", None, "txt_ghost_0", "text_content", random_vector(dim, 6),
            partition=NULL),
    ]
    add_rows(search_index, rows)

    _repair()

    assert search_index.keyed("vec_text") == {
        r.emb_id: (derived_partition(r), r.vector.tobytes()) for r in rows
    }
    probe = random_vector(dim, 1)
    assert set(search_index.knn("vec_text", probe, 10, "frame_text")) == {
        "txt_vid1_0", "txt_loft1_0",
    }


# ---------------------------------------------------------------------------
# The frame-text builder (item 8)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gradient(tmp_path_factory):
    root = tmp_path_factory.mktemp("frame-text-split")
    return _encode(root / "switches.mp4")


@pytest.fixture()
def world(search_index, youtube, monkeypatch, tmp_path, make_settings):  # noqa: F811
    return LoftWorld(search_index, youtube, monkeypatch, tmp_path, make_settings)


def _vec_text_partitions(index, file_id: str, etype: str) -> dict[str, str | None]:
    with index.engine.connect() as conn:
        ids = [
            r[0] for r in conn.execute(
                text("SELECT id FROM embeddings WHERE file_id = :f AND embedding_type = :t"),
                {"f": file_id, "t": etype},
            )
        ]
    keyed = index.keyed("vec_text")
    return {i: keyed[i][0] for i in ids if i in keyed}


@needs_ffmpeg
@pytest.mark.usefixtures("pillow_real")
def test_spec_addon_203_i5_the_frame_text_builder_writes_its_vectors_to_frame_text(
    world, gradient,
):
    from app.workers import frame_ocr

    world.configure(frame_ocr="on_index")
    world.add_native("native000001", gradient, frame_scan_indexed=True,
                     frame_ocr_read=False, frame_ocr_indexed=False)

    assert frame_ocr.index_frame_ocr("native000001") is True

    assert world.frame_texts("native000001"), "the read found no text"
    partitions = _vec_text_partitions(world.index, "native000001", "text_content")
    assert partitions, "the read wrote no text_content vector"
    assert set(partitions.values()) == {"frame_text"}
