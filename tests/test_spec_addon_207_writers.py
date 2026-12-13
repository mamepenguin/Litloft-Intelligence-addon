"""SPEC-ADDON-207 items 11-14, I5, I8 and I10 for the writers: in the moved state
every frame writer stores the frame in the frame table, every delete and repair
covers it, a cross-drive move rekeys it, and a CLIP-dimension migration recreates
it.
"""

from __future__ import annotations

import asyncio
import shutil
import sqlite3
import subprocess
import time
from contextlib import contextmanager
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

import app.config as config
import app.database as database
from app.models import Embedding
from app.workers import clip as clip_worker
from tests.clip_drive_db import HOME, NULL, OTHER, THIRD, rows
from tests.clip_frame_db import (
    FRAME_TABLE,
    Library,
    at_score,
    expected_frame_row,
    frame_dim,
    frame_rows,
    has_frame_table,
    homes,
    moved_flag,
    set_moved,
    set_unmoved,
    widened,
)
from tests.scene_sections_db import basis
from tests.search_endpoint_db import api, patch_everywhere  # noqa: F401
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    search_index,
    start,
    unit,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _ids_of(index, file_id, etype=None) -> set[str]:
    return {e for e, t, _ in index.embeddings(file_id) if etype is None or t == etype}


def _vec_clip_ids(index) -> set[str]:
    with index.engine.connect() as conn:
        return {r[0] for r in conn.execute(text("SELECT embedding_id FROM vec_clip"))}


# ---------------------------------------------------------------------------
# Item 11 / I5 / I10: the CLIP worker
# ---------------------------------------------------------------------------


def _clip_ready(index, monkeypatch, dim=None):
    clip_dim = dim or index.dim("vec_clip")
    fake_image = MagicMock()
    fake_image.convert.return_value = fake_image
    monkeypatch.setattr(clip_worker, "Image", MagicMock(open=lambda p: fake_image))
    monkeypatch.setattr(clip_worker, "validate_file_path", lambda p: True)
    monkeypatch.setattr(config, "validate_file_path", lambda _path: True)
    monkeypatch.setattr(clip_worker, "_generate_blip_caption_if_needed", lambda *a, **k: None)
    monkeypatch.setattr(clip_worker, "embed_image", lambda image: unit(clip_dim, 2))
    monkeypatch.setattr(clip_worker, "embed_text_clip", lambda *a, **k: unit(clip_dim, 3))
    return clip_dim


def _cut_video(tmp_path):
    video = tmp_path / "cut.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=red:s=64x64:d=1:r=10",
            "-f", "lavfi", "-i", "color=blue:s=64x64:d=1:r=10",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]",
            "-map", "[v]", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
    )
    return video


@needs_ffmpeg
def test_spec_addon_207_i5_the_clip_worker_in_the_moved_state_writes_frames_to_the_frame_table_only(
    search_index, monkeypatch, tmp_path,
):
    clip_dim = _clip_ready(search_index, monkeypatch)
    set_moved(search_index)
    search_index.add_file("vid1", drive=OTHER, mime_type="video/mp4",
                          file_path=str(_cut_video(tmp_path)), duration=2.0)

    assert clip_worker._index_clip_sync("vid1") is True

    frames = _ids_of(search_index, "vid1", "clip")
    assert frames
    got = frame_rows(search_index)
    for emb in frames:
        assert got[emb] == expected_frame_row(OTHER, unit(clip_dim, 2)), emb
        assert homes(search_index)[emb] == FRAME_TABLE
    assert not frames & _vec_clip_ids(search_index)
    for emb in _ids_of(search_index, "vid1", "clip_thumbnail"):
        assert homes(search_index)[emb] == "vec_clip"
        assert emb in _vec_clip_ids(search_index)


@needs_ffmpeg
def test_spec_addon_207_i10_the_clip_worker_in_the_unmoved_state_writes_vec_clip_and_leaves_the_frame_table_empty(
    search_index, monkeypatch, tmp_path,
):
    _clip_ready(search_index, monkeypatch)
    set_unmoved(search_index)
    search_index.add_file("vid1", drive=OTHER, mime_type="video/mp4",
                          file_path=str(_cut_video(tmp_path)), duration=2.0)

    assert clip_worker._index_clip_sync("vid1") is True

    frames = _ids_of(search_index, "vid1", "clip")
    assert frames
    assert frames <= _vec_clip_ids(search_index)
    assert {homes(search_index)[e] for e in frames} == {"vec_clip"}
    assert has_frame_table(search_index)
    assert frame_rows(search_index) == {}


# ---------------------------------------------------------------------------
# Item 11 / I5: the change-frame promotion
# ---------------------------------------------------------------------------


async def _until(predicate, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


def _change_rows(index) -> list[str]:
    with index.engine.connect() as conn:
        return [r[0] for r in conn.execute(text(
            "SELECT id FROM embeddings WHERE embedding_type = 'clip_change'"
        ))]


def _change_frame(index, file_id, t, vector) -> str:
    emb_id = f"chg_{file_id}_{int(t)}"
    with database.get_search_db() as s:
        s.add(Embedding(
            id=emb_id, file_id=file_id, embedding_type="clip_change",
            vector_table="vec_clip_change", timestamp_start=t, content_preview="x",
        ))
    index.put_vector("vec_clip_change", emb_id, vector, partition="clip_change")
    return emb_id


async def test_spec_addon_207_i5_a_change_frame_promoted_in_the_moved_state_lands_in_the_frame_table(
    search_index, monkeypatch,  # noqa: F811
):
    """Scene candidates at 0, 100 and 200 s live in the frame table; the change frame
    at 50 s is far from them and is promoted, the one at 102 s is near and goes."""
    from app import main

    monkeypatch.setattr(main, "init_litloft_db", lambda: None)
    set_moved(search_index)
    lib = Library(search_index)
    dim = lib.dim
    lib.file("vid", drive=OTHER, duration=600.0)
    for n, t in enumerate((0.0, 100.0, 200.0)):
        lib.frame("vid", t, basis(dim, n), drive=OTHER)
    lib.commit()
    far = _change_frame(search_index, "vid", 50.0, basis(dim, 10))
    near = _change_frame(search_index, "vid", 102.0, basis(dim, 11))

    async with main.lifespan(main.app):
        moved = await _until(lambda: _change_rows(search_index) == [])
        await asyncio.sleep(0.5)

    assert moved, _change_rows(search_index)
    assert frame_rows(search_index)[far] == expected_frame_row(OTHER, basis(dim, 10))
    assert homes(search_index)[far] == FRAME_TABLE
    assert far not in _vec_clip_ids(search_index)
    assert near not in homes(search_index)
    assert near not in frame_rows(search_index)
    assert search_index.vectors("vec_clip_change") == {}


# ---------------------------------------------------------------------------
# Item 12 / I5: deletes, orphan cleanup and the NULL repair
# ---------------------------------------------------------------------------


def frame_ids_of_type(index, etype: str) -> set[str]:
    with index.engine.connect() as conn:
        return {r[0] for r in conn.execute(
            text("SELECT id FROM embeddings WHERE embedding_type = :t"), {"t": etype},
        )}


def _two_files(index) -> tuple[set[str], set[str]]:
    set_moved(index)
    lib = Library(index)
    gone = {
        lib.frame("gone", 1.0, random_vector(lib.dim, 1)),
        lib.frame("gone", 2.0, random_vector(lib.dim, 2)),
        lib.frame("gone", 3.0, random_vector(lib.dim, 3), home="vec_clip"),
        lib.frame("gone", None, random_vector(lib.dim, 4), home="vec_clip",
                  etype="clip_thumbnail"),
    }
    kept = {
        lib.frame("kept", 1.0, random_vector(lib.dim, 5)),
        lib.frame("kept", 2.0, random_vector(lib.dim, 6), home="vec_clip"),
    }
    lib.commit()
    return gone, kept


def test_spec_addon_207_i5_purging_a_file_removes_its_frames_from_both_homes(search_index):
    from app.indexer import _purge_file

    gone, kept = _two_files(search_index)
    frames_kept = {k: v for k, v in frame_rows(search_index).items() if k in kept}
    clip_kept = {k: v for k, v in rows(search_index).items() if k in kept}

    _purge_file("gone")

    assert not gone & set(frame_rows(search_index))
    assert not gone & _vec_clip_ids(search_index)
    assert not gone & set(homes(search_index))
    assert {k: v for k, v in frame_rows(search_index).items() if k in kept} == frames_kept
    assert {k: v for k, v in rows(search_index).items() if k in kept} == clip_kept
    assert kept <= set(homes(search_index))


def test_spec_addon_207_i5_a_clip_regenerate_removes_the_files_frames_from_both_homes(search_index):
    gone, kept = _two_files(search_index)
    frames = gone & frame_ids_of_type(search_index, "clip")
    thumbnail = gone - frames
    frames_kept = {k: v for k, v in frame_rows(search_index).items() if k in kept}

    with database.get_search_db() as session:
        clip_worker._remove_clip_embeddings(session, "gone")
        session.commit()

    assert not frames & set(frame_rows(search_index))
    assert not frames & _vec_clip_ids(search_index)
    assert not frames & set(homes(search_index))
    assert thumbnail <= _vec_clip_ids(search_index)
    assert {k: v for k, v in frame_rows(search_index).items() if k in kept} == frames_kept
    assert kept <= set(homes(search_index))


def test_spec_addon_207_i5_orphan_cleanup_removes_frame_rows_without_a_vector_and_vectors_without_a_row(
    search_index,
):
    from app.indexer import cleanup_orphaned_embeddings

    set_moved(search_index)
    lib = Library(search_index)
    lost = lib.frame("vid", 1.0, random_vector(lib.dim, 1), stored=False)
    ghost = lib.frame("vid", 2.0, random_vector(lib.dim, 2), embedding=False, emb_id="ghost")
    fine = lib.frame("vid", 3.0, random_vector(lib.dim, 3))
    straggler = lib.frame("vid", 4.0, random_vector(lib.dim, 4), home="vec_clip")
    lib.commit()
    before_fine = frame_rows(search_index)[fine]
    assert ghost in frame_rows(search_index)

    cleanup_orphaned_embeddings()

    left = homes(search_index)
    assert lost not in left
    assert ghost not in frame_rows(search_index)
    assert frame_rows(search_index)[fine] == before_fine
    assert left[fine] == FRAME_TABLE
    assert left[straggler] == "vec_clip"
    assert straggler in _vec_clip_ids(search_index)


def test_spec_addon_207_item_12_the_null_repair_gives_a_frame_table_row_its_file_drive_with_both_vectors_kept(
    search_index,
):
    from app.indexer import repair_unkeyed_vec_rows

    set_moved(search_index)
    lib = Library(search_index)
    v = random_vector(lib.dim, 1)
    w = random_vector(lib.dim, 2)
    nulled = lib.frame("vid", 1.0, v, drive=OTHER, row_drive=NULL)
    lone = lib.frame(None, 2.0, w, row_drive=NULL)
    lib.commit()
    assert frame_rows(search_index)[nulled][0] is None

    repair_unkeyed_vec_rows()

    got = frame_rows(search_index)
    assert got[nulled] == expected_frame_row(OTHER, v)
    assert got[lone] == expected_frame_row(None, w)


# ---------------------------------------------------------------------------
# Item 13 / I8: a cross-drive move
# ---------------------------------------------------------------------------


@pytest.fixture()
def litloft(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'litloft.db'}", connect_args={"check_same_thread": False},
    )
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE files (id TEXT PRIMARY KEY, drive TEXT NOT NULL, "
            "file_path TEXT NOT NULL, filename TEXT NOT NULL, title TEXT, "
            "folder_path TEXT, description TEXT, file_size INTEGER, file_type TEXT, "
            "mime_type TEXT, duration REAL, deleted_at TEXT, missing_since TEXT)"
        ))
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    @contextmanager
    def _get_litloft_db():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    monkeypatch.setattr("app.database.get_litloft_db", _get_litloft_db)
    monkeypatch.setattr("app.indexer.get_litloft_db", _get_litloft_db)
    monkeypatch.setattr(
        "app.indexer.resolve_file_path", lambda drive, rel: f"/drives/{drive}/{rel}",
    )

    async def _open(*_args, **_kwargs):
        return True

    monkeypatch.setattr("app.policy_client.is_feature_enabled", _open)

    def place(file_id, drive):
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO files (id, drive, file_path, filename, title, folder_path, "
                "description, file_size, file_type, mime_type, duration) VALUES "
                "(:i, :d, :p, :n, 'T', '', '', 1, 'video', 'video/mp4', 60.0)"
            ), {"i": file_id, "d": drive, "p": f"moved/{file_id}.mp4", "n": f"{file_id}.mp4"})

    return place


def _move(file_ids):
    from app.indexer import IndexManager

    asyncio.run(IndexManager.__new__(IndexManager).handle_files_moved(file_ids))


def _file_drive(index, file_id):
    with index.engine.connect() as conn:
        return conn.execute(
            text("SELECT drive FROM indexed_files WHERE file_id = :f"), {"f": file_id},
        ).scalar()


def _seed_mover(index) -> tuple[set[str], dict]:
    """``mv`` on HOME with three frames (one on a stale drive) and a thumbnail;
    ``stay`` on HOME is not moved."""
    set_moved(index)
    lib = Library(index)
    dim = lib.dim
    mine = {
        lib.frame("mv", 10.0, at_score(dim, 0.95, 1)),
        lib.frame("mv", 40.0, at_score(dim, 0.94, 2)),
        lib.frame("mv", 70.0, at_score(dim, 0.93, 3), row_drive=THIRD),
    }
    lib.thumb("mv", at_score(dim, 0.92, 4), mime="video/mp4")
    lib.frame("stay", 10.0, at_score(dim, 0.90, 5))
    for i in range(30):
        lib.frame(f"pad{i}", 10.0, at_score(dim, 0.1, 100 + i))
        lib.frame(f"opad{i}", 10.0, at_score(dim, 0.1, 200 + i), drive=OTHER)
    lib.commit()
    return mine, frame_rows(index)


def test_spec_addon_207_i8_a_cross_drive_move_rekeys_the_files_frame_table_rows_byte_for_byte(
    search_index, litloft, api, monkeypatch,  # noqa: F811
):
    mine, before = _seed_mover(search_index)
    patch_everywhere(
        monkeypatch, "embed_text_clip",
        lambda *_a, **_k: unit(search_index.dim("vec_clip"), 0),
    )
    litloft("mv", OTHER)

    _move(["mv"])

    after = frame_rows(search_index)
    assert _file_drive(search_index, "mv") == OTHER
    for emb in mine:
        assert after[emb] == (OTHER, before[emb][1], before[emb][2]), emb
    assert {k: v for k, v in after.items() if k not in mine} == {
        k: v for k, v in before.items() if k not in mine
    }

    def seg_ids(drive):
        response = api("/search/scene-segments", {"q": "cat"}, drive=drive)
        assert response.status_code == 200, response.text
        return [s["file_id"] for s in response.json()["segments"]]

    assert "mv" in seg_ids(OTHER)
    assert "mv" not in seg_ids(HOME)


class _DenyFrameWrite:
    def _authorize(self, action, arg1, arg2, dbname, source):
        if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE) and arg1 == FRAME_TABLE:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _on_connect(self, dbapi_conn, _record):
        dbapi_conn.set_authorizer(self._authorize)

    def __enter__(self):
        event.listen(Engine, "connect", self._on_connect)
        database._search_engine.dispose()
        return self

    def __exit__(self, *exc):
        event.remove(Engine, "connect", self._on_connect)
        database._search_engine.dispose()


def test_spec_addon_207_i8_a_move_whose_frame_rekey_fails_leaves_the_file_and_its_rows_as_they_were(
    search_index, litloft,
):
    _mine, before = _seed_mover(search_index)
    clip_before = rows(search_index)
    litloft("mv", OTHER)

    with _DenyFrameWrite():
        try:
            _move(["mv"])
        except Exception:  # noqa: BLE001  raising is allowed; a half-applied move is not
            pass

    assert _file_drive(search_index, "mv") == HOME
    assert frame_rows(search_index) == before
    assert rows(search_index) == clip_before


# ---------------------------------------------------------------------------
# Item 14 / I5: the CLIP-dimension migration
# ---------------------------------------------------------------------------


def _moved_library(index) -> set[str]:
    set_moved(index)
    lib = Library(index)
    ids = {
        lib.frame("vid", 1.0, random_vector(lib.dim, 1)),
        lib.frame("vid", 2.0, random_vector(lib.dim, 2)),
        lib.frame("vid", 3.0, random_vector(lib.dim, 3), home="vec_clip"),
    }
    lib.thumb("pic", random_vector(lib.dim, 4))
    lib.commit()
    return ids


def _assert_migrated(index, dim):
    assert has_frame_table(index)
    assert frame_dim(index) == dim
    assert frame_rows(index) == {}
    assert index.dim("vec_clip") == dim
    with index.engine.connect() as conn:
        assert conn.execute(
            text("SELECT count(*) FROM embeddings WHERE embedding_type = 'clip'")
        ).scalar() == 0
    assert moved_flag(index) == "1"


def test_spec_addon_207_item_14_a_clip_dimension_change_empties_and_recreates_both_tables_and_keeps_the_flag(
    search_index, monkeypatch,
):
    _moved_library(search_index)
    new_dim = search_index.dim("vec_clip") + 1
    monkeypatch.setattr(database, "_get_clip_embedding_dim", lambda: new_dim)

    start()

    _assert_migrated(search_index, new_dim)


def test_spec_addon_207_item_14_a_frame_table_at_another_dimension_alone_triggers_the_migration(
    search_index,
):
    dim = search_index.dim("vec_clip")
    set_moved(search_index)
    if has_frame_table(search_index):
        search_index.sql(f"DROP TABLE {FRAME_TABLE}")
    search_index.sql(
        f"CREATE VIRTUAL TABLE {FRAME_TABLE} USING vec0(embedding_id TEXT PRIMARY KEY, "
        f"drive TEXT PARTITION KEY, vector int8[{dim - 1}] distance_metric=l2, "
        "+vector16 BLOB)"
    )
    search_index.add_file("vid", drive=HOME)
    search_index.add_embedding("old_frame", "vid", "clip", FRAME_TABLE)
    small = np.zeros(dim - 1, dtype=np.float32)
    small[0] = 1.0
    search_index.sql(
        f"INSERT INTO {FRAME_TABLE}(embedding_id, drive, vector, vector16) "
        "VALUES ('old_frame', :d, vec_int8(:q), :h)",
        d=HOME, q=(small * 127).astype(np.int8).tobytes(), h=small.astype("<f2").tobytes(),
    )

    start()

    _assert_migrated(search_index, dim)


@needs_ffmpeg
def test_spec_addon_207_i5_the_first_frame_write_after_a_dimension_migration_succeeds(
    search_index, monkeypatch, tmp_path,
):
    _moved_library(search_index)
    new_dim = search_index.dim("vec_clip") + 1
    monkeypatch.setattr(database, "_get_clip_embedding_dim", lambda: new_dim)
    start()
    _clip_ready(search_index, monkeypatch, dim=new_dim)
    search_index.add_file("vid2", drive=HOME, mime_type="video/mp4",
                          file_path=str(_cut_video(tmp_path)), duration=2.0)

    assert clip_worker._index_clip_sync("vid2") is True

    frames = _ids_of(search_index, "vid2", "clip")
    assert frames
    got = frame_rows(search_index)
    for emb in frames:
        assert got[emb] == expected_frame_row(HOME, unit(new_dim, 2)), emb


# ---------------------------------------------------------------------------
# Touch points: the image-clip retype of a frame homed in the frame table
# ---------------------------------------------------------------------------


def test_spec_addon_207_touch_point_an_image_clip_row_in_the_frame_table_is_retyped_into_vec_clip_as_float32(
    search_index,
):
    set_moved(search_index)
    lib = Library(search_index)
    v = random_vector(lib.dim, 11)
    emb = lib.frame("img", None, v, drive=OTHER, mime="image/jpeg")
    lib.commit()

    database._migrate_image_clip_to_clip_thumbnail()

    assert emb not in frame_rows(search_index)
    assert rows(search_index)[emb] == ("clip_thumbnail", OTHER, widened(v).tobytes())
    assert homes(search_index)[emb] == "vec_clip"
    assert [t for e, t, _ in search_index.embeddings("img") if e == emb] == ["clip_thumbnail"]
