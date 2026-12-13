"""SPEC-ADDON-204 items 5-7, I5, I6, I9 and the revised SPEC-ADDON-022 I3 / I9: every
writer of a frame row stores its file drive in the keyed state, a cross-drive move
carries the rows to the new drive, and the repair keys rows an older build left
without one.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import sqlite3
import subprocess
import time
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

import app.config as config
import app.database as database
from app.workers import clip as clip_worker
from tests.clip_drive_db import (
    HOME,
    NO_TYPE,
    NULL,
    OTHER,
    THIRD,
    Frames,
    hand_key,
    is_keyed,
    rows,
    unkey,
)
from tests.clip_frame_db import (
    expected_frame_row,
    frame_rows,
    set_unmoved,
)
from tests.scene_sections_db import Video, basis
from tests.search_endpoint_db import api, patch_everywhere  # noqa: F401
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    search_index,
    unit,
)


def _repair():
    from app.indexer import repair_unkeyed_vec_rows

    return repair_unkeyed_vec_rows()


def _knn(index, vector, k, etype, drive=None) -> list[tuple[str, float]]:
    sql = "SELECT embedding_id, distance FROM vec_clip WHERE vector MATCH :v AND k = :k"
    params = {"v": vector.tobytes(), "k": k}
    if etype is not None:
        sql += " AND embedding_type = :t"
        params["t"] = etype
    if drive is not None:
        sql += " AND drive = :d"
        params["d"] = drive
    with index.engine.connect() as conn:
        return sorted(
            ((r[0], round(float(r[1]), 6)) for r in conn.execute(
                text(sql + " ORDER BY distance"), params,
            )),
            key=lambda r: (r[1], r[0]),
        )


# ---------------------------------------------------------------------------
# Item 5 / I5: the CLIP worker
# ---------------------------------------------------------------------------


@pytest.fixture()
def clip_ready(search_index, monkeypatch):  # noqa: F811
    clip_dim = search_index.dim("vec_clip")
    fake_image = MagicMock()
    fake_image.convert.return_value = fake_image
    monkeypatch.setattr(clip_worker, "Image", MagicMock(open=lambda p: fake_image))
    monkeypatch.setattr(clip_worker, "validate_file_path", lambda p: True)
    monkeypatch.setattr(config, "validate_file_path", lambda _path: True)
    monkeypatch.setattr(
        clip_worker, "_generate_blip_caption_if_needed", lambda *a, **k: None,
    )
    monkeypatch.setattr(clip_worker, "embed_image", lambda image: unit(clip_dim, 2))
    monkeypatch.setattr(clip_worker, "embed_text_clip", lambda *a, **k: unit(clip_dim, 3))
    return search_index


def _image(index, tmp_path, file_id, drive):
    image = tmp_path / f"{file_id}.jpg"
    image.write_bytes(b"\xff\xd8\xff" + b"\x00" * 64)
    index.add_file(file_id, drive=drive, mime_type="image/jpeg", file_path=str(image))


def test_spec_addon_204_i5_the_clip_worker_stores_the_file_drive_keyed_and_todays_row_unkeyed(
    clip_ready, tmp_path,
):
    hand_key(clip_ready)
    _image(clip_ready, tmp_path, "img_keyed", OTHER)

    assert clip_worker._index_clip_sync("img_keyed") is True

    keyed = {i: v for i, v in rows(clip_ready).items()
             if i in {e for e, _, _ in clip_ready.embeddings("img_keyed")}}
    assert keyed and all(t == "clip_thumbnail" and d == OTHER for t, d, _ in keyed.values())

    unkey(clip_ready)
    _image(clip_ready, tmp_path, "img_unkeyed", HOME)

    assert clip_worker._index_clip_sync("img_unkeyed") is True

    assert clip_ready.assert_partition_matches_type("img_unkeyed") == ["clip_thumbnail"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_spec_addon_204_i5_a_scene_frame_written_by_the_clip_worker_carries_the_file_drive(
    clip_ready, tmp_path,
):
    hand_key(clip_ready)
    set_unmoved(clip_ready)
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
    clip_ready.add_file(
        "vid1", drive=OTHER, mime_type="video/mp4", file_path=str(video), duration=2.0,
    )

    assert clip_worker._index_clip_sync("vid1") is True

    ids = {e for e, t, _ in clip_ready.embeddings("vid1") if t == "clip"}
    assert ids
    got = rows(clip_ready)
    assert {got[i][1] for i in ids} == {OTHER}
    assert {got[i][0] for i in ids} == {"clip"}


# ---------------------------------------------------------------------------
# Item 5 / I5 / revised SPEC-ADDON-022 I3: rekey_vector via the image migration
# ---------------------------------------------------------------------------


def test_spec_addon_204_i5_the_image_clip_rekey_keeps_bytes_and_stores_the_file_drive(
    search_index,
):
    hand_key(search_index)
    dim = search_index.dim("vec_clip")
    expected = {}
    for n, drive in enumerate((HOME, OTHER, THIRD)):
        fid = f"img{n}"
        vec = random_vector(dim, 10 + n)
        search_index.add_file(fid, drive=drive, mime_type="image/jpeg")
        search_index.add_embedding(f"e_{fid}", fid, "clip", "vec_clip")
        search_index.put_vector("vec_clip", f"e_{fid}", vec, partition="clip")
        expected[f"e_{fid}"] = ("clip_thumbnail", drive, vec.tobytes())

    database._migrate_image_clip_to_clip_thumbnail()

    assert rows(search_index) == expected
    for drive in (HOME, OTHER, THIRD):
        found = _knn(search_index, random_vector(dim, 999), 10, "clip_thumbnail", drive)
        assert [i for i, _ in found] == [
            i for i, (_, d, _) in expected.items() if d == drive
        ]

    unkey(search_index)
    late = random_vector(dim, 77)
    search_index.add_file("img_late", drive=OTHER, mime_type="image/jpeg")
    search_index.add_embedding("e_img_late", "img_late", "clip", "vec_clip")
    search_index.put_vector("vec_clip", "e_img_late", late, partition="clip")

    database._migrate_image_clip_to_clip_thumbnail()

    assert search_index.keyed("vec_clip")["e_img_late"] == ("clip_thumbnail", late.tobytes())


# ---------------------------------------------------------------------------
# Item 7 / revised SPEC-ADDON-022 I9: the repair keys NULL-drive rows
# ---------------------------------------------------------------------------


def test_spec_addon_204_item_7_the_repair_keys_null_drive_and_null_type_rows_in_one_info_line(
    search_index, caplog,
):
    hand_key(search_index)
    f = Frames(search_index)
    seed = iter(range(1, 1000))
    vec = lambda: random_vector(f.dim, next(seed))  # noqa: E731
    null_drive = f.frame("vh", 1.0, None, drive=HOME, row_drive=NULL, vector=vec())
    null_drive_other = f.frame("vo", 1.0, None, drive=OTHER, row_drive=NULL,
                               etype="clip_thumbnail", vector=vec())
    null_type = f.frame("vh", 2.0, None, drive=HOME, partition=NO_TYPE, vector=vec())
    no_file = f.frame(None, 3.0, None, row_drive=NULL, vector=vec())
    keyed_ok = f.frame("vo", 4.0, None, drive=OTHER, vector=vec())
    f.frame(None, 0.0, None, embedding=False, emb_id="orphan", partition=NO_TYPE,
            vector=vec())
    expected = f.expected()
    f.commit()
    before_no_file = rows(search_index)[no_file]

    caplog.set_level(logging.INFO)
    _repair()

    got = rows(search_index)
    assert got == expected
    assert got[null_drive][1] == HOME
    assert got[null_drive_other][1] == OTHER
    assert got[null_type][:2] == ("clip", HOME)
    assert got[no_file] == before_no_file
    assert got[keyed_ok][1] == OTHER
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 1, infos
    assert re.search(r"(?<![\d.])3(?![\d.])", infos[0]), infos

    probe = random_vector(f.dim, 1)
    assert null_drive in [i for i, _ in _knn(search_index, probe, 10, "clip", HOME)]
    assert null_drive_other in [
        i for i, _ in _knn(search_index, probe, 10, "clip_thumbnail", OTHER)
    ]

    unkey(search_index)
    late = random_vector(f.dim, 4321)
    search_index.add_embedding("late_untyped", "vh", "clip", "vec_clip")
    search_index.put_vector("vec_clip", "late_untyped", late)

    _repair()

    assert search_index.keyed("vec_clip")["late_untyped"] == ("clip", late.tobytes())


def test_spec_addon_204_revised_022_i9_a_repair_that_raises_loses_no_null_drive_row_and_the_next_one_keys_them(
    search_index, monkeypatch,
):
    """NULL-drive rows over more than two transactions of the repair; one file's
    drive is a value vec0 cannot take as a partition value, so its re-insert fails.
    Each NULL-drive row gets a vec0 chunk of its own, hence the small batch."""
    monkeypatch.setattr("app.vec_partition._REPAIR_BATCH", 50)
    hand_key(search_index)
    f = Frames(search_index)
    for i in range(123):
        f.frame(f"v{i // 10}", float(i), None, row_drive=NULL,
                vector=random_vector(f.dim, 10_000 + i))
    bad = f.frame("bad", 1.0, None, row_drive=NULL, vector=random_vector(f.dim, 1))
    expected = f.expected()
    f.commit()
    search_index.sql("UPDATE indexed_files SET drive = x'00' WHERE file_id = 'bad'")

    try:
        _repair()
    except Exception:  # noqa: BLE001  raising is allowed; losing a vector is not
        pass

    after = rows(search_index)
    assert set(after) == set(expected)
    assert {i: (t, v) for i, (t, _, v) in after.items()} == {
        i: (t, v) for i, (t, _, v) in expected.items()
    }
    assert after[bad][1] is None
    assert all(d in (None, HOME) for _, d, _ in after.values())

    search_index.sql(f"UPDATE indexed_files SET drive = '{HOME}' WHERE file_id = 'bad'")
    _repair()

    assert rows(search_index) == expected


def test_spec_addon_204_item_7_a_null_drive_row_without_a_file_is_left_and_logs_nothing(
    search_index, caplog,
):
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    f = Frames(search_index)
    lone = f.frame(None, 3.0, None, row_drive=NULL, vector=random_vector(f.dim, 1))
    f.frame("vh", 1.0, None, vector=random_vector(f.dim, 2))
    f.commit()
    before = rows(search_index)
    assert before[lone][1] is None

    caplog.set_level(logging.INFO)
    _repair()

    assert rows(search_index) == before
    assert [r for r in caplog.records if r.levelno == logging.INFO] == []


# ---------------------------------------------------------------------------
# I9: the previous build against a keyed vec_clip
# ---------------------------------------------------------------------------


def test_spec_addon_204_i9_an_older_builds_insert_succeeds_and_its_type_knn_matches_the_unkeyed_table(
    search_index,
):
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    f = Frames(search_index)
    for i in range(40):
        drive = (HOME, OTHER, THIRD)[i % 3]
        f.frame(f"v{i}", float(i), None, drive=drive, vector=random_vector(f.dim, i))
        f.frame(f"p{i}", None, None, etype="clip_thumbnail", drive=drive,
                vector=random_vector(f.dim, 2000 + i))
    f.commit()
    dim = search_index.dim("vec_clip")
    search_index.add_file("old", drive=HOME)
    for n in range(5):
        search_index.add_embedding(f"old{n}", "old", "clip", "vec_clip")
        search_index.put_vector("vec_clip", f"old{n}", random_vector(dim, 500 + n),
                                partition="clip")
    probe = random_vector(dim, 4242)

    keyed = _knn(search_index, probe, 12, "clip")
    keyed_any = _knn(search_index, probe, 12, None)
    unkey(search_index)
    unkeyed = _knn(search_index, probe, 12, "clip")
    unkeyed_any = _knn(search_index, probe, 12, None)

    assert len(keyed) == 12
    assert keyed == unkeyed
    assert len(keyed_any) == 12
    assert keyed_any == unkeyed_any


# ---------------------------------------------------------------------------
# Item 6 / I6: a cross-drive move carries the frame rows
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


def _seed_mover(index) -> tuple[Frames, set[str], dict]:
    """``mv`` on HOME with 3 scene frames, a thumbnail and one row on a stale drive;
    ``stay`` on HOME is not moved."""
    hand_key(index)
    set_unmoved(index)
    f = Frames(index)
    mine = {
        f.frame("mv", 10.0, 0.95, drive=HOME),
        f.frame("mv", 40.0, 0.94, drive=HOME),
        f.frame("mv", 70.0, 0.93, drive=HOME),
        f.frame("mv", None, 0.92, drive=HOME, etype="clip_thumbnail"),
        f.frame("mv", 100.0, 0.91, drive=HOME, row_drive=THIRD),
    }
    f.frame("stay", 10.0, 0.90, drive=HOME)
    for i in range(30):
        f.frame(f"pad{i}", 10.0, 0.1, drive=HOME)
        f.frame(f"opad{i}", 10.0, 0.1, drive=OTHER)
    f.commit()
    return f, mine, rows(index)


def test_spec_addon_204_i6_a_cross_drive_move_carries_every_frame_row_to_the_new_drive(
    search_index, litloft, api, monkeypatch,  # noqa: F811
):
    _, mine, before = _seed_mover(search_index)
    patch_everywhere(
        monkeypatch, "embed_text_clip",
        lambda *_a, **_k: unit(search_index.dim("vec_clip"), 0),
    )
    litloft("mv", OTHER)

    _move(["mv"])

    after = rows(search_index)
    assert _file_drive(search_index, "mv") == OTHER
    for emb in mine:
        assert after[emb] == (before[emb][0], OTHER, before[emb][2]), emb
    assert {k: v for k, v in after.items() if k not in mine} == {
        k: v for k, v in before.items() if k not in mine
    }

    def seg_ids(drive):
        response = api("/search/scene-segments", {"q": "cat"}, drive=drive)
        assert response.status_code == 200, response.text
        return [s["file_id"] for s in response.json()["segments"]]

    assert "mv" in seg_ids(OTHER)
    assert "mv" not in seg_ids(HOME)

    unkey(search_index)
    plain_before = search_index.keyed("vec_clip")
    litloft("stay", THIRD)

    _move(["stay"])

    assert _file_drive(search_index, "stay") == THIRD
    assert search_index.keyed("vec_clip") == plain_before


class _DenyVecClipInsert:
    def _authorize(self, action, arg1, arg2, dbname, source):
        if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE) and arg1 == "vec_clip":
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


def test_spec_addon_204_i6_a_move_whose_rekey_fails_leaves_the_file_and_its_rows_as_they_were(
    search_index, litloft,
):
    _, mine, before = _seed_mover(search_index)
    litloft("mv", OTHER)

    with _DenyVecClipInsert():
        try:
            _move(["mv"])
        except Exception:  # noqa: BLE001  raising is allowed; a half-applied move is not
            pass

    assert _file_drive(search_index, "mv") == HOME
    assert rows(search_index) == before


# ---------------------------------------------------------------------------
# Item 5 / I5: the change-frame promotion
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


async def test_spec_addon_204_i5_a_promoted_change_frame_carries_its_files_drive(
    search_index, monkeypatch,  # noqa: F811
):
    from app import main

    monkeypatch.setattr(main, "init_litloft_db", lambda: None)
    hand_key(search_index)
    vid = Video(search_index, "vid", drive=OTHER)
    dim = vid.clip_dim
    vid.clip(0.0, basis(dim, 0)).clip(100.0, basis(dim, 1)).clip(200.0, basis(dim, 2))
    vid.change(50.0, basis(dim, 10))
    vid.commit()

    async with main.lifespan(main.app):
        moved = await _until(lambda: _change_rows(search_index) == [])
        await asyncio.sleep(0.5)

    assert moved, _change_rows(search_index)
    assert frame_rows(search_index)["chg_vid_50"] == expected_frame_row(
        OTHER, basis(dim, 10),
    )
    assert "chg_vid_50" not in rows(search_index)
