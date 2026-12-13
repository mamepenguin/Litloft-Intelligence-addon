"""SPEC-ADDON-204 items 8-11, failure cases, I4, I7, I8 and the revised SPEC-ADDON-022
I1 / I2: the one-time startup rebuild that gives ``vec_clip`` a ``drive`` partition key.

An unkeyed database is the one a build before SPEC-ADDON-204 left: ``vec_clip``
partitioned by type only.
"""

from __future__ import annotations

import collections
import logging
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap

import numpy as np
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

import app.database as database
import app.vec_partition as vec_partition
from tests.clip_drive_db import (
    HOME,
    NO_TYPE,
    OTHER,
    Frames,
    file_drives,
    has_spec_column_order,
    hand_key,
    is_keyed,
    rows,
    unkey,
)
from tests.clip_frame_db import (
    FRAME_TABLE,
    expected_frame_row,
    frame_rows,
    q8,
)
from tests.frame_text_split_db import (
    VIDEO,
    Row,
    add_rows,
    marker,
    set_mixed,
)
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    run_partition_migration,
    search_index,
    start,
)

UNTOUCHED_TABLES = ("embeddings", "indexed_files", "index_meta")
OTHER_VEC_TABLES = ("vec_text", "vec_clip_change")

_Usage = collections.namedtuple("_Usage", "total used free")


def _int_in(message: str, value: int) -> bool:
    return re.search(rf"(?<![\d.]){value}(?![\d.])", message) is not None


def _layout(index) -> Frames:
    """Every kind of frame row the rebuild meets, buffered but not committed."""
    f = Frames(index)
    dim = f.dim
    seed = iter(range(1, 10_000))

    def vec():
        return random_vector(dim, next(seed))

    f.file("pic", drive=HOME, mime="image/jpeg")
    f.frame("vidA", 1.0, None, drive=HOME, vector=vec())
    f.frame("vidA", 2.0, None, drive=HOME, vector=vec())
    f.frame("vidA", None, None, etype="clip_thumbnail", drive=HOME, vector=vec())
    f.frame("vidB", 3.0, None, drive=OTHER, vector=vec())
    f.frame("vidB", 4.0, None, drive=OTHER, vector=vec())
    f.frame("pic", None, None, etype="clip_thumbnail", drive=HOME, vector=vec())
    # stored under a partition that is not its embeddings type
    f.frame("vidB", 5.0, None, drive=OTHER, partition="clip_thumbnail", vector=vec())
    # stored without a type, as code older than the type key wrote it
    f.frame("vidA", 6.0, None, drive=HOME, partition=NO_TYPE, vector=vec())
    # an embeddings row whose file has no indexed_files row
    f.frame(None, 7.0, None, vector=vec())
    return f


def _seed_unkeyed(index, *, orphans: int = 1) -> dict[str, tuple]:
    """An unkeyed database; returns the keyed rows the rebuild must leave."""
    unkey(index)
    f = _layout(index)
    for n in range(orphans):
        f.frame(None, 0.0, None, embedding=False, emb_id=f"orph{n}",
                vector=random_vector(f.dim, 900 + n))
    expected = f.expected()
    f.commit()
    assert not is_keyed(index)
    return expected


def _seed_bulk(index, n: int) -> dict[str, tuple]:
    unkey(index)
    f = Frames(index)
    for i in range(n):
        f.frame(f"v{i // 10}", float(i), None, drive=HOME if i % 3 else OTHER,
                vector=random_vector(f.dim, 5000 + i))
    expected = f.expected()
    f.commit()
    return expected


def _plain_rows(index) -> dict[str, tuple]:
    """embedding_id -> (type, vector bytes) of an unkeyed vec_clip."""
    return index.keyed("vec_clip")


def _moved(index, expected: dict[str, tuple]) -> tuple[dict, dict]:
    """``expected`` split into the rows ``vec_clip`` and the frame table hold after
    a start moves its ``clip`` frames."""
    drives = file_drives(index)
    clip_rows = {i: v for i, v in expected.items() if v[0] != "clip"}
    frames = {
        i: expected_frame_row(drives.get(i), np.frombuffer(v[2], dtype=np.float32))
        for i, v in expected.items() if v[0] == "clip"
    }
    return clip_rows, frames


def _assert_moved(index, expected: dict[str, tuple]) -> None:
    clip_rows, frames = _moved(index, expected)
    assert rows(index) == clip_rows
    assert frame_rows(index) == frames


def _snapshot(index) -> dict[str, list]:
    out = {}
    with index.engine.connect() as conn:
        for table in UNTOUCHED_TABLES:
            out[table] = sorted(
                tuple(r) for r in conn.execute(text(f"SELECT * FROM {table}"))
            )
    for table in OTHER_VEC_TABLES:
        out[table] = sorted(index.keyed(table).items())
    return out


class _VecClipWrites:
    """Records every write to ``vec_clip`` or its shadow tables, on any connection
    the engine opens, through a SQLite authorizer."""

    WRITES = {
        sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_DROP_VTABLE, sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_CREATE_VTABLE,
    }

    def __init__(self):
        self.seen: list[tuple[int, str]] = []

    def _authorize(self, action, arg1, arg2, dbname, source):
        if (
            action in self.WRITES and arg1 and str(arg1).startswith("vec_clip")
            and not str(arg1).startswith("vec_clip_change")
        ):
            self.seen.append((action, arg1))
        return sqlite3.SQLITE_OK

    def _on_connect(self, dbapi_conn, _record):
        dbapi_conn.set_authorizer(self._authorize)

    def __enter__(self):
        event.listen(Engine, "connect", self._on_connect)
        return self

    def __exit__(self, *exc):
        event.remove(Engine, "connect", self._on_connect)


# ---------------------------------------------------------------------------
# Item 11: creation with the key
# ---------------------------------------------------------------------------


def test_spec_addon_204_item_11_a_fresh_database_creates_vec_clip_keyed_in_the_spec_column_order(
    search_index,
):
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    assert has_spec_column_order(search_index), search_index.create_sql("vec_clip")
    assert rows(search_index) == {}


def test_spec_addon_204_item_11_the_clip_dimension_migration_recreates_vec_clip_keyed(
    search_index, monkeypatch,
):
    unkey(search_index)
    f = Frames(search_index)
    f.frame("v", 1.0, 0.9)
    f.commit()
    new_dim = search_index.dim("vec_clip") + 1
    monkeypatch.setattr(database, "_get_clip_embedding_dim", lambda: new_dim)

    start()

    assert search_index.dim("vec_clip") == new_dim
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    assert has_spec_column_order(search_index)


def test_spec_addon_204_item_11_the_partition_migration_creates_vec_clip_keyed_with_file_drives(
    search_index,
):
    """Revised SPEC-ADDON-022 I1: an unpartitioned ``vec_clip`` is partitioned by
    type and drive in one start; an orphan is dropped, a row without a file keeps
    a NULL drive."""
    search_index.downgrade("vec_clip")
    f = _layout(search_index)
    f.frame(None, 0.0, None, embedding=False, emb_id="orph0",
            vector=random_vector(f.dim, 900))
    expected = f.expected()
    f.commit()

    start()

    assert search_index.is_partitioned("vec_clip")
    assert rows(search_index) == {k: v for k, v in expected.items() if v[0] != "clip"}
    assert frame_rows(search_index) == _moved(search_index, expected)[1]


# ---------------------------------------------------------------------------
# I4 / item 10: the committed rebuild
# ---------------------------------------------------------------------------


def test_spec_addon_204_i4_the_rebuild_keys_every_row_by_its_type_and_file_drive_byte_identical(
    search_index,
):
    expected = _seed_unkeyed(search_index)
    text_before = search_index.keyed("vec_text")

    start()

    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    _assert_moved(search_index, expected)
    assert expected["e00009"][1] is None
    assert search_index.keyed("vec_text") == text_before


def test_spec_addon_204_i4_after_the_rebuild_a_drive_and_type_scan_finds_exactly_that_drives_rows(
    search_index,
):
    expected = _seed_unkeyed(search_index)

    start()

    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    probe = random_vector(search_index.dim("vec_clip"), 3).tobytes()
    for drive in (HOME, OTHER):
        with search_index.engine.connect() as conn:
            thumbs = [
                r[0] for r in conn.execute(
                    text(
                        "SELECT embedding_id FROM vec_clip WHERE vector MATCH :v "
                        "AND k = 50 AND embedding_type = :t AND drive = :d"
                    ),
                    {"v": probe, "t": "clip_thumbnail", "d": drive},
                )
            ]
        assert sorted(thumbs) == sorted(
            i for i, (t, d, _) in expected.items() if t == "clip_thumbnail" and d == drive
        ), (drive, "clip_thumbnail")
        with search_index.engine.connect() as conn:
            frames = [
                r[0] for r in conn.execute(
                    text(
                        f"SELECT embedding_id FROM {FRAME_TABLE} WHERE vector MATCH "
                        "vec_int8(:v) AND k = 50 AND drive = :d"
                    ),
                    {"v": q8(random_vector(search_index.dim("vec_clip"), 3)).tobytes(),
                     "d": drive},
                )
            ]
        assert sorted(frames) == sorted(
            i for i, (t, d, _) in expected.items() if t == "clip" and d == drive
        ), (drive, "clip")


def test_spec_addon_204_i8_the_rebuild_writes_no_other_table_and_leaves_no_wal(search_index):
    _seed_unkeyed(search_index)
    before = _snapshot(search_index)
    names_before = search_index.table_names()
    search_index.engine.dispose()

    vec_partition.rebuild_clip_drive_partition(search_index.engine, str(search_index.path))

    assert is_keyed(search_index)
    assert _snapshot(search_index) == before
    assert search_index.table_names() == names_before
    assert search_index.wal_bytes() == 0


def test_spec_addon_204_item_10_an_empty_unkeyed_vec_clip_is_recreated_keyed(search_index):
    unkey(search_index)
    assert not is_keyed(search_index)

    start()

    assert is_keyed(search_index)
    assert rows(search_index) == {}


def test_spec_addon_204_item_8_the_rebuild_logs_a_start_and_an_end_line_with_its_counts(
    search_index, caplog,
):
    """37 rows with an ``embeddings`` row, 5 orphans: the start line names the row
    count and the estimated bytes, the end line the rows copied and the orphans."""
    expected = _seed_bulk(search_index, 37)
    f = Frames(search_index)
    for n in range(5):
        f.frame(None, 0.0, None, embedding=False, emb_id=f"orph{n}",
                vector=random_vector(f.dim, n))
    f.commit()
    dim = search_index.dim("vec_clip")

    caplog.set_level(logging.INFO)
    start()

    _assert_moved(search_index, expected)
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    start_lines = [
        m for m in infos if m.startswith("clip drive rebuild: start")
    ]
    end_lines = [
        m for m in infos if m.startswith("clip drive rebuild: done")
    ]
    assert len(start_lines) == 1, infos
    assert len(end_lines) == 1, infos
    assert any(
        _int_in(start_lines[0], n) and _int_in(start_lines[0], n * dim * 4)
        for n in (37, 42)
    )
    assert _int_in(end_lines[0], 37) and _int_in(end_lines[0], 5)
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_spec_addon_204_item_8_one_start_runs_the_frame_text_split_and_the_drive_rebuild(
    search_index,
):
    expected = _seed_unkeyed(search_index)
    set_mixed(search_index)
    dim = search_index.dim("vec_text")
    add_rows(search_index, [
        Row("vidtext", VIDEO, "txt_vid_0", "text_content", random_vector(dim, 1)),
    ])

    start()

    assert marker(search_index) == "1"
    assert search_index.keyed("vec_text")["txt_vid_0"][0] == "frame_text"
    _assert_moved(search_index, expected)


# ---------------------------------------------------------------------------
# I7 / failure cases: free disk, an error, a killed process, the eval snapshot
# ---------------------------------------------------------------------------


def test_spec_addon_204_i7_one_byte_short_of_the_free_disk_rule_skips_and_the_next_start_rebuilds(
    search_index, monkeypatch, caplog,
):
    expected = _seed_bulk(search_index, 30)
    before = _plain_rows(search_index)
    estimate = 30 * search_index.dim("vec_clip") * 4
    required = vec_partition._FREE_SPACE_FACTOR * estimate
    free = required - 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, free))

    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert _plain_rows(search_index) == before
    refusals = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.ERROR
        and _int_in(r.getMessage(), free) and _int_in(r.getMessage(), required)
    ]
    assert len(refusals) == 1, [r.getMessage() for r in caplog.records]

    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, required))
    start()

    assert is_keyed(search_index)
    _assert_moved(search_index, expected)


def test_spec_addon_204_i7_an_error_mid_rebuild_rolls_back_logs_and_the_next_start_rebuilds(
    search_index, caplog,
):
    """An embedding type vec0 cannot take as a partition value makes the copy back
    fail after the old ``vec_clip`` was dropped."""
    expected = _seed_unkeyed(search_index)
    before = _plain_rows(search_index)
    names_before = search_index.table_names()
    search_index.sql("UPDATE embeddings SET embedding_type = x'00' WHERE id = 'e00004'")

    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert _plain_rows(search_index) == before
    assert search_index.table_names() == names_before
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any(
        r.exc_info is not None or "mismatch" in r.getMessage() for r in errors
    ), [r.getMessage() for r in caplog.records]
    assert search_index.wal_bytes() == 0

    search_index.sql("UPDATE embeddings SET embedding_type = 'clip' WHERE id = 'e00004'")
    start()

    assert is_keyed(search_index)
    _assert_moved(search_index, expected)


def test_spec_addon_204_i7_an_error_before_the_rebuild_begins_lets_the_start_finish(
    search_index, caplog, monkeypatch,
):
    expected = _seed_unkeyed(search_index)
    before = _plain_rows(search_index)
    real_disk_usage = vec_partition.shutil.disk_usage

    def refuse(*_args, **_kwargs):
        raise OSError("disk usage unavailable")

    monkeypatch.setattr(vec_partition.shutil, "disk_usage", refuse)
    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert _plain_rows(search_index) == before
    assert any(
        r.levelno == logging.ERROR and r.exc_info is not None for r in caplog.records
    ), [r.getMessage() for r in caplog.records]

    monkeypatch.setattr(vec_partition.shutil, "disk_usage", real_disk_usage)
    start()

    _assert_moved(search_index, expected)


def test_spec_addon_204_i7_a_process_killed_after_the_drop_leaves_vec_clip_as_it_was(
    search_index,
):
    """The process dies as it recreates ``vec_clip``, after it dropped the old one
    inside the rebuild's transaction."""
    expected = _seed_unkeyed(search_index)
    before = _plain_rows(search_index)
    search_index.engine.dispose()

    script = textwrap.dedent(f"""
        import os
        import sqlite3
        import sys
        from pathlib import Path
        sys.path.insert(0, "/app")
        import tests.conftest
        from sqlalchemy import event
        from sqlalchemy.engine import Engine
        import app.database as database

        dropped = []

        def authorize(action, arg1, arg2, dbname, source):
            if action == sqlite3.SQLITE_DROP_VTABLE and arg1 == "vec_clip":
                dropped.append(arg1)
            if action == sqlite3.SQLITE_CREATE_VTABLE and arg1 == "vec_clip" and dropped:
                os._exit(37)
            return sqlite3.SQLITE_OK

        real_connect = sqlite3.connect

        def connect(*args, **kwargs):
            conn = real_connect(*args, **kwargs)
            conn.set_authorizer(authorize)
            return conn

        sqlite3.connect = connect
        event.listen(
            Engine, "connect", lambda dbapi_conn, _r: dbapi_conn.set_authorizer(authorize),
        )
        path = Path({str(search_index.path)!r})
        database._resolve_search_db_path = lambda: path
        database.init_search_db()
    """)
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd="/app", capture_output=True, text=True,
        timeout=300,
    )

    assert proc.returncode == 37, proc.stderr[-2000:]
    assert not is_keyed(search_index)
    assert _plain_rows(search_index) == before

    start()

    _assert_moved(search_index, expected)


def test_spec_addon_204_i7_the_eval_snapshot_is_never_rebuilt(search_index, monkeypatch):
    expected = _seed_unkeyed(search_index)
    before = _plain_rows(search_index)
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(search_index.path))

    start()

    assert not is_keyed(search_index)
    assert _plain_rows(search_index) == before

    monkeypatch.delenv("INTELLIGENCE_SEARCH_DB_PATH")
    start()

    _assert_moved(search_index, expected)


# ---------------------------------------------------------------------------
# I8: once only
# ---------------------------------------------------------------------------


def test_spec_addon_204_i8_a_start_in_the_keyed_state_copies_no_row_and_logs_no_rebuild_line(
    search_index, caplog,
):
    """A row an older build wrote without a drive stays as it is: the start does
    not rebuild again (the repair is not part of ``init_search_db``)."""
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    f = Frames(search_index)
    for i in range(37):
        f.frame(f"v{i // 10}", float(i), None, etype="clip_thumbnail",
                vector=random_vector(f.dim, i))
    f.commit()
    dim = search_index.dim("vec_clip")
    search_index.add_file("late", drive=HOME)
    search_index.add_embedding("late_0", "late", "clip_thumbnail", "vec_clip")
    search_index.put_vector(
        "vec_clip", "late_0", random_vector(dim, 77), partition="clip_thumbnail",
    )
    before = rows(search_index)
    count = len(before)
    assert before["late_0"][1] is None

    caplog.clear()
    caplog.set_level(logging.INFO)
    with _VecClipWrites() as writes:
        search_index.engine.dispose()
        start()

    assert writes.seen == []
    assert rows(search_index) == before
    assert not [
        r.getMessage() for r in caplog.records
        if r.levelno >= logging.INFO
        and (_int_in(r.getMessage(), count * dim * 4) or _int_in(r.getMessage(), count))
    ]


def test_spec_addon_204_revised_022_i2_a_partition_migration_of_vec_text_alone_leaves_keyed_vec_clip_rows(
    search_index,
):
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    f = _layout(search_index)
    f.commit()
    hand_key(search_index)
    before = rows(search_index)
    search_index.downgrade("vec_text")

    run_partition_migration()

    assert search_index.is_partitioned("vec_text")
    assert rows(search_index) == before


def test_spec_addon_204_i4_the_rebuild_keeps_vectors_of_more_than_one_sqlite_vec_chunk(
    search_index,
):
    """1,205 rows: more than one 1,024-row chunk of the vec0 table."""
    expected = _seed_bulk(search_index, 1205)

    start()

    clip_rows, frames = _moved(search_index, expected)
    assert rows(search_index) == clip_rows
    assert frame_rows(search_index) == frames
    assert {d for _, d, _ in clip_rows.values()} | {
        d for d, _, _ in frames.values()
    } == {HOME, OTHER}
    assert np.frombuffer(frames["e00001"][1], dtype=np.int8).shape == (
        search_index.dim("vec_clip"),
    )
