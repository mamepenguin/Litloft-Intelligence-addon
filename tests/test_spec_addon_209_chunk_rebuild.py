"""SPEC-ADDON-209: the frame table declared with ``chunk_size=128``, and the
one-time startup rebuild of an unchunked frame table.

Every test reaches the rebuild through ``init_search_db``, as a start does.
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

import pytest
from sqlalchemy import text

import app.database as database
import app.vec_partition as vec_partition
from tests.clip_drive_db import HOME, OTHER, THIRD, Frames, rows
from tests.clip_frame_db import (
    FRAME_TABLE,
    Library,
    expected_frame_row,
    frame_dim,
    frame_rows,
    has_frame_table,
    set_unmoved,
)
from tests.frame_chunk_db import (
    FAILED_LOG,
    REBUILD_LOG,
    STAGING,
    Hook,
    after_frame_drop,
    always,
    chunk_sizes,
    is_chunked,
    knn,
    seed_frames,
    unchunk,
)
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    search_index,
    start,
)

_Usage = collections.namedtuple("_Usage", "total used free")

_FRAME_DDL = re.compile(
    r"embedding_id\s+text\s+primary\s+key.*drive\s+text\s+partition\s+key.*"
    r"vector\s+int8\[(\d+)\]\s+distance_metric\s*=\s*l2.*\+vector16\s+blob",
    re.IGNORECASE | re.DOTALL,
)


def _rebuild_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if REBUILD_LOG in r.getMessage()]


def _failures(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.levelno == logging.ERROR and r.getMessage() == FAILED_LOG
    ]


def _others(index) -> dict:
    """Every table the rebuild must not write."""
    out = {"vec_clip": rows(index)}
    with index.engine.connect() as conn:
        for table in ("embeddings", "indexed_files", "index_meta"):
            out[table] = sorted(tuple(r) for r in conn.execute(text(f"SELECT * FROM {table}")))
    for table in ("vec_text", "vec_clip_change"):
        out[table] = sorted(index.keyed(table).items())
    return out


def _unchunked_with_rows(index, n: int, **kw) -> dict[str, tuple]:
    unchunk(index, **kw)
    assert not is_chunked(index)
    return seed_frames(index, n)


def _assert_rebuilt(index, expected: dict[str, tuple], dim: int) -> None:
    assert is_chunked(index), index.create_sql(FRAME_TABLE)
    assert frame_dim(index) == dim
    assert _FRAME_DDL.search(index.create_sql(FRAME_TABLE)), index.create_sql(FRAME_TABLE)
    assert frame_rows(index) == expected
    assert STAGING not in index.table_names()


# ---------------------------------------------------------------------------
# Item 1.1 / I4: tables this build creates are chunked
# ---------------------------------------------------------------------------


def test_spec_addon_209_i4_a_fresh_database_creates_the_frame_table_chunked_at_the_clip_dimension(
    search_index,
):
    sql = search_index.create_sql(FRAME_TABLE)
    assert sql is not None
    match = _FRAME_DDL.search(sql)
    assert match, sql
    assert int(match.group(1)) == search_index.dim("vec_clip")
    assert chunk_sizes(search_index) == [128], sql
    assert frame_rows(search_index) == {}


def test_spec_addon_209_i4_a_missing_frame_table_is_created_chunked_with_no_rebuild_line(
    search_index, caplog,
):
    search_index.sql(f"DROP TABLE {FRAME_TABLE}")
    assert not has_frame_table(search_index)

    caplog.set_level(logging.DEBUG)
    start()

    assert is_chunked(search_index), search_index.create_sql(FRAME_TABLE)
    assert frame_dim(search_index) == search_index.dim("vec_clip")
    assert frame_rows(search_index) == {}
    assert _rebuild_lines(caplog) == []


def test_spec_addon_209_i4_the_clip_dimension_migration_leaves_the_frame_table_chunked_empty_and_writable(
    search_index, monkeypatch,
):
    seed_frames(search_index, 5)
    new_dim = search_index.dim("vec_clip") + 8
    monkeypatch.setattr(database, "_get_clip_embedding_dim", lambda: new_dim)

    start()

    assert frame_dim(search_index) == new_dim
    assert is_chunked(search_index), search_index.create_sql(FRAME_TABLE)
    assert frame_rows(search_index) == {}
    lib = Library(search_index)
    v = random_vector(new_dim, 99)
    emb = lib.frame("after", 1.0, v, drive=OTHER, emb_id="after_0")
    lib.commit()
    assert frame_rows(search_index) == {emb: expected_frame_row(OTHER, v)}


# ---------------------------------------------------------------------------
# Items 1.5-1.8 / I1: the rebuild
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 129, 1205])
def test_spec_addon_209_i1_the_rebuild_keeps_every_id_drive_and_vector_and_ends_chunked(
    search_index, n,
):
    """129 rows cross one 128-row chunk; 1,205 cross one 1,024-row chunk. Every
    fourth row has a NULL drive."""
    expected = _unchunked_with_rows(search_index, n)
    dim = frame_dim(search_index)

    start()

    _assert_rebuilt(search_index, expected, dim)


def test_spec_addon_209_i1_a_frame_table_with_another_chunk_size_is_rebuilt_at_128(search_index):
    expected = _unchunked_with_rows(search_index, 40, chunk_size=256)
    assert chunk_sizes(search_index) == [256]
    dim = frame_dim(search_index)

    start()

    _assert_rebuilt(search_index, expected, dim)


def test_spec_addon_209_i7_the_rebuild_writes_no_other_table_and_leaves_a_zero_byte_wal(
    search_index,
):
    expected = _unchunked_with_rows(search_index, 60)
    dim = frame_dim(search_index)
    others = _others(search_index)
    names = search_index.table_names()
    search_index.engine.dispose()

    start()

    _assert_rebuilt(search_index, expected, dim)
    assert _others(search_index) == others
    assert search_index.table_names() == names
    assert search_index.wal_bytes() == 0


def test_spec_addon_209_item_1_7_the_rebuild_logs_its_start_and_done_lines_with_the_row_count(
    search_index, caplog,
):
    expected = _unchunked_with_rows(search_index, 37)
    dim = frame_dim(search_index)

    caplog.set_level(logging.DEBUG)
    start()

    _assert_rebuilt(search_index, expected, dim)
    lines = _rebuild_lines(caplog)
    assert lines.count(
        f"clip frame chunk rebuild: start rows=37 estimated_bytes={37 * 3 * dim}"
    ) == 1, lines
    done = [m for m in lines if re.fullmatch(
        r"clip frame chunk rebuild: done rows=37 elapsed=\d+\.\ds", m,
    )]
    assert len(done) == 1, lines
    assert len(lines) == 2, lines
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_spec_addon_209_i3_an_empty_unchunked_frame_table_ends_chunked_at_the_same_dimension_with_no_rebuild_line(
    search_index, caplog,
):
    dim = frame_dim(search_index)
    unchunk(search_index)
    assert not is_chunked(search_index)

    caplog.set_level(logging.DEBUG)
    with Hook() as hook:
        search_index.engine.dispose()
        start()

    assert is_chunked(search_index), search_index.create_sql(FRAME_TABLE)
    assert frame_dim(search_index) == dim
    assert frame_rows(search_index) == {}
    assert _rebuild_lines(caplog) == []
    assert not hook.writes_to(STAGING)
    assert STAGING not in search_index.table_names()


# ---------------------------------------------------------------------------
# I3 / I6: once only
# ---------------------------------------------------------------------------


def test_spec_addon_209_i3_a_start_on_a_chunked_frame_table_writes_it_not_and_logs_no_rebuild_line(
    search_index, caplog,
):
    expected = _unchunked_with_rows(search_index, 50)
    start()
    assert is_chunked(search_index), search_index.create_sql(FRAME_TABLE)
    sql = search_index.create_sql(FRAME_TABLE)

    caplog.clear()
    caplog.set_level(logging.DEBUG)
    with Hook() as hook:
        search_index.engine.dispose()
        start()

    assert hook.writes_to(FRAME_TABLE) == []
    assert _rebuild_lines(caplog) == []
    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == expected


def test_spec_addon_209_i6_an_older_builds_create_write_and_delete_keep_a_chunked_table_chunked(
    search_index, caplog,
):
    """What an older build runs against the frame table: its ``IF NOT EXISTS``
    create with the unchunked DDL, a frame write, a delete and a KNN."""
    expected = seed_frames(search_index, 20)
    assert is_chunked(search_index), search_index.create_sql(FRAME_TABLE)
    dim = frame_dim(search_index)
    sql = search_index.create_sql(FRAME_TABLE)

    search_index.sql(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {FRAME_TABLE} USING vec0(embedding_id TEXT "
        f"PRIMARY KEY, drive TEXT PARTITION KEY, vector int8[{dim}] distance_metric=l2, "
        "+vector16 BLOB)"
    )
    lib = Library(search_index)
    v = random_vector(dim, 4242)
    late = lib.frame("late", 9.0, v, drive=OTHER, emb_id="late_0")
    lib.commit()
    gone = sorted(expected)[0]
    search_index.sql(f"DELETE FROM {FRAME_TABLE} WHERE embedding_id = :i", i=gone)
    assert knn(search_index, v, 5, OTHER)[0][0] == late

    want = {k: val for k, val in expected.items() if k != gone}
    want[late] = expected_frame_row(OTHER, v)
    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == want

    caplog.set_level(logging.DEBUG)
    start()

    assert _rebuild_lines(caplog) == []
    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == want


def test_spec_addon_209_i3_the_eval_snapshot_is_never_rebuilt(search_index, monkeypatch, caplog):
    expected = _unchunked_with_rows(search_index, 30)
    dim = frame_dim(search_index)
    sql = search_index.create_sql(FRAME_TABLE)
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(search_index.path))

    caplog.set_level(logging.DEBUG)
    start()

    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == expected
    assert _rebuild_lines(caplog) == []

    monkeypatch.delenv("INTELLIGENCE_SEARCH_DB_PATH")
    start()

    _assert_rebuilt(search_index, expected, dim)


# ---------------------------------------------------------------------------
# Item 1.6 / I2: free disk
# ---------------------------------------------------------------------------


def test_spec_addon_209_i2_one_byte_short_of_the_free_disk_rule_writes_nothing_and_the_next_start_rebuilds(
    search_index, monkeypatch, caplog,
):
    expected = _unchunked_with_rows(search_index, 30)
    dim = frame_dim(search_index)
    sql = search_index.create_sql(FRAME_TABLE)
    required = int(vec_partition._FREE_SPACE_FACTOR * 30 * 3 * dim)
    free = required - 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, free))

    caplog.set_level(logging.DEBUG)
    search_index.engine.dispose()
    start()

    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == expected
    assert STAGING not in search_index.table_names()
    refusals = [
        r for r in caplog.records
        if r.getMessage()
        == f"clip frame chunk rebuild: not enough free disk: free={free} required={required}"
    ]
    assert len(refusals) == 1, _rebuild_lines(caplog)
    assert refusals[0].levelno == logging.ERROR
    assert not [m for m in _rebuild_lines(caplog) if "start rows=" in m]
    assert search_index.wal_bytes() == 0

    caplog.clear()
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, required))
    start()

    _assert_rebuilt(search_index, expected, dim)
    assert not [m for m in _rebuild_lines(caplog) if "not enough free disk" in m]


# ---------------------------------------------------------------------------
# Failure cases / I2
# ---------------------------------------------------------------------------


_DENIALS = {
    "staging create": always(sqlite3.SQLITE_CREATE_TABLE, STAGING),
    "copy out": always(sqlite3.SQLITE_INSERT, STAGING),
    "recreate": after_frame_drop(sqlite3.SQLITE_CREATE_VTABLE, FRAME_TABLE),
    "copy back": after_frame_drop(sqlite3.SQLITE_INSERT, FRAME_TABLE),
}


@pytest.mark.parametrize("where", sorted(_DENIALS))
def test_spec_addon_209_i2_a_statement_that_fails_rolls_back_logs_and_the_next_start_rebuilds(
    search_index, caplog, where,
):
    expected = _unchunked_with_rows(search_index, 45)
    dim = frame_dim(search_index)
    sql = search_index.create_sql(FRAME_TABLE)
    names = search_index.table_names()

    caplog.set_level(logging.DEBUG)
    with Hook(_DENIALS[where]):
        search_index.engine.dispose()
        start()
    search_index.engine.dispose()

    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == expected
    assert search_index.table_names() == names
    failures = _failures(caplog)
    assert len(failures) == 1, _rebuild_lines(caplog)
    assert failures[0].exc_info is not None
    assert not [m for m in _rebuild_lines(caplog) if "done rows=" in m]
    assert search_index.wal_bytes() == 0
    probe = random_vector(dim, 3)
    assert {e for e, _ in knn(search_index, probe, 4096, HOME)} == {
        e for e, (d, _, _) in expected.items() if d == HOME
    }

    start()

    _assert_rebuilt(search_index, expected, dim)


def test_spec_addon_209_i2_a_failing_recreate_of_an_empty_table_leaves_it_unchunked_and_the_next_start_recreates(
    search_index, caplog,
):
    dim = frame_dim(search_index)
    unchunk(search_index)
    sql = search_index.create_sql(FRAME_TABLE)

    caplog.set_level(logging.DEBUG)
    with Hook(after_frame_drop(sqlite3.SQLITE_CREATE_VTABLE, FRAME_TABLE)):
        search_index.engine.dispose()
        start()
    search_index.engine.dispose()

    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == {}
    failures = _failures(caplog)
    assert len(failures) == 1, _rebuild_lines(caplog)
    assert failures[0].exc_info is not None
    assert search_index.wal_bytes() == 0

    start()

    _assert_rebuilt(search_index, {}, dim)


def test_spec_addon_209_i2_a_failing_free_disk_lookup_is_logged_and_the_next_start_rebuilds(
    search_index, monkeypatch, caplog,
):
    expected = _unchunked_with_rows(search_index, 25)
    dim = frame_dim(search_index)
    sql = search_index.create_sql(FRAME_TABLE)
    real = shutil.disk_usage

    def refuse(*_args, **_kwargs):
        raise OSError("disk usage unavailable")

    monkeypatch.setattr(shutil, "disk_usage", refuse)
    caplog.set_level(logging.DEBUG)
    search_index.engine.dispose()
    start()

    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == expected
    failures = _failures(caplog)
    assert len(failures) == 1, _rebuild_lines(caplog)
    assert failures[0].exc_info is not None
    assert search_index.wal_bytes() == 0

    monkeypatch.setattr(shutil, "disk_usage", real)
    start()

    _assert_rebuilt(search_index, expected, dim)


def test_spec_addon_209_failure_a_process_killed_mid_rebuild_leaves_the_table_as_it_was(
    search_index,
):
    """The process dies as the frame table is recreated, after it was dropped inside
    the rebuild's transaction."""
    expected = _unchunked_with_rows(search_index, 33)
    dim = frame_dim(search_index)
    sql = search_index.create_sql(FRAME_TABLE)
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
            if action == sqlite3.SQLITE_DROP_VTABLE and arg1 == "{FRAME_TABLE}":
                dropped.append(arg1)
            if action == sqlite3.SQLITE_CREATE_VTABLE and arg1 == "{FRAME_TABLE}" and dropped:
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
    assert search_index.create_sql(FRAME_TABLE) == sql
    assert frame_rows(search_index) == expected
    assert STAGING not in search_index.table_names()

    start()

    _assert_rebuilt(search_index, expected, dim)


# ---------------------------------------------------------------------------
# Item 1.2 / I8: before the frame move
# ---------------------------------------------------------------------------


def test_spec_addon_209_i8_on_a_database_the_move_has_not_reached_the_rebuild_copies_no_row_and_the_move_fills_the_chunked_table(
    search_index, caplog,
):
    set_unmoved(search_index)
    f = Frames(search_index)
    expected = {}
    for i, drive in enumerate((HOME, HOME, OTHER, THIRD, OTHER)):
        v = random_vector(f.dim, 700 + i)
        emb = f.frame(f"vid{i % 3}_{drive}", float(i), None, drive=drive, vector=v)
        expected[emb] = expected_frame_row(drive, v)
    f.commit()
    unchunk(search_index)
    dim = frame_dim(search_index)

    caplog.set_level(logging.DEBUG)
    with Hook() as hook:
        search_index.engine.dispose()
        start()

    _assert_rebuilt(search_index, expected, dim)
    assert not hook.writes_to(STAGING)
    assert not [m for m in _rebuild_lines(caplog) if "start rows=" in m]


# ---------------------------------------------------------------------------
# I5: the same KNN on either form
# ---------------------------------------------------------------------------


def test_spec_addon_209_i5_every_frame_knn_returns_the_same_pairs_after_the_rebuild(search_index):
    """600 rows on two drives; ``k = 200`` cuts across several 128-row chunks."""
    unchunk(search_index)
    expected = seed_frames(search_index, 600, drives=(HOME, OTHER))
    dim = frame_dim(search_index)
    queries = [random_vector(dim, 5000 + n) for n in range(5)]

    def run():
        return {
            (n, k, d): knn(search_index, q, k, d)
            for n, q in enumerate(queries) for k in (50, 200, 4096) for d in (HOME, OTHER)
        }

    before = run()
    full = {key: dict(v) for key, v in before.items() if key[1] == 4096}

    start()

    _assert_rebuilt(search_index, expected, dim)
    after = run()
    for (n, k, d), was in before.items():
        now = after[(n, k, d)]
        assert len(now) == len(was), (n, k, d)
        assert [round(x, 4) for _, x in now] == [round(x, 4) for _, x in was], (n, k, d)
        cut = was[-1][1]
        assert {e for e, x in now if x < cut} == {e for e, x in was if x < cut}, (n, k, d)
        distances = full[(n, 4096, d)]
        for emb, dist in now:
            assert round(distances[emb], 4) == round(dist, 4), (n, k, d, emb)
