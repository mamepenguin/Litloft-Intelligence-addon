"""SPEC-ADDON-211: the startup compaction of ``vec_text``, I7 and I8.

Every test reaches the compaction through ``init_search_db``, as a start does. A fresh
``search_index`` carries the frame-text split marker, so the split does not run.
"""

from __future__ import annotations

import collections
import logging
import shutil
import subprocess
import sys
import textwrap

import pytest
from sqlalchemy import text

import app.vec_partition as vec_partition
from tests.frame_text_split_db import marker, set_mixed, set_split
from tests.vec_partition_db import search_index, start  # noqa: F401
from tests.vec_text_slots import (
    allocated,
    chunk_size,
    dead,
    dead_by_partition,
    layout,
    live,
    pad_to_dead,
    seed_real_rows,
)

THRESHOLD = 100_000
COMPACT = "vec text compact"
OTHER_TABLES = (
    "embeddings", "indexed_files", "fts_text_content", "video_frame_texts",
    "video_frame_lines", "index_meta",
)

_Usage = collections.namedtuple("_Usage", "total used free")


@pytest.fixture(autouse=True)
def _drop_databases(tmp_path):
    # pytest keeps tmp_path until the session ends, and these databases are
    # large enough to fill a tmpfs /tmp under xdist.
    yield
    for leftover in tmp_path.glob("search.db*"):
        leftover.unlink(missing_ok=True)


def _compact_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(COMPACT)]


def _others(index) -> dict:
    out = {}
    with index.engine.connect() as conn:
        for table in OTHER_TABLES:
            out[table] = sorted(tuple(r) for r in conn.execute(text(f"SELECT * FROM {table}")))
    out["vec_clip"] = sorted(index.keyed("vec_clip").items())
    return out


def _sparse(index, target: int = THRESHOLD) -> dict[str, tuple[str, bytes]]:
    expected = seed_real_rows(index)
    pad_to_dead(index, target)
    return expected


def _required(index) -> int:
    return vec_partition._FREE_SPACE_FACTOR * live(index) * index.dim("vec_text") * 4


def _assert_compacted(index, expected) -> None:
    assert index.keyed("vec_text") == expected
    size = chunk_size(index)
    per_partition = dead_by_partition(index)
    assert per_partition, "vec_text has no chunk"
    assert all(d < size for d in per_partition.values()), per_partition


# ---------------------------------------------------------------------------
# I7: a rewrite at the threshold
# ---------------------------------------------------------------------------


def test_spec_addon_211_i7_a_start_with_100000_dead_slots_rewrites_vec_text_dense_and_nothing_else(
    search_index, caplog,
):
    expected = _sparse(search_index)
    rows_before, dead_before = live(search_index), dead(search_index)
    others = _others(search_index)
    search_index.engine.dispose()

    caplog.set_level(logging.DEBUG)
    start()

    _assert_compacted(search_index, expected)
    assert dead(search_index) < dead_before
    assert _others(search_index) == others
    assert marker(search_index) == "1"
    lines = _compact_lines(caplog)
    assert lines[0] == f"vec text compact: start rows={rows_before} dead={dead_before}", lines
    assert lines[1].startswith(f"vec text compact: done rows_copied={len(expected)} elapsed="), lines
    assert len(lines) == 2, lines
    assert search_index.wal_bytes() == 0


def test_spec_addon_211_i7_99999_dead_slots_is_left_alone_and_one_more_is_rewritten(
    search_index, caplog,
):
    expected = _sparse(search_index, THRESHOLD - 1)
    before = layout(search_index)
    keyed_before = search_index.keyed("vec_text")

    caplog.set_level(logging.DEBUG)
    start()

    assert layout(search_index) == before
    assert search_index.keyed("vec_text") == keyed_before
    assert _compact_lines(caplog) == []

    gone = next(i for i, (p, _) in expected.items() if p == "text_content")
    search_index.sql("DELETE FROM vec_text WHERE embedding_id = :i", i=gone)
    assert dead(search_index) == THRESHOLD
    expected.pop(gone)
    caplog.clear()
    start()

    _assert_compacted(search_index, expected)
    assert len(_compact_lines(caplog)) == 2, _compact_lines(caplog)


def test_spec_addon_211_i7_the_eval_snapshot_is_never_compacted(search_index, monkeypatch, caplog):
    expected = _sparse(search_index)
    before = layout(search_index)
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(search_index.path))

    caplog.set_level(logging.DEBUG)
    start()

    assert layout(search_index) == before
    assert _compact_lines(caplog) == []

    monkeypatch.delenv("INTELLIGENCE_SEARCH_DB_PATH")
    start()

    _assert_compacted(search_index, expected)


def test_spec_addon_211_i7_a_start_without_the_split_marker_does_not_compact(
    search_index, monkeypatch, caplog,
):
    """The split is refused for free disk, so the marker stays absent: the compaction
    must not run on that start. With the marker present again, it does."""
    expected = _sparse(search_index)
    set_mixed(search_index)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, 0))

    caplog.set_level(logging.DEBUG)
    start()

    assert marker(search_index) is None
    assert _compact_lines(caplog) == []
    assert dead(search_index) == THRESHOLD

    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**13, 0, 10**13))
    set_split(search_index)
    start()

    _assert_compacted(search_index, expected)


# ---------------------------------------------------------------------------
# I7 / I8: free disk
# ---------------------------------------------------------------------------


def test_spec_addon_211_i8_one_byte_short_of_the_free_disk_rule_refuses_and_the_next_start_compacts(
    search_index, monkeypatch, caplog,
):
    expected = _sparse(search_index)
    before = layout(search_index)
    keyed_before = search_index.keyed("vec_text")
    required = _required(search_index)
    free = required - 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, free))

    caplog.set_level(logging.DEBUG)
    start()

    assert layout(search_index) == before
    assert search_index.keyed("vec_text") == keyed_before
    assert _compact_lines(caplog) == [
        f"vec text compact: not enough free disk: free={free} required={required}"
    ]

    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, required))
    caplog.clear()
    start()

    _assert_compacted(search_index, expected)


def test_spec_addon_211_i8_a_failing_free_disk_lookup_is_logged_and_the_start_finishes(
    search_index, monkeypatch, caplog,
):
    expected = _sparse(search_index)
    before = layout(search_index)
    real = shutil.disk_usage

    def refuse(*_args, **_kwargs):
        raise OSError("disk usage unavailable")

    monkeypatch.setattr(vec_partition.shutil, "disk_usage", refuse)
    caplog.set_level(logging.DEBUG)
    start()

    assert layout(search_index) == before
    failed = [r for r in caplog.records if r.getMessage().startswith("vec text compact: failed")]
    assert len(failed) == 1, _compact_lines(caplog)
    assert failed[0].exc_info is not None or "disk usage unavailable" in failed[0].getMessage()
    assert not [m for m in _compact_lines(caplog) if m.startswith("vec text compact: start")]

    monkeypatch.setattr(vec_partition.shutil, "disk_usage", real)
    start()

    _assert_compacted(search_index, expected)


# ---------------------------------------------------------------------------
# I8: a failure partway, a killed process
# ---------------------------------------------------------------------------


def test_spec_addon_211_i8_an_error_mid_rewrite_rolls_back_slot_for_slot_and_the_next_start_compacts(
    search_index, caplog,
):
    """An embedding type vec0 cannot take as a partition value makes the copy fail
    inside the rewrite's transaction."""
    expected = _sparse(search_index)
    before = layout(search_index)
    keyed_before = search_index.keyed("vec_text")
    broken = next(i for i, (p, _) in expected.items() if p == "text_content")
    search_index.sql("UPDATE embeddings SET embedding_type = x'00' WHERE id = :i", i=broken)

    caplog.set_level(logging.DEBUG)
    start()

    assert layout(search_index) == before
    assert search_index.keyed("vec_text") == keyed_before
    lines = _compact_lines(caplog)
    assert lines[0].startswith("vec text compact: start"), lines
    failed = [r for r in caplog.records if r.getMessage().startswith("vec text compact: failed")]
    assert len(failed) == 1, lines
    assert failed[0].exc_info is not None or failed[0].getMessage() != "vec text compact: failed"
    assert not [m for m in lines if m.startswith("vec text compact: done")]
    assert search_index.wal_bytes() == 0

    search_index.sql(
        "UPDATE embeddings SET embedding_type = 'text_content' WHERE id = :i", i=broken,
    )
    start()

    _assert_compacted(search_index, expected)


def test_spec_addon_211_failure_a_process_killed_mid_rewrite_leaves_vec_text_and_the_next_start_compacts(
    search_index,
):
    expected = _sparse(search_index)
    before = layout(search_index)
    keyed_before = search_index.keyed("vec_text")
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
            if action == sqlite3.SQLITE_DROP_VTABLE and arg1 == "vec_text":
                dropped.append(arg1)
            if action == sqlite3.SQLITE_CREATE_VTABLE and arg1 == "vec_text" and dropped:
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
    assert search_index.keyed("vec_text") == keyed_before
    assert layout(search_index) == before

    start()

    _assert_compacted(search_index, expected)


@pytest.mark.parametrize("margin, rewrites", [(1e-9, False), (0.0, True)], ids=["under", "at"])
def test_spec_addon_211_i7_dead_slots_under_a_tenth_of_the_table_are_left_alone(
    search_index, monkeypatch, caplog, margin, rewrites,
):
    seed_real_rows(search_index)
    share = dead(search_index) / allocated(search_index)
    monkeypatch.setattr(vec_partition, "_COMPACT_MIN_DEAD_SLOTS", 1)
    monkeypatch.setattr(vec_partition, "_COMPACT_DEAD_SLOT_SHARE", share + margin)
    before = layout(search_index)

    caplog.set_level(logging.DEBUG)
    start()

    lines = _compact_lines(caplog)
    if rewrites:
        assert lines and lines[0].startswith("vec text compact: start"), lines
    else:
        assert lines == [], lines
        assert layout(search_index) == before
