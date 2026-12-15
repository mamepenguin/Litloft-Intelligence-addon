"""SPEC-ADDON-212 items 9-13, the failure cases, I4, I7, I7b and the revised
SPEC-ADDON-022 I1 / I2, SPEC-ADDON-203 I10 and SPEC-ADDON-211 I7: the one-time startup
rebuild that gives ``vec_text`` a ``drive`` partition key, and every other rewrite of
``vec_text`` keeping it.

An unkeyed database is the one a build before SPEC-ADDON-212 left: ``vec_text``
partitioned by type only. Every rebuild is reached through ``init_search_db``, as a
start does.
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
from pathlib import Path

import pytest
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

import app.vec_partition as vec_partition
from tests.frame_text_split_db import marker, set_mixed
from tests.text_drive_db import (
    AUDIO,
    DOC,
    HOME,
    LOFT,
    NULL,
    OTHER,
    PICTURE,
    THIRD,
    VIDEO,
    Texts,
    has_spec_column_order,
    hand_key,
    is_keyed,
    plain_rows,
    rows,
    unkey,
)
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    run_partition_migration,
    search_index,
    start,
)
from tests.vec_text_slots import dead

REBUILD = "text drive rebuild"
ADDON_ROOT = Path(__file__).resolve().parents[1]
UNTOUCHED_TABLES = ("embeddings", "indexed_files", "index_meta")

_Usage = collections.namedtuple("_Usage", "total used free")


@pytest.fixture(autouse=True)
def _drop_databases(tmp_path):
    yield
    for leftover in tmp_path.glob("search.db*"):
        leftover.unlink(missing_ok=True)


def _lines(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage().startswith(REBUILD)]


def _layout(index) -> Texts:
    """Every kind of text row the rebuild meets, buffered but not committed."""
    t = Texts(index)
    seed = iter(range(1, 10_000))

    def vec():
        return random_vector(t.dim, next(seed))

    t.row("docA", "text_content", vec(), mime=DOC, drive=HOME, chunk_index=0)
    t.row("docA", "metadata", vec(), mime=DOC, drive=HOME)
    t.row("vidB", "whisper", vec(), mime=VIDEO, drive=OTHER)
    t.row("vidB", "tfidf_keywords", vec(), mime=VIDEO, drive=OTHER)
    t.row("vidB", "text_content", vec(), mime=VIDEO, drive=OTHER)
    t.row("vidB", "video_visual_scene", vec(), mime=VIDEO, drive=OTHER)
    t.row("loftC", "text_content", vec(), mime=LOFT, drive=THIRD)
    t.row("picD", "vision_description", vec(), mime=PICTURE, drive=HOME)
    t.row("picD", "text_content", vec(), mime=PICTURE, drive=HOME)
    t.row("audE", "whisper", vec(), mime=AUDIO, drive=THIRD)
    # a video's frame text still in text_content, as an older build left it
    t.row("vidB", "text_content", vec(), mime=VIDEO, drive=OTHER, partition="text_content")
    # an embeddings row whose file has no indexed_files row
    t.row(None, "metadata", vec())
    return t


def _seed_unkeyed(index, *, orphans: int = 1) -> dict[str, tuple]:
    """An unkeyed database with the split marker; returns the keyed rows the rebuild
    must leave."""
    unkey(index)
    t = _layout(index)
    for n in range(orphans):
        t.row(None, "text_content", random_vector(t.dim, 900 + n), embedding=False,
              emb_id=f"orph{n}")
    expected = t.expected()
    t.commit()
    assert not is_keyed(index)
    assert marker(index) == "1"
    return expected


def _seed_bulk(index, n: int) -> dict[str, tuple]:
    unkey(index)
    t = Texts(index)
    for i in range(n):
        t.row(f"d{i // 10}", "text_content", random_vector(t.dim, 5000 + i),
              drive=HOME if i % 3 else OTHER, chunk_index=i)
    expected = t.expected()
    t.commit()
    return expected


def _snapshot(index) -> dict[str, list]:
    out = {}
    with index.engine.connect() as conn:
        for table in UNTOUCHED_TABLES:
            out[table] = sorted(
                tuple(r) for r in conn.execute(text(f"SELECT * FROM {table}"))
            )
    out["vec_clip"] = sorted(index.keyed("vec_clip").items())
    return out


def _pad_past(index, target: int) -> None:
    """Orphan rows, each in a partition of its own, until ``vec_text`` has at least
    ``target`` dead slots."""
    dim = index.dim("vec_text")
    n = 0
    while dead(index) < target:
        index.put_vector("vec_text", f"orphan_{n:05d}", random_vector(dim, 7000 + n),
                         partition=f"pad{n:03d}")
        n += 1


class _VecTextWrites:
    """Records every write to ``vec_text`` or its shadow tables, on any connection the
    engine opens, through a SQLite authorizer."""

    WRITES = {
        sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_DROP_VTABLE, sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_CREATE_VTABLE,
    }

    def __init__(self):
        self.seen: list[tuple[int, str]] = []

    def _authorize(self, action, arg1, arg2, dbname, source):
        if action in self.WRITES and arg1 and str(arg1).startswith("vec_text"):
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
# Item 13: creation with the key
# ---------------------------------------------------------------------------


def test_spec_addon_212_item_13_a_fresh_database_creates_vec_text_keyed_in_the_spec_column_order(
    search_index,
):
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    assert has_spec_column_order(search_index), search_index.create_sql("vec_text")
    assert rows(search_index) == {}


def test_spec_addon_212_item_13_a_text_model_migration_recreates_vec_text_keyed(search_index):
    unkey(search_index)
    t = Texts(search_index)
    t.row("d", "text_content", random_vector(t.dim, 1))
    t.commit()
    search_index.sql(
        "UPDATE index_meta SET value = 'some-other/model' WHERE key = 'text_embedding_model'"
    )

    start()

    assert is_keyed(search_index), search_index.create_sql("vec_text")
    assert has_spec_column_order(search_index)
    assert rows(search_index) == {}


def test_spec_addon_212_item_13_the_partition_migration_creates_vec_text_keyed_with_file_drives(
    search_index,
):
    """Revised SPEC-ADDON-022 I1: an unpartitioned ``vec_text`` is partitioned by type
    and drive in one start; an orphan is dropped, a row without a file keeps a NULL
    drive."""
    search_index.downgrade("vec_text")
    t = _layout(search_index)
    expected = t.expected()
    dim = t.dim
    t.commit()
    search_index.put_vector("vec_text", "orph0", random_vector(dim, 900))

    start()

    assert search_index.is_partitioned("vec_text")
    assert rows(search_index) == expected


# ---------------------------------------------------------------------------
# I4 / items 9, 10, 12: the committed drive rebuild
# ---------------------------------------------------------------------------


def test_spec_addon_212_i4_the_rebuild_keys_every_row_by_its_derived_partition_and_file_drive_byte_identical(
    search_index,
):
    expected = _seed_unkeyed(search_index)
    clip_before = search_index.keyed("vec_clip")

    start()

    assert is_keyed(search_index), search_index.create_sql("vec_text")
    assert has_spec_column_order(search_index)
    assert rows(search_index) == expected
    assert [e for e, (_, d, _) in expected.items() if d is None] == ["t00012"]
    assert search_index.keyed("vec_clip") == clip_before


def test_spec_addon_212_i4_after_the_rebuild_a_drive_and_type_scan_finds_exactly_that_drives_rows(
    search_index,
):
    expected = _seed_unkeyed(search_index)

    start()

    assert is_keyed(search_index), search_index.create_sql("vec_text")
    probe = random_vector(search_index.dim("vec_text"), 3).tobytes()
    for drive in (HOME, OTHER, THIRD):
        for partition in {p for p, _, _ in expected.values()}:
            with search_index.engine.connect() as conn:
                found = [
                    r[0] for r in conn.execute(
                        text(
                            "SELECT embedding_id FROM vec_text WHERE vector MATCH :v "
                            "AND k = 50 AND embedding_type = :t AND drive = :d"
                        ),
                        {"v": probe, "t": partition, "d": drive},
                    )
                ]
            assert sorted(found) == sorted(
                i for i, (p, d, _) in expected.items() if p == partition and d == drive
            ), (drive, partition)


def test_spec_addon_212_i7b_the_rebuild_writes_no_other_table_and_leaves_no_wal(search_index):
    _seed_unkeyed(search_index)
    before = _snapshot(search_index)
    names_before = search_index.table_names()
    search_index.engine.dispose()

    start()

    assert is_keyed(search_index)
    assert _snapshot(search_index) == before
    assert search_index.table_names() == names_before
    assert search_index.wal_bytes() == 0


@pytest.mark.parametrize("n", [0, 1], ids=["empty", "one-row"])
def test_spec_addon_212_item_12_a_small_unkeyed_vec_text_is_recreated_keyed(search_index, n):
    expected = _seed_bulk(search_index, n)
    assert not is_keyed(search_index)

    start()

    assert is_keyed(search_index)
    assert rows(search_index) == expected


def test_spec_addon_212_i4_the_rebuild_keeps_vectors_of_more_than_one_sqlite_vec_chunk(
    search_index,
):
    """1,205 rows: more than one 1,024-row chunk of the vec0 table."""
    expected = _seed_bulk(search_index, 1205)

    start()

    assert rows(search_index) == expected
    assert {d for _, d, _ in expected.values()} == {HOME, OTHER}


def test_spec_addon_212_item_12_the_rebuild_logs_a_start_and_an_end_line_with_its_counts(
    search_index, caplog,
):
    """37 rows, no orphans: the start line names the row count and the estimated
    bytes, the end line the rows copied and no orphans."""
    expected = _seed_bulk(search_index, 37)
    dim = search_index.dim("vec_text")

    caplog.set_level(logging.INFO)
    start()

    assert rows(search_index) == expected
    infos = [r.getMessage() for r in _lines(caplog) if r.levelno == logging.INFO]
    assert len(infos) == 2, infos
    assert infos[0] == f"{REBUILD}: start rows=37 estimated_bytes={37 * dim * 4}", infos
    assert re.fullmatch(
        rf"{REBUILD}: done rows_copied=37 orphans_dropped=0 elapsed=[0-9.]+s", infos[1],
    ), infos
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_spec_addon_212_failure_an_orphan_is_dropped_and_counted_in_the_end_line(
    search_index, caplog,
):
    expected = _seed_unkeyed(search_index, orphans=5)

    caplog.set_level(logging.INFO)
    start()

    assert rows(search_index) == expected
    done = [r.getMessage() for r in _lines(caplog) if ": done " in r.getMessage()]
    assert len(done) == 1, [r.getMessage() for r in _lines(caplog)]
    assert re.fullmatch(
        rf"{REBUILD}: done rows_copied={len(expected)} orphans_dropped=5 elapsed=[0-9.]+s",
        done[0],
    ), done


def test_spec_addon_212_item_11_without_the_split_marker_the_split_keys_vec_text_and_no_drive_rebuild_runs(
    search_index, caplog,
):
    """The frame-text split goes through ``_rebuild``, so it leaves the table keyed,
    with derived partitions and file drives, and the drive rebuild then has nothing
    to do."""
    expected = _seed_unkeyed(search_index, orphans=0)
    set_mixed(search_index)

    caplog.set_level(logging.INFO)
    start()

    assert marker(search_index) == "1"
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    assert rows(search_index) == expected
    assert _lines(caplog) == []


# ---------------------------------------------------------------------------
# I7 / failure cases: free disk, an error, a killed process, the eval snapshot
# ---------------------------------------------------------------------------


def test_spec_addon_212_i7_one_byte_short_of_the_free_disk_rule_skips_and_the_next_start_rebuilds(
    search_index, monkeypatch, caplog,
):
    expected = _seed_bulk(search_index, 30)
    before = plain_rows(search_index)
    required = vec_partition._FREE_SPACE_FACTOR * 30 * search_index.dim("vec_text") * 4
    free = required - 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, free))

    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert plain_rows(search_index) == before
    lines = _lines(caplog)
    assert [(r.levelno, r.getMessage()) for r in lines] == [
        (logging.ERROR, f"{REBUILD}: not enough free disk: free={free} required={required}"),
    ]

    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, required))
    start()

    assert is_keyed(search_index)
    assert rows(search_index) == expected


def test_spec_addon_212_i7_an_error_mid_rebuild_rolls_back_logs_and_the_next_start_rebuilds(
    search_index, caplog,
):
    """An embedding type vec0 cannot take as a partition value makes the copy back
    fail after the old ``vec_text`` was dropped."""
    expected = _seed_unkeyed(search_index)
    before = plain_rows(search_index)
    names_before = search_index.table_names()
    search_index.sql("UPDATE embeddings SET embedding_type = x'00' WHERE id = 't00003'")

    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert plain_rows(search_index) == before
    assert search_index.table_names() == names_before
    failed = [
        r for r in _lines(caplog)
        if r.levelno == logging.ERROR
        and r.getMessage().startswith(f"{REBUILD} failed; retrying at next start")
    ]
    assert len(failed) == 1, [r.getMessage() for r in caplog.records]
    assert failed[0].exc_info is not None or failed[0].getMessage() != (
        f"{REBUILD} failed; retrying at next start"
    )
    assert not [r for r in _lines(caplog) if ": done " in r.getMessage()]
    assert search_index.wal_bytes() == 0

    search_index.sql("UPDATE embeddings SET embedding_type = 'whisper' WHERE id = 't00003'")
    start()

    assert is_keyed(search_index)
    assert rows(search_index) == expected


def test_spec_addon_212_i7_an_error_before_the_copy_begins_lets_the_start_finish(
    search_index, caplog, monkeypatch,
):
    expected = _seed_unkeyed(search_index)
    before = plain_rows(search_index)
    real_disk_usage = vec_partition.shutil.disk_usage

    def refuse(*_args, **_kwargs):
        raise OSError("disk usage unavailable")

    monkeypatch.setattr(vec_partition.shutil, "disk_usage", refuse)
    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert plain_rows(search_index) == before
    assert any(
        r.levelno == logging.ERROR and r.exc_info is not None for r in _lines(caplog)
    ), [r.getMessage() for r in caplog.records]

    monkeypatch.setattr(vec_partition.shutil, "disk_usage", real_disk_usage)
    start()

    assert rows(search_index) == expected


def test_spec_addon_212_i7_a_process_killed_after_the_drop_leaves_vec_text_as_it_was(
    search_index,
):
    """The process dies as it recreates ``vec_text``, after it dropped the old one
    inside the rebuild's transaction."""
    expected = _seed_unkeyed(search_index)
    before = plain_rows(search_index)
    search_index.engine.dispose()

    script = textwrap.dedent(f"""
        import os
        import sqlite3
        import sys
        from pathlib import Path
        sys.path.insert(0, {str(ADDON_ROOT)!r})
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
        [sys.executable, "-c", script], cwd=ADDON_ROOT, capture_output=True, text=True,
        timeout=300,
    )

    assert proc.returncode == 37, proc.stderr[-2000:]
    assert not is_keyed(search_index)
    assert plain_rows(search_index) == before

    start()

    assert rows(search_index) == expected


def test_spec_addon_212_i7_the_eval_snapshot_is_never_rebuilt(search_index, monkeypatch, caplog):
    expected = _seed_unkeyed(search_index)
    before = plain_rows(search_index)
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(search_index.path))

    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert plain_rows(search_index) == before
    assert _lines(caplog) == []

    monkeypatch.delenv("INTELLIGENCE_SEARCH_DB_PATH")
    start()

    assert rows(search_index) == expected


# ---------------------------------------------------------------------------
# I7: once only
# ---------------------------------------------------------------------------


def test_spec_addon_212_i7_a_start_in_the_keyed_state_copies_no_row_and_logs_no_rebuild_line(
    search_index, caplog,
):
    """A row an older build wrote without a drive stays as it is: the start does not
    rebuild again (the repair is not part of ``init_search_db``)."""
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    t = Texts(search_index)
    for i in range(37):
        t.row(f"d{i // 10}", "text_content", random_vector(t.dim, i))
    t.commit()
    dim = search_index.dim("vec_text")
    search_index.add_file("late", drive=HOME, mime_type="text/plain")
    search_index.add_embedding("late_0", "late", "text_content", "vec_text")
    search_index.put_vector(
        "vec_text", "late_0", random_vector(dim, 77), partition="text_content",
    )
    before = rows(search_index)
    assert before["late_0"][1] is None

    caplog.clear()
    caplog.set_level(logging.INFO)
    with _VecTextWrites() as writes:
        search_index.engine.dispose()
        start()

    assert writes.seen == []
    assert rows(search_index) == before
    assert _lines(caplog) == []


# ---------------------------------------------------------------------------
# I4 / item 9 / revised SPEC-ADDON-211 I7: the other rewrites keep the key
# ---------------------------------------------------------------------------


def test_spec_addon_212_i4_a_compaction_of_a_keyed_vec_text_stays_keyed_and_heals_null_and_stale_row_drives(
    search_index, caplog,
):
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    t = Texts(search_index)
    for i in range(20):
        row_drive = NULL if i % 3 == 0 else THIRD if i % 3 == 1 else None
        kwargs = {} if row_drive is None else {"row_drive": row_drive}
        t.row(f"d{i // 4}", "text_content", random_vector(t.dim, 100 + i),
              drive=(HOME, OTHER)[i % 2], chunk_index=i, **kwargs)
    expected = t.expected()
    t.commit()
    _pad_past(search_index, 100_000)
    search_index.engine.dispose()

    caplog.set_level(logging.INFO)
    start()

    assert any(r.getMessage().startswith("vec text compact: done") for r in caplog.records)
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    assert rows(search_index) == expected


def test_spec_addon_212_i4_a_compaction_of_an_unkeyed_vec_text_keys_it_and_no_drive_rebuild_runs(
    search_index, caplog,
):
    unkey(search_index)
    t = Texts(search_index)
    for i in range(20):
        t.row(f"d{i // 4}", "text_content", random_vector(t.dim, 100 + i),
              drive=(HOME, OTHER)[i % 2], chunk_index=i)
    expected = t.expected()
    t.commit()
    _pad_past(search_index, 100_000)
    search_index.engine.dispose()

    caplog.set_level(logging.INFO)
    start()

    assert any(r.getMessage().startswith("vec text compact: done") for r in caplog.records)
    assert rows(search_index) == expected
    assert _lines(caplog) == []


def test_spec_addon_212_revised_022_i2_a_partition_migration_of_vec_clip_alone_leaves_keyed_vec_text_rows(
    search_index,
):
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    t = _layout(search_index)
    t.commit()
    hand_key(search_index)
    before = rows(search_index)
    search_index.downgrade("vec_clip")

    run_partition_migration()

    assert search_index.is_partitioned("vec_clip")
    assert rows(search_index) == before
