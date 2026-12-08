"""SPEC-ADDON-203 items 9-12, failure cases, I4, I6, I7, I10 and the revised
SPEC-ADDON-022 I1 / I2: the one-time startup rebuild that moves a video's frame-text
vectors into the ``frame_text`` partition of ``vec_text``.

A mixed database is the one a build before SPEC-ADDON-203 left: every ``vec_text``
row keyed by its ``embeddings`` type, and no split marker.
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
from sqlalchemy import event
from sqlalchemy.engine import Engine

import app.vec_partition as vec_partition
from tests.frame_text_split_db import (
    AUDIO,
    DOC,
    LOFT_MIME,
    NULL,
    PICTURE,
    VIDEO,
    Row,
    add_rows,
    derived_partition,
    marker,
    put_orphan,
    set_mixed,
)
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    run_partition_migration,
    search_index,
    start,
)

UNTOUCHED_TABLES = (
    "embeddings", "indexed_files", "fts_text_content", "video_frame_texts",
    "video_frame_lines",
)

_Usage = collections.namedtuple("_Usage", "total used free")


def _layout(dim: int) -> list[Row]:
    seed = iter(range(1, 10_000))

    def row(file_id, mime, emb_id, etype, **kw):
        return Row(file_id, mime, emb_id, etype, random_vector(dim, next(seed)), **kw)

    return [
        row("doc1", DOC, "txt_doc1_0", "text_content", chunk_index=0),
        row("doc1", DOC, "txt_doc1_1", "text_content", chunk_index=1),
        row("doc1", DOC, "meta_doc1", "metadata"),
        row("pic1", PICTURE, "txt_pic1_0", "text_content", chunk_index=0),
        row("pic1", PICTURE, "vd_pic1", "vision_description"),
        row("vid1", VIDEO, "txt_vid1_0", "text_content", chunk_index=0),
        row("vid1", VIDEO, "txt_vid1_1", "text_content", chunk_index=1),
        row("vid1", VIDEO, "txt_vid1_2", "text_content", chunk_index=2),
        row("vid1", VIDEO, "wh_vid1_0", "whisper"),
        row("vid1", VIDEO, "wh_vid1_1", "whisper"),
        row("vid1", VIDEO, "meta_vid1", "metadata"),
        row("vid1", VIDEO, "tk_vid1", "tfidf_keywords"),
        row("vid1", VIDEO, "vvs_vid1", "video_visual_scene"),
        row("loft1", LOFT_MIME, "txt_loft1_0", "text_content", chunk_index=0),
        row("loft1", LOFT_MIME, "txt_loft1_1", "text_content", chunk_index=1),
        row("aud1", AUDIO, "wh_aud1", "whisper"),
        row("ghost", None, "txt_ghost_0", "text_content", chunk_index=0),
    ]


def _seed_mixed(index, *, orphans: int = 1) -> dict[str, tuple[str, bytes]]:
    """A mixed database; returns the ``vec_text`` rows the rebuild must leave."""
    rows = _layout(index.dim("vec_text"))
    add_rows(index, rows)
    for n in range(orphans):
        put_orphan(index, f"orph{n}", random_vector(index.dim("vec_text"), 900 + n))
    set_mixed(index)
    return {r.emb_id: (derived_partition(r), r.vector.tobytes()) for r in rows}


def _seed_bulk(index, n: int, *, frame_every: int = 3) -> dict[str, tuple[str, bytes]]:
    dim = index.dim("vec_text")
    rows = []
    for i in range(n):
        mime = VIDEO if i % frame_every == 0 else DOC
        rows.append(Row(f"f{i // 10}_{mime[0]}", mime, f"b{i:05d}", "text_content",
                        random_vector(dim, 5000 + i), chunk_index=i))
    add_rows(index, rows)
    set_mixed(index)
    return {r.emb_id: (derived_partition(r), r.vector.tobytes()) for r in rows}


def _snapshot(index) -> dict[str, list[tuple]]:
    from sqlalchemy import text

    out = {}
    with index.engine.connect() as conn:
        for table in UNTOUCHED_TABLES:
            out[table] = sorted(
                tuple(r) for r in conn.execute(text(f"SELECT * FROM {table}"))
            )
        out["index_meta"] = sorted(
            tuple(r) for r in conn.execute(
                text("SELECT key, value FROM index_meta WHERE key != 'vec_text_frame_split'")
            )
        )
    return out


def _int_in(message: str, value: int) -> bool:
    return re.search(rf"(?<![\d.]){value}(?![\d.])", message) is not None


class _VecTextWrites:
    """Records every write to ``vec_text`` or its shadow tables, on any connection
    the engine opens, through a SQLite authorizer."""

    WRITES = {
        sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_DROP_VTABLE, sqlite3.SQLITE_DROP_TABLE,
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
# I4 / I6 / item 11: the committed rebuild
# ---------------------------------------------------------------------------


def test_spec_addon_203_i4_the_rebuild_puts_every_row_in_its_derived_partition_byte_identical(
    search_index,
):
    expected = _seed_mixed(search_index)
    clip_before = search_index.keyed("vec_clip")

    start()

    assert search_index.keyed("vec_text") == expected
    assert search_index.keyed("vec_clip") == clip_before
    assert marker(search_index) == "1"


def test_spec_addon_203_i4_after_the_rebuild_each_partition_scan_finds_only_its_rows(
    search_index,
):
    expected = _seed_mixed(search_index)

    start()

    probe = random_vector(search_index.dim("vec_text"), 3)
    for partition in ("frame_text", "text_content"):
        found = search_index.knn("vec_text", probe, 50, partition)
        assert sorted(found) == sorted(i for i, (p, _) in expected.items() if p == partition)
    assert "txt_ghost_0" in search_index.knn("vec_text", probe, 50, "text_content")


def test_spec_addon_203_i6_the_rebuild_writes_no_other_table_and_leaves_no_wal(search_index):
    _seed_mixed(search_index)
    before = _snapshot(search_index)
    names_before = search_index.table_names()
    search_index.engine.dispose()

    start()

    assert marker(search_index) == "1"
    assert _snapshot(search_index) == before
    assert search_index.table_names() == names_before
    assert search_index.wal_bytes() == 0


def test_spec_addon_203_item_11_a_fresh_database_with_an_empty_vec_text_is_split(search_index):
    assert search_index.vectors("vec_text") == {}
    assert marker(search_index) == "1"


def test_spec_addon_203_item_11_an_emptied_mixed_table_gets_the_marker_and_no_rows(
    search_index,
):
    set_mixed(search_index)

    start()

    assert search_index.vectors("vec_text") == {}
    assert marker(search_index) == "1"


def test_spec_addon_203_item_8_the_rebuild_logs_a_start_and_an_end_line_with_its_counts(
    search_index, caplog,
):
    """37 rows with an ``embeddings`` row, 5 orphans: the start line names the row
    count and the estimated bytes, the end line the rows copied and the orphans."""
    expected = _seed_bulk(search_index, 37)
    for n in range(5):
        put_orphan(search_index, f"orph{n}", random_vector(search_index.dim("vec_text"), n))
    dim = search_index.dim("vec_text")

    caplog.set_level(logging.INFO)
    start()

    assert search_index.keyed("vec_text") == expected
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    start_lines = [
        m for m in infos
        if any(_int_in(m, n) and _int_in(m, n * dim * 4) for n in (37, 42))
    ]
    end_lines = [m for m in infos if _int_in(m, 37) and _int_in(m, 5) and m not in start_lines]
    assert len(start_lines) == 1, infos
    assert len(end_lines) == 1, infos
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


# ---------------------------------------------------------------------------
# I7 / failure cases: free disk, an error, a killed process, the eval snapshot
# ---------------------------------------------------------------------------


def test_spec_addon_203_i7_one_byte_short_of_the_free_disk_rule_skips_and_the_next_start_rebuilds(
    search_index, monkeypatch, caplog,
):
    expected = _seed_bulk(search_index, 30)
    before = search_index.keyed("vec_text")
    estimate = 30 * search_index.dim("vec_text") * 4
    required = vec_partition._FREE_SPACE_FACTOR * estimate
    free = required - 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, free))

    caplog.set_level(logging.INFO)
    start()

    assert search_index.keyed("vec_text") == before
    assert marker(search_index) is None
    refusals = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.ERROR
        and _int_in(r.getMessage(), free) and _int_in(r.getMessage(), required)
    ]
    assert len(refusals) == 1, [r.getMessage() for r in caplog.records]

    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, required))
    start()

    assert search_index.keyed("vec_text") == expected
    assert marker(search_index) == "1"


def test_spec_addon_203_i7_an_error_mid_rebuild_rolls_back_logs_and_the_next_start_rebuilds(
    search_index, caplog,
):
    """An embedding type vec0 cannot take as a partition value makes the copy back
    fail after the old ``vec_text`` was dropped."""
    expected = _seed_mixed(search_index)
    before = search_index.keyed("vec_text")
    names_before = search_index.table_names()
    search_index.sql("UPDATE embeddings SET embedding_type = x'00' WHERE id = 'wh_vid1_1'")

    caplog.set_level(logging.INFO)
    start()

    assert search_index.keyed("vec_text") == before
    assert marker(search_index) is None
    assert search_index.table_names() == names_before
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any(
        r.exc_info is not None or "mismatch" in r.getMessage() for r in errors
    ), [r.getMessage() for r in caplog.records]
    assert search_index.wal_bytes() == 0

    search_index.sql("UPDATE embeddings SET embedding_type = 'whisper' WHERE id = 'wh_vid1_1'")
    start()

    assert search_index.keyed("vec_text") == expected
    assert marker(search_index) == "1"


def test_spec_addon_203_i7_a_process_killed_after_the_drop_leaves_vec_text_as_it_was(
    search_index,
):
    """The process dies as it recreates ``vec_text``, after it dropped the old one
    inside the rebuild's transaction."""
    expected = _seed_mixed(search_index)
    before = search_index.keyed("vec_text")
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
    assert search_index.keyed("vec_text") == before
    assert marker(search_index) is None

    start()

    assert search_index.keyed("vec_text") == expected
    assert marker(search_index) == "1"


def test_spec_addon_203_i7_the_eval_snapshot_is_never_rebuilt(search_index, monkeypatch):
    expected = _seed_mixed(search_index)
    before = search_index.keyed("vec_text")
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(search_index.path))

    start()

    assert search_index.keyed("vec_text") == before
    assert marker(search_index) is None

    monkeypatch.delenv("INTELLIGENCE_SEARCH_DB_PATH")
    start()

    assert search_index.keyed("vec_text") == expected


# ---------------------------------------------------------------------------
# I10: once only
# ---------------------------------------------------------------------------


def test_spec_addon_203_i10_a_start_with_the_marker_present_copies_and_changes_nothing(
    search_index, caplog,
):
    """After one rebuild, a frame-text row written to ``text_content`` (an older
    build's write) stays there: the next start does not rebuild again."""
    _seed_bulk(search_index, 37)
    start()
    assert marker(search_index) == "1"
    dim = search_index.dim("vec_text")
    add_rows(search_index, [
        Row("late", VIDEO, "late_0", "text_content", random_vector(dim, 77),
            partition="text_content"),
    ])
    before = search_index.keyed("vec_text")
    count = len(before)

    caplog.clear()
    caplog.set_level(logging.INFO)
    with _VecTextWrites() as writes:
        search_index.engine.dispose()
        start()

    assert writes.seen == []
    assert search_index.keyed("vec_text") == before
    assert before["late_0"][0] == "text_content"
    assert not [
        r.getMessage() for r in caplog.records
        if r.levelno >= logging.INFO
        and (_int_in(r.getMessage(), count * dim * 4) or _int_in(r.getMessage(), count))
    ]


def test_spec_addon_203_i10_the_partition_migration_writes_the_marker_only_when_it_rebuilt_vec_text(
    search_index,
):
    """Revised SPEC-ADDON-022 I1: the migration itself derives ``frame_text``."""
    dim = search_index.dim("vec_text")
    set_mixed(search_index)

    search_index.downgrade("vec_clip")
    run_partition_migration()
    assert marker(search_index) is None

    search_index.downgrade("vec_text")
    rows = [
        Row("vid1", VIDEO, "txt_vid1_0", "text_content", random_vector(dim, 1)),
        Row("doc1", DOC, "txt_doc1_0", "text_content", random_vector(dim, 2)),
        Row("vid1", VIDEO, "wh_vid1_0", "whisper", random_vector(dim, 3)),
    ]
    add_rows(search_index, [
        Row(r.file_id, r.mime, r.emb_id, r.etype, r.vector, partition=NULL) for r in rows
    ])
    run_partition_migration()

    assert search_index.keyed("vec_text") == {
        r.emb_id: (derived_partition(r), r.vector.tobytes()) for r in rows
    }
    assert marker(search_index) == "1"

    search_index.downgrade("vec_clip")
    run_partition_migration()
    assert marker(search_index) == "1"


def test_spec_addon_203_item_9_a_start_that_needs_the_partition_migration_ends_split(
    search_index,
):
    """An unpartitioned ``vec_text`` holding frame text: one start partitions it with
    derived partitions and leaves the marker."""
    dim = search_index.dim("vec_text")
    set_mixed(search_index)
    search_index.downgrade("vec_text")
    rows = [
        Row("vid1", VIDEO, "txt_vid1_0", "text_content", random_vector(dim, 1)),
        Row("pic1", PICTURE, "txt_pic1_0", "text_content", random_vector(dim, 2)),
        Row("vid1", VIDEO, "meta_vid1", "metadata", random_vector(dim, 3)),
    ]
    add_rows(search_index, [
        Row(r.file_id, r.mime, r.emb_id, r.etype, r.vector, partition=NULL) for r in rows
    ])

    start()

    assert search_index.is_partitioned("vec_text")
    assert search_index.keyed("vec_text") == {
        r.emb_id: (derived_partition(r), r.vector.tobytes()) for r in rows
    }
    assert marker(search_index) == "1"


def test_spec_addon_203_item_12_a_text_model_change_leaves_the_marker(search_index):
    rows = _layout(search_index.dim("vec_text"))
    add_rows(search_index, [
        Row(r.file_id, r.mime, r.emb_id, r.etype, r.vector, partition=derived_partition(r))
        for r in rows
    ])
    assert marker(search_index) == "1"
    search_index.sql(
        "UPDATE index_meta SET value = 'some-other/model' WHERE key = 'text_embedding_model'"
    )

    start()

    assert search_index.vectors("vec_text") == {}
    assert search_index.is_partitioned("vec_text")
    assert marker(search_index) == "1"


def test_spec_addon_203_i7_an_error_before_the_rebuild_begins_lets_the_start_finish(
    search_index, caplog, monkeypatch,
):
    import app.vec_partition as vec_partition

    _seed_mixed(search_index)
    before = search_index.keyed("vec_text")

    def refuse(*_args, **_kwargs):
        raise OSError("disk usage unavailable")

    monkeypatch.setattr(vec_partition.shutil, "disk_usage", refuse)
    caplog.set_level(logging.INFO)
    start()

    assert search_index.keyed("vec_text") == before
    assert marker(search_index) is None
    assert any(
        r.levelno == logging.ERROR and r.exc_info is not None for r in caplog.records
    ), [r.getMessage() for r in caplog.records]
