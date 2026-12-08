"""Vector tables partitioned by ``embedding_type``.

``vec_text``, ``vec_clip`` and ``vec_clip_change`` carry the embedding type as a
sqlite-vec partition key, so a ``MATCH`` constrained to one type scans only that
type's rows. These helpers are the one place that knows the schema: the DDL, how
a row is written with its partition value, the one-time migration of an
unpartitioned table, the one-time split of a video's frame text into its own
partition, and the repair of rows stored without a partition value.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import OperationalError

logger = logging.getLogger(__name__)

VEC_TABLES = ("vec_clip", "vec_clip_change", "vec_text")

#: The partition a video's on-screen text lives in, apart from the text partitions.
FRAME_TEXT = "frame_text"
#: The ``index_meta`` row that marks a database whose frame text was moved.
FRAME_TEXT_SPLIT_KEY = "vec_text_frame_split"
#: Every type a ``vec_text`` writer produces except ``frame_text`` and
#: ``video_visual_scene``.
TEXT_PARTITIONS = (
    "metadata",
    "whisper",
    "text_content",
    "tfidf_keywords",
    "vision_description",
)

_FRAME_TEXT_SOURCE_TYPE = "text_content"
_FRAME_TEXT_SOURCE_FILE_TYPE = "video"

_PARTITION_RE = re.compile(r"embedding_type\s+TEXT\s+PARTITION\s+KEY", re.IGNORECASE)
_DRIVE_RE = re.compile(r"\bdrive\s+TEXT\s+PARTITION\s+KEY", re.IGNORECASE)
_DIM_RE = re.compile(r"float\[(\d+)\]")

#: Free space the migration needs, as a multiple of the vector bytes it copies.
#: Measured on 200,000 768-dim rows: the WAL peaked at 2.3x the vectors before
#: commit, and the checkpoint then grew the file by 1.3x while the WAL still held
#: its pages.
_FREE_SPACE_FACTOR = 4

_REPAIR_BATCH = 500

#: Page cache for the frame-text split, in KiB as ``PRAGMA cache_size`` takes it.
_SPLIT_CACHE_KIB = -524288


def vec_table_ddl(
    table: str, dim: int, *, if_not_exists: bool = False, drive_key: bool = False,
) -> str:
    guard = "IF NOT EXISTS " if if_not_exists else ""
    columns = "embedding_id TEXT PRIMARY KEY, embedding_type TEXT PARTITION KEY, "
    if drive_key:
        columns += "drive TEXT PARTITION KEY, "
    columns += f"vector float[{dim}]"
    return f"CREATE VIRTUAL TABLE {guard}{table} USING vec0({columns})"


def insert_vector_sql(table: str, *, drive_key: bool = False) -> str:
    """The INSERT every writer uses, binding ``:id``, ``:type`` and ``:vec``.

    With ``drive_key`` the row drive comes from the embedding's file, through a
    scalar subquery: a file that is gone yields NULL, and the row is still
    inserted.
    """
    if drive_key:
        return (
            f"INSERT INTO {table}(embedding_id, embedding_type, drive, vector) "
            "VALUES(:id, :type, (SELECT f.drive FROM embeddings e "
            "JOIN indexed_files f ON f.file_id = e.file_id WHERE e.id = :id), :vec)"
        )
    return (
        f"INSERT INTO {table}(embedding_id, embedding_type, vector) "
        f"VALUES(:id, :type, :vec)"
    )


def derived_partition(embedding_type: str, file_type: str | None) -> str:
    """The partition of an embedding: ``frame_text`` for a video's text, else its type."""
    if (
        embedding_type == _FRAME_TEXT_SOURCE_TYPE
        and file_type == _FRAME_TEXT_SOURCE_FILE_TYPE
    ):
        return FRAME_TEXT
    return embedding_type


def derived_partition_sql(embedding_type: str, file_type: str) -> str:
    """``derived_partition`` as SQL, over the column expressions it is given."""
    return (
        f"CASE WHEN {embedding_type} = '{_FRAME_TEXT_SOURCE_TYPE}' "
        f"AND {file_type} = '{_FRAME_TEXT_SOURCE_FILE_TYPE}' "
        f"THEN '{FRAME_TEXT}' ELSE {embedding_type} END"
    )


def frame_text_row_sql(alias: str) -> str:
    """A SQL condition true of the frame-text rows of ``embeddings`` as ``alias``."""
    return (
        f"({alias}.embedding_type = '{_FRAME_TEXT_SOURCE_TYPE}' AND EXISTS ("
        f"SELECT 1 FROM indexed_files ft WHERE ft.file_id = {alias}.file_id "
        f"AND ft.file_type = '{_FRAME_TEXT_SOURCE_FILE_TYPE}'))"
    )


def is_frame_text_split(conn: Connection) -> bool:
    """Whether the database has the ``frame_text`` split marker.

    Missing ``index_meta`` means a database older than the vector tables.
    """
    try:
        row = conn.execute(
            text("SELECT value FROM index_meta WHERE key = :k"),
            {"k": FRAME_TEXT_SPLIT_KEY},
        ).fetchone()
    except (OperationalError, sqlite3.OperationalError):
        return False
    return row is not None and row[0] == "1"


def read_vectors(conn, table: str, embedding_ids: Iterable[str]) -> dict[str, bytes]:
    """The stored vector of each of ``embedding_ids``, read one id at a time.

    ``embedding_id = :id`` is answered from the primary key, while ``IN`` with
    two or more ids scans the whole table: measured at 1-2.5 s on 1.7 M rows
    against about 0 ms per ``=``. An id with no row, or a NULL or empty
    vector, is left out.
    """
    if table not in VEC_TABLES:
        raise ValueError(f"not a vec table: {table}")
    vectors: dict[str, bytes] = {}
    for embedding_id in dict.fromkeys(embedding_ids):
        rows = conn.execute(
            text(
                f"SELECT embedding_id, vector FROM {table} "
                "WHERE embedding_id = :id"
            ),
            {"id": embedding_id},
        ).fetchall()
        for stored_id, blob in rows:
            if blob:
                vectors[stored_id] = bytes(blob)
    return vectors


def is_partitioned(conn: Connection, table: str) -> bool:
    row = conn.execute(
        text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = :n"),
        {"n": table},
    ).fetchone()
    return row is not None and _PARTITION_RE.search(row[0] or "") is not None


def is_clip_drive_keyed(conn) -> bool:
    """Whether ``vec_clip`` carries the ``drive`` partition key, read now."""
    row = conn.execute(
        text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_clip'"),
    ).fetchone()
    return row is not None and _DRIVE_RE.search(row[0] or "") is not None


def _clip_drive_keyed_raw(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_clip'",
    ).fetchone()
    return row is not None and _DRIVE_RE.search(row[0] or "") is not None


def rekey_vector(conn: Connection, table: str, embedding_id: str, embedding_type: str) -> bool:
    """Move one vec row to ``embedding_type``'s partition, keeping its bytes.

    sqlite-vec rejects an UPDATE of a partition key column, so the row is
    deleted and inserted again. Returns False when the row does not exist.
    """
    row = conn.execute(
        text(f"SELECT vector FROM {table} WHERE embedding_id = :id"),
        {"id": embedding_id},
    ).fetchone()
    if row is None:
        return False
    conn.execute(text(f"DELETE FROM {table} WHERE embedding_id = :id"), {"id": embedding_id})
    conn.execute(
        text(insert_vector_sql(
            table, drive_key=table == "vec_clip" and is_clip_drive_keyed(conn),
        )),
        {"id": embedding_id, "type": embedding_type, "vec": row[0]},
    )
    return True


# ---------------------------------------------------------------------------
# One-time migration of unpartitioned tables
# ---------------------------------------------------------------------------


def migrate_if_needed(engine: Engine, db_path: str) -> None:
    """Rebuild every unpartitioned vec table as a partitioned one, atomically.

    Runs on a raw connection in autocommit mode with an explicit BEGIN, because
    pysqlite commits DDL on its own when it manages the transaction, and a DROP
    committed alone would lose the table's vectors.
    """
    raw = engine.raw_connection()
    try:
        dbapi: sqlite3.Connection = raw.driver_connection
        previous = dbapi.isolation_level
        dbapi.isolation_level = None
        try:
            _migrate(dbapi, db_path)
        finally:
            dbapi.isolation_level = previous
    finally:
        raw.close()


def _pending_tables(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    pending = []
    for table in VEC_TABLES:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,),
        ).fetchone()
        if row is None or _PARTITION_RE.search(row[0] or ""):
            continue
        match = _DIM_RE.search(row[0] or "")
        if match is None:
            raise RuntimeError(f"vec partition migration: no float[N] column in {table}")
        pending.append((table, int(match.group(1))))
    return pending


def _migrate(conn: sqlite3.Connection, db_path: str) -> None:
    pending = _pending_tables(conn)
    if not pending:
        return

    _checkpoint(conn)
    rows = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t, _ in pending}
    estimated = sum(rows[t] * dim * 4 for t, dim in pending)
    required = _FREE_SPACE_FACTOR * estimated
    free = shutil.disk_usage(Path(db_path).parent).free
    if free < required:
        logger.error(
            "vec partition migration: not enough free disk: free=%d required=%d",
            free, required,
        )
        raise RuntimeError("Not enough free disk to partition the vector tables")

    logger.info(
        "vec partition migration: start tables=%s estimated_bytes=%d",
        ",".join(t for t, _ in pending), estimated,
    )
    started = time.monotonic()
    copied: dict[str, int] = {}
    conn.execute("BEGIN IMMEDIATE")
    try:
        for table, dim in pending:
            copied[table] = _rebuild(conn, table, dim)
        if any(table == "vec_text" for table, _ in pending):
            _write_split_marker(conn)
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        _checkpoint(conn)
        raise
    _checkpoint(conn)

    logger.info(
        "vec partition migration: done %s elapsed=%.1fs",
        " ".join(
            f"{t} copied={copied[t]} orphans_dropped={rows[t] - copied[t]}"
            for t, _ in pending
        ),
        time.monotonic() - started,
    )


def _rebuild(conn: sqlite3.Connection, table: str, dim: int) -> int:
    # ALTER TABLE RENAME on a vec0 table leaves its shadow tables under the old
    # name, so the new table cannot be created beside it: copy through a plain
    # table instead.
    staging = f"{table}_migrate"
    if table == "vec_clip":
        conn.execute(
            f"CREATE TABLE {staging} (embedding_id TEXT PRIMARY KEY, "
            f"embedding_type TEXT NOT NULL, drive TEXT, vector BLOB NOT NULL)"
        )
        conn.execute(
            f"INSERT INTO {staging} "
            f"SELECT v.embedding_id, e.embedding_type, f.drive, v.vector "
            f"FROM {table} v JOIN embeddings e ON e.id = v.embedding_id "
            f"LEFT JOIN indexed_files f ON f.file_id = e.file_id"
        )
        count = conn.execute(f"SELECT COUNT(*) FROM {staging}").fetchone()[0]
        conn.execute(f"DROP TABLE {table}")
        conn.execute(vec_table_ddl(table, dim, drive_key=True))
        conn.execute(
            f"INSERT INTO {table}(embedding_id, embedding_type, drive, vector) "
            f"SELECT embedding_id, embedding_type, drive, vector FROM {staging}"
        )
        conn.execute(f"DROP TABLE {staging}")
        return count

    conn.execute(
        f"CREATE TABLE {staging} (embedding_id TEXT PRIMARY KEY, "
        f"embedding_type TEXT NOT NULL, vector BLOB NOT NULL)"
    )
    if table == "vec_text":
        partition = derived_partition_sql("e.embedding_type", "f.file_type")
        files_join = " LEFT JOIN indexed_files f ON f.file_id = e.file_id"
    else:
        partition = "e.embedding_type"
        files_join = ""
    conn.execute(
        f"INSERT INTO {staging} SELECT v.embedding_id, {partition}, v.vector "
        f"FROM {table} v JOIN embeddings e ON e.id = v.embedding_id{files_join}"
    )
    count = conn.execute(f"SELECT COUNT(*) FROM {staging}").fetchone()[0]
    conn.execute(f"DROP TABLE {table}")
    conn.execute(vec_table_ddl(table, dim))
    conn.execute(
        f"INSERT INTO {table}(embedding_id, embedding_type, vector) "
        f"SELECT embedding_id, embedding_type, vector FROM {staging}"
    )
    conn.execute(f"DROP TABLE {staging}")
    return count


def _write_split_marker(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS index_meta (key TEXT PRIMARY KEY, value TEXT)"
    )
    conn.execute(
        "INSERT INTO index_meta(key, value) VALUES(?, '1') "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (FRAME_TEXT_SPLIT_KEY,),
    )


def _checkpoint(conn: sqlite3.Connection) -> None:
    result = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if result is not None and result[0]:
        logger.warning(
            "vec partition migration: WAL checkpoint was busy (result=%s); "
            "a later checkpoint truncates it",
            tuple(result),
        )


# ---------------------------------------------------------------------------
# One-time split of a video's frame text out of the text partitions
# ---------------------------------------------------------------------------


def rebuild_frame_text_split(engine: Engine, db_path: str) -> None:
    """Move every frame-text row of ``vec_text`` to ``frame_text``, once.

    Runs on a raw connection in autocommit mode with an explicit BEGIN for the
    same reason the partition migration does: DDL must roll back with the copy.
    A refusal or a failure is logged and returns, leaving the next start to
    retry.
    """
    if os.environ.get("INTELLIGENCE_SEARCH_DB_PATH", "").strip():
        return
    raw = engine.raw_connection()
    try:
        dbapi: sqlite3.Connection = raw.driver_connection
        previous = dbapi.isolation_level
        dbapi.isolation_level = None
        try:
            _split_frame_text(dbapi, db_path)
        except Exception:
            logger.exception("frame text split: rebuild failed; retrying at next start")
        finally:
            dbapi.isolation_level = previous
    finally:
        raw.close()


def _split_frame_text(conn: sqlite3.Connection, db_path: str) -> None:
    row = conn.execute(
        "SELECT value FROM index_meta WHERE key = ?", (FRAME_TEXT_SPLIT_KEY,),
    ).fetchone()
    if row is not None and row[0] == "1":
        return

    total = conn.execute("SELECT COUNT(*) FROM vec_text").fetchone()[0]
    dim = _vec_dim(conn, "vec_text")
    estimated = total * dim * 4
    required = _FREE_SPACE_FACTOR * estimated
    free = shutil.disk_usage(Path(db_path).parent).free
    if free < required:
        logger.error(
            "frame text split: not enough free disk: free=%d required=%d",
            free, required,
        )
        return

    logger.info(
        "frame text split: start rows=%d estimated_bytes=%d", total, estimated,
    )
    started = time.monotonic()
    previous_cache = conn.execute("PRAGMA cache_size").fetchone()[0]
    # Reading vec0 rows while writing the staging table in one transaction
    # thrashes the default page cache: 3.86 M 256-dim rows took 1,151 s with
    # it and 186 s with this one.
    conn.execute(f"PRAGMA cache_size = {_SPLIT_CACHE_KIB}")
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            copied = _rebuild(conn, "vec_text", dim)
            _write_split_marker(conn)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            _checkpoint(conn)
            raise
        _checkpoint(conn)
    finally:
        conn.execute(f"PRAGMA cache_size = {int(previous_cache)}")

    logger.info(
        "frame text split: done rows_copied=%d orphans_dropped=%d elapsed=%.1fs",
        copied, total - copied, time.monotonic() - started,
    )


def _vec_dim(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,),
    ).fetchone()
    match = _DIM_RE.search((row[0] if row else "") or "")
    if match is None:
        raise RuntimeError(f"vec partition: no float[N] column in {table}")
    return int(match.group(1))


# ---------------------------------------------------------------------------
# One-time split of vec_clip by the file's drive
# ---------------------------------------------------------------------------


def rebuild_clip_drive_partition(engine: Engine, db_path: str) -> None:
    """Give ``vec_clip`` the ``drive`` partition key, once.

    Runs on a raw connection in autocommit mode with an explicit BEGIN for the
    same reason the other rebuilds do: DDL must roll back with the copy. A
    refusal or a failure is logged and returns, leaving the next start to retry.
    """
    if os.environ.get("INTELLIGENCE_SEARCH_DB_PATH", "").strip():
        return
    raw = engine.raw_connection()
    try:
        dbapi: sqlite3.Connection = raw.driver_connection
        previous = dbapi.isolation_level
        dbapi.isolation_level = None
        try:
            _key_clip_drive(dbapi, db_path)
        except Exception:
            logger.exception("clip drive rebuild failed; retrying at next start")
        finally:
            dbapi.isolation_level = previous
    finally:
        raw.close()


def _key_clip_drive(conn: sqlite3.Connection, db_path: str) -> None:
    if _clip_drive_keyed_raw(conn):
        return
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_clip'",
    ).fetchone()
    if row is None:
        return

    total = conn.execute("SELECT COUNT(*) FROM vec_clip").fetchone()[0]
    dim = _vec_dim(conn, "vec_clip")
    estimated = total * dim * 4
    required = _FREE_SPACE_FACTOR * estimated
    free = shutil.disk_usage(Path(db_path).parent).free
    if free < required:
        logger.error(
            "clip drive rebuild: not enough free disk: free=%d required=%d",
            free, required,
        )
        return

    logger.info(
        "clip drive rebuild: start rows=%d estimated_bytes=%d", total, estimated,
    )
    started = time.monotonic()
    previous_cache = conn.execute("PRAGMA cache_size").fetchone()[0]
    conn.execute(f"PRAGMA cache_size = {_SPLIT_CACHE_KIB}")
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            copied = _rebuild(conn, "vec_clip", dim)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            _checkpoint(conn)
            raise
        _checkpoint(conn)
    finally:
        conn.execute(f"PRAGMA cache_size = {int(previous_cache)}")

    logger.info(
        "clip drive rebuild: done rows_copied=%d orphans_dropped=%d elapsed=%.1fs",
        copied, total - copied, time.monotonic() - started,
    )


# ---------------------------------------------------------------------------
# Repair of rows stored without a partition value
# ---------------------------------------------------------------------------


def repair_unkeyed_rows(engine: Engine) -> dict[str, int]:
    """Give every NULL-partition vec row its embedding's type, or drop it.

    Addon code older than the partitioned schema inserts without the partition
    column, and sqlite-vec stores NULL there, which no type-constrained KNN
    returns. On a keyed ``vec_clip`` the same happens to the ``drive`` column;
    rows whose file drive exists are re-inserted in it, and rows without a file
    are left alone. Each row's delete and re-insert commit together.
    """
    rekeyed = dropped = 0
    for table in VEC_TABLES:
        with engine.connect() as conn:
            if not is_partitioned(conn, table):
                continue
            missing = "embedding_type IS NULL"
            if table == "vec_clip" and is_clip_drive_keyed(conn):
                missing = (
                    "embedding_type IS NULL OR (drive IS NULL AND EXISTS ("
                    "SELECT 1 FROM embeddings e JOIN indexed_files f "
                    "ON f.file_id = e.file_id WHERE e.id = vec_clip.embedding_id))"
                )
            ids = [
                r[0] for r in conn.execute(
                    text(f"SELECT embedding_id FROM {table} WHERE {missing}")
                )
            ]
        for start in range(0, len(ids), _REPAIR_BATCH):
            batch = ids[start:start + _REPAIR_BATCH]
            with engine.begin() as conn:
                types = {
                    row[0]: (row[1], row[2])
                    for row in conn.execute(
                        text(
                            "SELECT e.id, e.embedding_type, f.file_type "
                            "FROM embeddings e "
                            "LEFT JOIN indexed_files f ON f.file_id = e.file_id "
                            "WHERE e.id IN :ids"
                        ).bindparams(bindparam("ids", expanding=True)),
                        {"ids": batch},
                    ).fetchall()
                }
                for embedding_id in batch:
                    found = types.get(embedding_id)
                    if found is None:
                        conn.execute(
                            text(f"DELETE FROM {table} WHERE embedding_id = :id"),
                            {"id": embedding_id},
                        )
                        dropped += 1
                    elif rekey_vector(
                        conn, table, embedding_id, derived_partition(*found),
                    ):
                        rekeyed += 1

    if rekeyed or dropped:
        logger.info(
            "vec partition repair: rekeyed=%d dropped=%d", rekeyed, dropped,
        )
    return {"rekeyed": rekeyed, "dropped": dropped}
