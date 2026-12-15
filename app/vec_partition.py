"""Vector tables partitioned by ``embedding_type``.

``vec_text``, ``vec_clip`` and ``vec_clip_change`` carry the embedding type as a
sqlite-vec partition key, so a ``MATCH`` constrained to one type scans only that
type's rows. These helpers are the one place that knows the schema: the DDL, how
a row is written with its partition value, the one-time migration of an
unpartitioned table, the one-time split of a video's frame text into its own
partition, the startup compaction of the table's dead slots, and the repair of
rows stored without a partition value.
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

import numpy as np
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

#: The vec0 table holding scene frames, apart from ``vec_clip``.
FRAME_TABLE = "vec_clip_frame"
#: The ``index_meta`` row that marks a database whose scene frames were moved.
CLIP_FRAMES_MOVED_KEY = "clip_frames_moved"
_INT8_DIM_RE = re.compile(r"int8\[(\d+)\]", re.IGNORECASE)
#: Frame rows the startup move holds in Python at once.
_MOVE_BATCH = 10_000

#: Rows per chunk of the frame table's vec0 index. sqlite-vec's top-k work per
#: chunk grows with ``min(k, chunk_size)``, and the scene KNN asks for
#: ``k = 4096``: the default 1,024 makes each query sort far more per chunk.
_FRAME_CHUNK = 128
_FRAME_CHUNK_RE = re.compile(r"\bchunk_size\s*=\s*128\b", re.IGNORECASE)
_FRAME_CHUNK_STAGING = "vec_clip_frame_rechunk"

#: Free space the migration needs, as a multiple of the vector bytes it copies.
#: Measured on 200,000 768-dim rows: the WAL peaked at 2.3x the vectors before
#: commit, and the checkpoint then grew the file by 1.3x while the WAL still held
#: its pages.
_FREE_SPACE_FACTOR = 4

_REPAIR_BATCH = 500

#: Page cache for the frame-text split, in KiB as ``PRAGMA cache_size`` takes it.
_SPLIT_CACHE_KIB = -524288

#: Dead slots ``vec_text`` needs before a rewrite pays for its copy: sqlite-vec
#: never frees a deleted row's slot and never reuses one.
_COMPACT_MIN_DEAD_SLOTS = 100_000
_COMPACT_DEAD_SLOT_SHARE = 0.10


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


def frame_table_ddl(dim: int, *, if_not_exists: bool = False) -> str:
    guard = "IF NOT EXISTS " if if_not_exists else ""
    return (
        f"CREATE VIRTUAL TABLE {guard}{FRAME_TABLE} USING vec0("
        "embedding_id TEXT PRIMARY KEY, drive TEXT PARTITION KEY, "
        f"vector int8[{dim}] distance_metric=l2, +vector16 BLOB, "
        f"chunk_size={_FRAME_CHUNK})"
    )


def insert_frame_sql(*, drive_from_file: bool = True) -> str:
    """The INSERT every frame-table writer uses, binding ``:id``, ``:q`` and ``:h``.

    With ``drive_from_file`` the row drive comes from the embedding's file,
    through a scalar subquery, as the keyed ``vec_clip`` INSERT does; else the
    caller binds ``:d``.
    """
    if drive_from_file:
        drive = (
            "(SELECT f.drive FROM embeddings e JOIN indexed_files f "
            "ON f.file_id = e.file_id WHERE e.id = :id)"
        )
    else:
        drive = ":d"
    return (
        f"INSERT INTO {FRAME_TABLE}(embedding_id, drive, vector, vector16) "
        f"VALUES(:id, {drive}, vec_int8(:q), :h)"
    )


def quantize_int8(vector) -> bytes:
    """``clip(round(127 * v), -127, 127)`` as the frame table stores it."""
    v = np.asarray(vector, dtype=np.float32)
    return np.clip(np.round(127.0 * v), -127, 127).astype(np.int8).tobytes()


def float16_bytes(vector) -> bytes:
    """The little-endian float16 copy the frame table keeps beside the int8 vector."""
    return np.asarray(vector, dtype=np.float32).astype("<f2").tobytes()


def widen_float16(blob: bytes) -> bytes:
    """A frame row's ``vector16`` widened to the float32 bytes readers expect."""
    return np.frombuffer(bytes(blob), dtype="<f2").astype(np.float32).tobytes()


def is_frame_table(conn: Connection) -> bool:
    row = conn.execute(
        text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = :n"),
        {"n": FRAME_TABLE},
    ).fetchone()
    return row is not None and _INT8_DIM_RE.search(row[0] or "") is not None


def frames_moved(conn) -> bool:
    """Whether the scene frames live in the frame table, read now.

    Missing ``index_meta`` means a database the move has not reached.
    """
    try:
        row = conn.execute(
            text("SELECT value FROM index_meta WHERE key = :k"),
            {"k": CLIP_FRAMES_MOVED_KEY},
        ).fetchone()
    except (OperationalError, sqlite3.OperationalError):
        return False
    return row is not None and row[0] == "1"


def read_frame_vectors(conn, embedding_ids: Iterable[str]) -> dict[str, bytes]:
    """The float32 form of each frame-table row's ``vector16``, read one id at a time.

    Kept apart from :func:`read_vectors`: the frame table has no float vector
    column and no type partition, so the partition migration and
    :func:`read_vectors` must never see it.
    """
    vectors: dict[str, bytes] = {}
    for embedding_id in dict.fromkeys(embedding_ids):
        rows = conn.execute(
            text(
                f"SELECT embedding_id, vector16 FROM {FRAME_TABLE} "
                "WHERE embedding_id = :id"
            ),
            {"id": embedding_id},
        ).fetchall()
        for stored_id, blob in rows:
            if blob:
                vectors[stored_id] = widen_float16(blob)
    return vectors


def frame_score(query_vector, vector16: bytes) -> float:
    """``1 - |q - w|^2 / 2`` with ``w`` the stored ``vector16`` widened to float32."""
    q = np.asarray(query_vector, dtype=np.float32)
    w = np.frombuffer(bytes(vector16), dtype="<f2").astype(np.float32)
    return float(1.0 - float(np.sum((q - w) ** 2)) / 2.0)


def frame_knn(
    conn, query_vector, k: int, drive: str | None = None,
) -> list[tuple[str, float]]:
    """The nearest frame-table rows with their frame scores, best first.

    Ties are ordered by embedding id. Without ``drive`` the rows may come from
    every drive, NULL-drive rows included.
    """
    sql = (
        f"SELECT embedding_id, vector16 FROM {FRAME_TABLE} "
        "WHERE vector MATCH vec_int8(:vec) AND k = :k"
    )
    params: dict = {"vec": quantize_int8(query_vector), "k": k}
    if drive is not None:
        sql += " AND drive = :drive"
        params["drive"] = drive
    rows = conn.execute(text(sql), params).fetchall()
    scored = [
        (embedding_id, frame_score(query_vector, blob))
        for embedding_id, blob in rows
        if blob
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored


def rekey_frame(conn: Connection, embedding_id: str, drive: str | None) -> bool:
    """Move one frame-table row to ``drive``, keeping both vectors byte for byte.

    sqlite-vec refuses an UPDATE of a partition key column, so the row is
    deleted and inserted again. Returns False when the row does not exist.
    """
    row = conn.execute(
        text(f"SELECT vector, vector16 FROM {FRAME_TABLE} WHERE embedding_id = :id"),
        {"id": embedding_id},
    ).fetchone()
    if row is None:
        return False
    conn.execute(
        text(f"DELETE FROM {FRAME_TABLE} WHERE embedding_id = :id"),
        {"id": embedding_id},
    )
    conn.execute(
        text(insert_frame_sql(drive_from_file=False)),
        {"id": embedding_id, "d": drive, "q": row[0], "h": row[1]},
    )
    return True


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


def _drive_keyed(conn, table: str) -> bool:
    row = conn.execute(
        text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = :n"),
        {"n": table},
    ).fetchone()
    return row is not None and _DRIVE_RE.search(row[0] or "") is not None


def is_clip_drive_keyed(conn) -> bool:
    """Whether ``vec_clip`` carries the ``drive`` partition key, read now."""
    return _drive_keyed(conn, "vec_clip")


def is_text_drive_keyed(conn) -> bool:
    """Whether ``vec_text`` carries the ``drive`` partition key, read now."""
    return _drive_keyed(conn, "vec_text")


def _drive_keyed_raw(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None and _DRIVE_RE.search(row[0] or "") is not None


def _clip_drive_keyed_raw(conn: sqlite3.Connection) -> bool:
    return _drive_keyed_raw(conn, "vec_clip")


def _text_drive_keyed_raw(conn: sqlite3.Connection) -> bool:
    return _drive_keyed_raw(conn, "vec_text")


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
    drive_key = (
        (table == "vec_clip" and is_clip_drive_keyed(conn))
        or (table == "vec_text" and is_text_drive_keyed(conn))
    )
    conn.execute(
        text(insert_vector_sql(table, drive_key=drive_key)),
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
    if table in ("vec_clip", "vec_text"):
        conn.execute(
            f"CREATE TABLE {staging} (embedding_id TEXT PRIMARY KEY, "
            f"embedding_type TEXT NOT NULL, drive TEXT, vector BLOB NOT NULL)"
        )
        partition = (
            derived_partition_sql("e.embedding_type", "f.file_type")
            if table == "vec_text"
            else "e.embedding_type"
        )
        conn.execute(
            f"INSERT INTO {staging} "
            f"SELECT v.embedding_id, {partition}, f.drive, v.vector "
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
    conn.execute(
        f"INSERT INTO {staging} SELECT v.embedding_id, e.embedding_type, v.vector "
        f"FROM {table} v JOIN embeddings e ON e.id = v.embedding_id"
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
# Startup compaction of vec_text
# ---------------------------------------------------------------------------


def compact_vec_text(engine: Engine, db_path: str) -> None:
    """Rewrite ``vec_text`` without its dead slots when they dominate the table.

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
            _compact_text(dbapi, db_path)
        except Exception:
            logger.exception("vec text compact: failed")
        finally:
            dbapi.isolation_level = previous
    finally:
        raw.close()


def _compact_text(conn: sqlite3.Connection, db_path: str) -> None:
    try:
        row = conn.execute(
            "SELECT value FROM index_meta WHERE key = ?", (FRAME_TEXT_SPLIT_KEY,),
        ).fetchone()
    except sqlite3.OperationalError:
        return
    if row is None or row[0] != "1":
        return

    allocated = int(conn.execute(
        "SELECT COALESCE(SUM(size), 0) FROM vec_text_chunks"
    ).fetchone()[0])
    live = int(conn.execute("SELECT COUNT(*) FROM vec_text_rowids").fetchone()[0])
    dead = allocated - live
    if dead < _COMPACT_MIN_DEAD_SLOTS or dead < _COMPACT_DEAD_SLOT_SHARE * allocated:
        return

    dim = _vec_dim(conn, "vec_text")
    estimated = live * dim * 4
    required = _FREE_SPACE_FACTOR * estimated
    free = shutil.disk_usage(Path(db_path).parent).free
    if free < required:
        logger.error(
            "vec text compact: not enough free disk: free=%d required=%d",
            free, required,
        )
        return

    logger.info("vec text compact: start rows=%d dead=%d", live, dead)
    started = time.monotonic()
    previous_cache = conn.execute("PRAGMA cache_size").fetchone()[0]
    conn.execute(f"PRAGMA cache_size = {_SPLIT_CACHE_KIB}")
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            copied = _rebuild(conn, "vec_text", dim)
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
        "vec text compact: done rows_copied=%d elapsed=%.1fs",
        copied, time.monotonic() - started,
    )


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
# One-time split of vec_text by the file's drive
# ---------------------------------------------------------------------------


def rebuild_text_drive_partition(engine: Engine, db_path: str) -> None:
    """Give ``vec_text`` the ``drive`` partition key, once.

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
        previous_cache = dbapi.execute("PRAGMA cache_size").fetchone()[0]
        try:
            dbapi.execute(f"PRAGMA cache_size = {_SPLIT_CACHE_KIB}")
            _key_text_drive(dbapi, db_path)
        except Exception:
            logger.exception("text drive rebuild failed; retrying at next start")
        finally:
            dbapi.execute(f"PRAGMA cache_size = {int(previous_cache)}")
            _checkpoint(dbapi)
            dbapi.isolation_level = previous
    finally:
        raw.close()


def _key_text_drive(conn: sqlite3.Connection, db_path: str) -> None:
    if _text_drive_keyed_raw(conn):
        return
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_text'",
    ).fetchone()
    if row is None:
        return
    try:
        marker = conn.execute(
            "SELECT value FROM index_meta WHERE key = ?", (FRAME_TEXT_SPLIT_KEY,),
        ).fetchone()
    except sqlite3.OperationalError:
        return
    if marker is None or marker[0] != "1":
        return

    total = conn.execute("SELECT COUNT(*) FROM vec_text").fetchone()[0]
    dim = _vec_dim(conn, "vec_text")
    estimated = total * dim * 4
    required = _FREE_SPACE_FACTOR * estimated
    free = shutil.disk_usage(Path(db_path).parent).free
    if free < required:
        logger.error(
            "text drive rebuild: not enough free disk: free=%d required=%d",
            free, required,
        )
        return

    logger.info(
        "text drive rebuild: start rows=%d estimated_bytes=%d", total, estimated,
    )
    started = time.monotonic()
    conn.execute("BEGIN IMMEDIATE")
    try:
        copied = _rebuild(conn, "vec_text", dim)
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise

    logger.info(
        "text drive rebuild: done rows_copied=%d orphans_dropped=%d elapsed=%.1fs",
        copied, total - copied, time.monotonic() - started,
    )


# ---------------------------------------------------------------------------
# One-time move of the scene frames into their own int8 table
# ---------------------------------------------------------------------------


def move_clip_frames(engine: Engine, db_path: str) -> None:
    """Move every scene frame out of ``vec_clip`` into the frame table, once.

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
            _move_clip_frames(dbapi, db_path)
        except Exception:
            logger.exception("clip frame move failed; retrying at next start")
        finally:
            _checkpoint(dbapi)
            dbapi.isolation_level = previous
    finally:
        raw.close()


def _move_clip_frames(conn: sqlite3.Connection, db_path: str) -> None:
    if not _clip_drive_keyed_raw(conn):
        logger.warning(
            "clip frame move skipped: vec_clip is not drive-keyed; it retries "
            "at the next start",
        )
        return

    total = conn.execute(
        "SELECT COUNT(*) FROM embeddings "
        "WHERE vector_table = 'vec_clip' AND embedding_type = 'clip'",
    ).fetchone()[0]
    if not total or conn.execute(
        "SELECT embedding_id FROM vec_clip WHERE embedding_type = 'clip' LIMIT 1",
    ).fetchone() is None:
        if not _frame_move_done(conn):
            _write_frames_moved(conn)
        return

    dim = _vec_dim(conn, "vec_clip")
    estimated = total * dim * 4
    required = _FREE_SPACE_FACTOR * estimated
    free = shutil.disk_usage(Path(db_path).parent).free
    if free < required:
        logger.error(
            "clip frame move: not enough free disk: free=%d required=%d",
            free, required,
        )
        return

    logger.info(
        "clip frame move: start frame_rows=%d estimated_bytes=%d", total, estimated,
    )
    started = time.monotonic()
    previous_cache = conn.execute("PRAGMA cache_size").fetchone()[0]
    conn.execute(f"PRAGMA cache_size = {_SPLIT_CACHE_KIB}")
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            moved, orphans = _copy_frame_rows(conn)
            kept = _rebuild_clip_without_frames(conn, dim)
            _write_frames_moved(conn)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.execute(f"PRAGMA cache_size = {int(previous_cache)}")

    logger.info(
        "clip frame move: done frames_moved=%d orphans_dropped=%d "
        "thumbnails_kept=%d elapsed=%.1fs",
        moved, orphans, kept, time.monotonic() - started,
    )


def _frame_move_done(conn: sqlite3.Connection) -> bool:
    try:
        row = conn.execute(
            "SELECT value FROM index_meta WHERE key = ?",
            (CLIP_FRAMES_MOVED_KEY,),
        ).fetchone()
    except sqlite3.OperationalError:
        return False
    return row is not None and row[0] == "1"


def _write_frames_moved(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS index_meta (key TEXT PRIMARY KEY, value TEXT)"
    )
    conn.execute(
        "INSERT INTO index_meta(key, value) VALUES(?, '1') "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (CLIP_FRAMES_MOVED_KEY,),
    )


def _copy_frame_rows(conn: sqlite3.Connection) -> tuple[int, int]:
    """Copy the ``clip`` partition's frame rows into the frame table, batch by batch."""
    moved = orphans = 0
    cursor = conn.execute(
        "SELECT embedding_id, vector FROM vec_clip WHERE embedding_type = 'clip'"
    )
    try:
        while True:
            batch = cursor.fetchmany(_MOVE_BATCH)
            if not batch:
                break
            ids = [row[0] for row in batch]
            # Not a join: vec0 answers one by scanning every row, so the
            # embeddings side is read by id for the batch instead.
            placeholders = ", ".join("?" * len(ids))
            meta = {
                row[0]: (row[1], row[2], row[3])
                for row in conn.execute(
                    "SELECT e.id, e.embedding_type, e.vector_table, f.drive "
                    "FROM embeddings e "
                    "LEFT JOIN indexed_files f ON f.file_id = e.file_id "
                    f"WHERE e.id IN ({placeholders})",
                    ids,
                )
            }
            for embedding_id, vector in batch:
                found = meta.get(embedding_id)
                if found is None or found[0] != "clip" or found[1] != "vec_clip":
                    orphans += 1
                    continue
                v = np.frombuffer(bytes(vector), dtype=np.float32)
                conn.execute(
                    insert_frame_sql(drive_from_file=False),
                    {"id": embedding_id, "d": found[2], "q": quantize_int8(v),
                     "h": float16_bytes(v)},
                )
                moved += 1
    finally:
        cursor.close()

    conn.execute(
        "UPDATE embeddings SET vector_table = ? "
        "WHERE embedding_type = 'clip' AND vector_table = 'vec_clip' "
        f"AND id IN (SELECT embedding_id FROM {FRAME_TABLE})",
        (FRAME_TABLE,),
    )
    return moved, orphans


def _rebuild_clip_without_frames(conn: sqlite3.Connection, dim: int) -> int:
    """Rebuild ``vec_clip`` keyed, copying every row outside the ``clip`` partition."""
    # ALTER TABLE RENAME on a vec0 table leaves its shadow tables under the old
    # name, so the new table cannot be created beside it: copy through a plain
    # table instead.
    staging = "vec_clip_frames_move"
    conn.execute(
        f"CREATE TABLE {staging} (embedding_id TEXT PRIMARY KEY, "
        f"embedding_type TEXT, drive TEXT, vector BLOB NOT NULL)"
    )
    conn.execute(
        f"INSERT INTO {staging} "
        f"SELECT embedding_id, embedding_type, drive, vector FROM vec_clip "
        "WHERE embedding_type IS NOT 'clip'"
    )
    kept = conn.execute(f"SELECT COUNT(*) FROM {staging}").fetchone()[0]
    conn.execute("DROP TABLE vec_clip")
    conn.execute(vec_table_ddl("vec_clip", dim, drive_key=True))
    conn.execute(
        "INSERT INTO vec_clip(embedding_id, embedding_type, drive, vector) "
        f"SELECT embedding_id, embedding_type, drive, vector FROM {staging}"
    )
    conn.execute(f"DROP TABLE {staging}")
    return kept


# ---------------------------------------------------------------------------
# One-time rebuild of the frame table with 128-row chunks
# ---------------------------------------------------------------------------


def rebuild_clip_frame_chunks(engine: Engine, db_path: str) -> None:
    """Recreate the frame table with ``chunk_size=128``, once.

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
        previous_cache = dbapi.execute("PRAGMA cache_size").fetchone()[0]
        try:
            dbapi.execute(f"PRAGMA cache_size = {_SPLIT_CACHE_KIB}")
            _chunk_clip_frames(dbapi, db_path)
        except Exception:
            logger.exception("clip frame chunk rebuild failed; retrying at next start")
        finally:
            dbapi.execute(f"PRAGMA cache_size = {int(previous_cache)}")
            _checkpoint(dbapi)
            dbapi.isolation_level = previous
    finally:
        raw.close()


def _chunk_clip_frames(conn: sqlite3.Connection, db_path: str) -> None:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
        (FRAME_TABLE,),
    ).fetchone()
    sql = (row[0] if row else "") or ""
    if not sql or _FRAME_CHUNK_RE.search(sql):
        return
    match = _INT8_DIM_RE.search(sql)
    if match is None:
        raise RuntimeError(
            f"clip frame chunk rebuild: no int8[N] column in {FRAME_TABLE}"
        )
    dim = int(match.group(1))

    total = conn.execute(f"SELECT COUNT(*) FROM {FRAME_TABLE}").fetchone()[0]
    if total == 0:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(f"DROP TABLE {FRAME_TABLE}")
            conn.execute(frame_table_ddl(dim))
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        return

    estimated = total * 3 * dim
    required = _FREE_SPACE_FACTOR * estimated
    free = shutil.disk_usage(Path(db_path).parent).free
    if free < required:
        logger.error(
            "clip frame chunk rebuild: not enough free disk: free=%d required=%d",
            free, required,
        )
        return

    logger.info(
        "clip frame chunk rebuild: start rows=%d estimated_bytes=%d", total, estimated,
    )
    started = time.monotonic()
    conn.execute("BEGIN IMMEDIATE")
    try:
        _copy_frames_into_chunked(conn, dim)
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise

    logger.info(
        "clip frame chunk rebuild: done rows=%d elapsed=%.1fs",
        total, time.monotonic() - started,
    )


def _copy_frames_into_chunked(conn: sqlite3.Connection, dim: int) -> None:
    # ALTER TABLE RENAME on a vec0 table leaves its shadow tables under the old
    # name, so the new table cannot be created beside it: copy through a plain
    # table instead.
    conn.execute(
        f"CREATE TABLE {_FRAME_CHUNK_STAGING} (embedding_id TEXT PRIMARY KEY, "
        "drive TEXT, vector BLOB NOT NULL, vector16 BLOB)"
    )
    conn.execute(
        f"INSERT INTO {_FRAME_CHUNK_STAGING} "
        f"SELECT embedding_id, drive, vector, vector16 FROM {FRAME_TABLE}"
    )
    conn.execute(f"DROP TABLE {FRAME_TABLE}")
    conn.execute(frame_table_ddl(dim))
    conn.execute(
        f"INSERT INTO {FRAME_TABLE}(embedding_id, drive, vector, vector16) "
        f"SELECT embedding_id, drive, vec_int8(vector), vector16 "
        f"FROM {_FRAME_CHUNK_STAGING}"
    )
    conn.execute(f"DROP TABLE {_FRAME_CHUNK_STAGING}")


# ---------------------------------------------------------------------------
# Repair of rows stored without a partition value
# ---------------------------------------------------------------------------


def _stored_partition(conn: Connection, table: str, embedding_id: str) -> str | None:
    # One id per statement: an IN over two or more ids scans the whole vec0 table.
    return conn.execute(
        text(f"SELECT embedding_type FROM {table} WHERE embedding_id = :id"),
        {"id": embedding_id},
    ).scalar()


def repair_unkeyed_rows(engine: Engine) -> dict[str, int]:
    """Give every NULL-partition vec row its embedding's type, or drop it.

    Addon code older than the partitioned schema inserts without the partition
    column, and sqlite-vec stores NULL there, which no type-constrained KNN
    returns. On a keyed ``vec_clip`` or ``vec_text`` the same happens to the
    ``drive`` column; rows whose file drive exists are re-inserted in it, and
    rows without a file are left alone. Each row's delete and re-insert commit
    together.
    """
    rekeyed = dropped = 0
    for table in VEC_TABLES:
        with engine.connect() as conn:
            if not is_partitioned(conn, table):
                continue
            missing = "embedding_type IS NULL"
            keyed_drive = (
                (table == "vec_clip" and is_clip_drive_keyed(conn))
                or (table == "vec_text" and is_text_drive_keyed(conn))
            )
            if keyed_drive:
                missing = (
                    "embedding_type IS NULL OR (drive IS NULL AND EXISTS ("
                    "SELECT 1 FROM embeddings e JOIN indexed_files f "
                    f"ON f.file_id = e.file_id WHERE e.id = {table}.embedding_id))"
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
                        conn, table, embedding_id,
                        _stored_partition(conn, table, embedding_id)
                        or derived_partition(*found),
                    ):
                        rekeyed += 1

    if rekeyed or dropped:
        logger.info(
            "vec partition repair: rekeyed=%d dropped=%d", rekeyed, dropped,
        )
    return {"rekeyed": rekeyed, "dropped": dropped}


def repair_frame_drives(engine: Engine) -> int:
    """Give every frame-table row with a NULL drive its file drive, when it has one.

    A row whose file has no ``indexed_files`` row keeps NULL. Each row's delete
    and re-insert commit together, with both vectors unchanged.
    """
    try:
        with engine.connect() as conn:
            if not is_frame_table(conn):
                return 0
            ids = [
                r[0] for r in conn.execute(text(
                    f"SELECT f.embedding_id FROM {FRAME_TABLE} f "
                    "WHERE f.drive IS NULL AND EXISTS ("
                    "SELECT 1 FROM embeddings e JOIN indexed_files i "
                    "ON i.file_id = e.file_id WHERE e.id = f.embedding_id)"
                ))
            ]
    except (OperationalError, sqlite3.OperationalError):
        return 0

    rekeyed = 0
    for start in range(0, len(ids), _REPAIR_BATCH):
        batch = ids[start:start + _REPAIR_BATCH]
        with engine.begin() as conn:
            drives = {
                row[0]: row[1] for row in conn.execute(
                    text(
                        "SELECT e.id, i.drive FROM embeddings e "
                        "JOIN indexed_files i ON i.file_id = e.file_id "
                        "WHERE e.id IN :ids"
                    ).bindparams(bindparam("ids", expanding=True)),
                    {"ids": batch},
                ).fetchall()
            }
            for embedding_id in batch:
                drive = drives.get(embedding_id)
                if drive is not None and rekey_frame(conn, embedding_id, drive):
                    rekeyed += 1
    return rekeyed

