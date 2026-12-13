"""The chunked / unchunked frame table of SPEC-ADDON-209, written independently of
the addon: the unchunked DDL is the one SPEC-ADDON-207 defines, as an older build
creates it.
"""

from __future__ import annotations

import re
import sqlite3

import numpy as np
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from tests.clip_drive_db import HOME, NULL, OTHER, THIRD
from tests.clip_frame_db import FRAME_TABLE, Library, expected_frame_row, frame_dim, q8
from tests.vec_partition_db import random_vector

STAGING = "vec_clip_frame_rechunk"
REBUILD_LOG = "clip frame chunk rebuild"
FAILED_LOG = "clip frame chunk rebuild failed; retrying at next start"

_CHUNK = re.compile(r"\bchunk_size\s*=\s*(\d+)", re.IGNORECASE)


def chunk_sizes(index) -> list[int]:
    sql = index.create_sql(FRAME_TABLE)
    assert sql is not None, f"{FRAME_TABLE} does not exist"
    return [int(m) for m in _CHUNK.findall(sql)]


def is_chunked(index) -> bool:
    return chunk_sizes(index) == [128]


def unchunk(index, *, dim: int | None = None, chunk_size: int | None = None) -> None:
    """Replace the frame table with an empty one as an older build creates it."""
    dim = dim or frame_dim(index)
    option = "" if chunk_size is None else f", chunk_size={chunk_size}"
    with index.engine.begin() as conn:
        conn.execute(text(f"DROP TABLE IF EXISTS {FRAME_TABLE}"))
        conn.execute(text(
            f"CREATE VIRTUAL TABLE {FRAME_TABLE} USING vec0(embedding_id TEXT PRIMARY KEY, "
            f"drive TEXT PARTITION KEY, vector int8[{dim}] distance_metric=l2, "
            f"+vector16 BLOB{option})"
        ))


DRIVES = (HOME, OTHER, THIRD, NULL)


def seed_frames(index, n: int, *, drives=DRIVES, seed: int = 1000) -> dict[str, tuple]:
    """``n`` frame rows in the frame table, drives taken in turn (``NULL`` is a NULL
    drive). Returns the rows ``frame_rows`` must read back."""
    lib = Library(index)
    dim = frame_dim(index)
    expected = {}
    for i in range(n):
        drive = drives[i % len(drives)]
        v = random_vector(dim, seed + i)
        if drive is NULL:
            emb = lib.frame(f"v{i // 10}", float(i), v, drive=HOME, row_drive=NULL)
            expected[emb] = expected_frame_row(None, v)
        else:
            emb = lib.frame(f"v{i // 10}_{drive}", float(i), v, drive=drive)
            expected[emb] = expected_frame_row(drive, v)
    lib.commit()
    return expected


def knn(index, query, k: int, drive: str) -> list[tuple[str, float]]:
    with index.engine.connect() as conn:
        return [
            (r[0], float(r[1])) for r in conn.execute(
                text(
                    f"SELECT embedding_id, distance FROM {FRAME_TABLE} WHERE vector MATCH "
                    "vec_int8(:v) AND k = :k AND drive = :d ORDER BY distance"
                ),
                {"v": q8(query).tobytes(), "k": k, "d": drive},
            )
        ]


def vector_of(index, emb_id: str) -> np.ndarray:
    with index.engine.connect() as conn:
        row = conn.execute(
            text(f"SELECT vector FROM {FRAME_TABLE} WHERE embedding_id = :i"), {"i": emb_id},
        ).fetchone()
    return np.frombuffer(bytes(row[0]), dtype=np.int8)


class Hook:
    """A SQLite authorizer on every connection opened while installed, through the
    engine or through ``sqlite3.connect`` directly. ``rule(action, name, seen)``
    returns True to deny; ``seen`` holds every ``(action, name)`` authorized so far."""

    def __init__(self, rule=None):
        self.rule = rule or (lambda action, name, seen: False)
        self.seen: list[tuple[int, str]] = []
        self._real_connect = sqlite3.connect

    def _authorize(self, action, arg1, arg2, dbname, source):
        name = str(arg1 or "")
        if self.rule(action, name, self.seen):
            return sqlite3.SQLITE_DENY
        self.seen.append((action, name))
        return sqlite3.SQLITE_OK

    def _on_connect(self, dbapi_conn, _record):
        dbapi_conn.set_authorizer(self._authorize)

    def _connect(self, *args, **kwargs):
        conn = self._real_connect(*args, **kwargs)
        conn.set_authorizer(self._authorize)
        return conn

    def __enter__(self):
        event.listen(Engine, "connect", self._on_connect)
        sqlite3.connect = self._connect
        return self

    def __exit__(self, *exc):
        sqlite3.connect = self._real_connect
        event.remove(Engine, "connect", self._on_connect)

    def writes_to(self, prefix: str) -> list[tuple[int, str]]:
        kinds = {
            sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
            sqlite3.SQLITE_DROP_VTABLE, sqlite3.SQLITE_DROP_TABLE,
            sqlite3.SQLITE_CREATE_VTABLE, sqlite3.SQLITE_CREATE_TABLE,
        }
        return [(a, n) for a, n in self.seen if a in kinds and n.startswith(prefix)]


def after_frame_drop(action_to_deny: int, name: str):
    """A rule denying ``action_to_deny`` on ``name`` once the frame table was dropped."""
    def rule(action, target, seen):
        dropped = (sqlite3.SQLITE_DROP_VTABLE, FRAME_TABLE) in seen
        return dropped and action == action_to_deny and target == name
    return rule


def always(action_to_deny: int, name: str):
    def rule(action, target, seen):
        return action == action_to_deny and target == name
    return rule
