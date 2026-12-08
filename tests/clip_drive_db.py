"""Seeding for the SPEC-ADDON-204 tests: frame rows with an explicit row drive, and
``vec_clip`` put into the keyed or the unkeyed state by hand.

``hand_key`` and ``unkey`` recreate ``vec_clip`` with the same rows, so a test can
compare one set of contents in both states. The keyed schema is the one the spec
names: ``embedding_id``, ``embedding_type``, ``drive``, ``vector``.
"""

from __future__ import annotations

import re

import numpy as np
from sqlalchemy import text

import app.database as database
from app.models import Embedding, IndexedFile
from tests.vec_partition_db import at_distance

HOME = "family"
OTHER = "elsewhere"
THIRD = "attic"

#: A ``row_drive`` argument meaning "the file's drive".
FILE_DRIVE = object()
#: A ``row_drive`` argument that stores the row without a drive value.
NULL = object()
#: A ``partition`` argument that leaves the type column out, as pre-partition code did.
NO_TYPE = object()

_KEY = re.compile(r"\bdrive\s+text\s+partition\s+key", re.IGNORECASE)
_ORDER = re.compile(
    r"embedding_id\b.*\bembedding_type\b.*\bdrive\b.*\bvector\b", re.IGNORECASE | re.DOTALL,
)


def distance(score: float) -> float:
    return float(np.sqrt(2.0 * (1.0 - score)))


def is_keyed(index) -> bool:
    return _KEY.search(index.create_sql("vec_clip") or "") is not None


def has_spec_column_order(index) -> bool:
    return _ORDER.search(index.create_sql("vec_clip") or "") is not None


def _columns(index) -> list[str]:
    with index.engine.connect() as conn:
        return [r[1] for r in conn.execute(text("PRAGMA table_info(vec_clip)"))]


def rows(index) -> dict[str, tuple[str | None, str | None, bytes]]:
    """embedding_id -> (type, row drive, vector bytes). The table must be keyed."""
    assert is_keyed(index), f"vec_clip is not keyed: {index.create_sql('vec_clip')}"
    with index.engine.connect() as conn:
        got = conn.execute(
            text("SELECT embedding_id, embedding_type, drive, vector FROM vec_clip")
        ).fetchall()
    assert len(got) == len({r[0] for r in got}), "vec_clip holds a duplicate id"
    return {r[0]: (r[1], r[2], bytes(r[3])) for r in got}


def file_drives(index) -> dict[str, str]:
    """embedding_id -> file drive, for every ``embeddings`` row that has a file."""
    with index.engine.connect() as conn:
        return {
            r[0]: r[1] for r in conn.execute(text(
                "SELECT e.id, f.drive FROM embeddings e "
                "JOIN indexed_files f ON f.file_id = e.file_id"
            ))
        }


def _recreate(index, *, keyed: bool, drives: dict[str, str | None] | None = None) -> None:
    dim = index.dim("vec_clip")
    cols = _columns(index)
    with index.engine.connect() as conn:
        if "drive" in cols:
            old = conn.execute(
                text("SELECT embedding_id, embedding_type, drive, vector FROM vec_clip")
            ).fetchall()
        else:
            old = [
                (r[0], r[1], None, r[2]) for r in conn.execute(
                    text("SELECT embedding_id, embedding_type, vector FROM vec_clip")
                )
            ]
    lookup = file_drives(index)
    with index.engine.begin() as conn:
        conn.execute(text("DROP TABLE vec_clip"))
        if keyed:
            conn.execute(text(
                "CREATE VIRTUAL TABLE vec_clip USING vec0(embedding_id TEXT PRIMARY KEY, "
                "embedding_type TEXT PARTITION KEY, drive TEXT PARTITION KEY, "
                f"vector float[{dim}])"
            ))
            for emb_id, etype, drive, vec in old:
                if drives is not None and emb_id in drives:
                    drive = drives[emb_id]
                elif drive is None:
                    drive = lookup.get(emb_id)
                conn.execute(
                    text(
                        "INSERT INTO vec_clip(embedding_id, embedding_type, drive, vector) "
                        "VALUES (:i, :t, :d, :v)"
                    ),
                    {"i": emb_id, "t": etype, "d": drive, "v": bytes(vec)},
                )
        else:
            conn.execute(text(
                "CREATE VIRTUAL TABLE vec_clip USING vec0(embedding_id TEXT PRIMARY KEY, "
                f"embedding_type TEXT PARTITION KEY, vector float[{dim}])"
            ))
            for emb_id, etype, _drive, vec in old:
                conn.execute(
                    text(
                        "INSERT INTO vec_clip(embedding_id, embedding_type, vector) "
                        "VALUES (:i, :t, :v)"
                    ),
                    {"i": emb_id, "t": etype, "v": bytes(vec)},
                )


def hand_key(index, drives: dict[str, str | None] | None = None) -> None:
    """Recreate ``vec_clip`` keyed, each row in its file drive unless ``drives``
    names another value for it."""
    _recreate(index, keyed=True, drives=drives)


def unkey(index) -> None:
    """Recreate ``vec_clip`` as the type-partitioned table without a drive key."""
    _recreate(index, keyed=False)


class Frames:
    """Files, ``embeddings`` rows and ``vec_clip`` rows, written together.

    The vec row is written with a ``drive`` value only when the table has the
    column, so the same seeding runs against either state.
    """

    def __init__(self, index):
        self.index = index
        self.dim = index.dim("vec_clip")
        self._files: dict[str, dict] = {}
        self._rows: list[dict] = []
        self._n = 0

    def file(self, file_id, *, drive=HOME, active=True, duration=None,
             mime="video/mp4") -> "Frames":
        file_type = mime.split("/")[0]
        if file_type not in ("video", "image", "audio"):
            file_type = "document"
        self._files.setdefault(file_id, dict(
            drive=drive, active=active, duration=duration, mime=mime, file_type=file_type,
        ))
        return self

    def frame(self, file_id, t, score, *, etype="clip", row_drive=FILE_DRIVE,
              partition=None, drive=HOME, active=True, emb_id=None,
              embedding=True, vector=None) -> str:
        """One frame row. ``file_id=None`` writes no ``indexed_files`` row; with
        ``embedding=False`` no ``embeddings`` row either (an orphan)."""
        if file_id is not None:
            self.file(file_id, drive=drive, active=active)
        self._n += 1
        emb_id = emb_id or f"e{self._n:05d}"
        if vector is None:
            vector = at_distance(self.dim, distance(score), self._n)
        self._rows.append(dict(
            id=emb_id, file_id=file_id, t=t, etype=etype, row_drive=row_drive,
            partition=etype if partition is None else partition, embedding=embedding,
            vector=np.asarray(vector, dtype=np.float32),
        ))
        return emb_id

    def expected(self) -> dict[str, tuple]:
        """What a keyed ``vec_clip`` holds for the buffered rows once every row
        carries its ``embeddings`` type and its file drive; orphans are absent."""
        out = {}
        for r in self._rows:
            if not r["embedding"]:
                continue
            drive = None
            if r["file_id"] is not None:
                drive = self._files[r["file_id"]]["drive"]
            out[r["id"]] = (r["etype"], drive, r["vector"].tobytes())
        return out

    def commit(self) -> None:
        with database.get_search_db() as s:
            existing = {
                r[0] for r in s.execute(text("SELECT file_id FROM indexed_files")).fetchall()
            }
            s.add_all([
                IndexedFile(
                    file_id=f, drive=v["drive"], filename=f"{f}.bin",
                    file_path=f"/drives/{v['drive']}/{f}.bin", file_type=v["file_type"],
                    mime_type=v["mime"], file_size=1, duration=v["duration"],
                    active=v["active"],
                )
                for f, v in self._files.items() if f not in existing
            ])
            s.add_all([
                Embedding(
                    id=r["id"], file_id=r["file_id"] or f"nofile_{r['id']}",
                    embedding_type=r["etype"], vector_table="vec_clip",
                    timestamp_start=r["t"], content_preview="x",
                )
                for r in self._rows if r["embedding"]
            ])
        columns = _columns(self.index)
        keyed = "drive" in columns
        typed = "embedding_type" in columns
        names = {"embedding_id": ":i", "embedding_type": ":t", "drive": ":d", "vector": ":v"}
        batches: dict[tuple[str, ...], list[dict]] = {}
        for r in self._rows:
            params = {"i": r["id"], "v": r["vector"].tobytes()}
            cols = ["embedding_id"]
            if typed and r["partition"] is not NO_TYPE:
                cols.append("embedding_type")
                params["t"] = r["partition"]
            if keyed and r["row_drive"] is not NULL:
                drive = r["row_drive"]
                if drive is FILE_DRIVE:
                    drive = (
                        None if r["file_id"] is None
                        else self._files[r["file_id"]]["drive"]
                    )
                cols.append("drive")
                params["d"] = drive
            cols.append("vector")
            batches.setdefault(tuple(cols), []).append(params)
        with self.index.engine.begin() as conn:
            for cols, params in batches.items():
                conn.execute(
                    text(
                        f"INSERT INTO vec_clip({', '.join(cols)}) "
                        f"VALUES ({', '.join(names[c] for c in cols)})"
                    ),
                    params,
                )
        self._rows.clear()
        self._files.clear()
