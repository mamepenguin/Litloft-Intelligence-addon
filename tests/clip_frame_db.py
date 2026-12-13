"""Seeding and reading for the SPEC-ADDON-207 tests: scene frames kept in
``vec_clip_frame`` as int8 with a float16 copy, and the moved / unmoved state.

The frame table's schema, the quantization and the frame score are the ones the
spec's Definitions give, written here independently of the addon, so a test can
place frames in the moved state without going through the move.
"""

from __future__ import annotations

import re

import numpy as np
from sqlalchemy import text

import app.database as database
from app.models import Embedding, IndexedFile
from tests.clip_drive_db import FILE_DRIVE, HOME, NO_TYPE, NULL
from tests.vec_partition_db import at_distance

FRAME_TABLE = "vec_clip_frame"
MOVED_KEY = "clip_frames_moved"

_INT8_DIM = re.compile(r"int8\[(\d+)\]", re.IGNORECASE)


# -- the Definitions ----------------------------------------------------------


def q8(vector) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float32)
    return np.clip(np.round(127.0 * v), -127, 127).astype(np.int8)


def f16(vector) -> bytes:
    return np.asarray(vector, dtype=np.float32).astype("<f2").tobytes()


def widened(vector) -> np.ndarray:
    return np.frombuffer(f16(vector), dtype="<f2").astype(np.float32)


def frame_score(query, vector) -> float:
    """``1 - |q - w|^2 / 2`` with ``w`` the frame's float16 copy widened."""
    q = np.asarray(query, dtype=np.float32)
    w = widened(vector)
    return float(1.0 - float(np.sum((q - w) ** 2)) / 2.0)


def float_score(query, vector) -> float:
    q = np.asarray(query, dtype=np.float32)
    v = np.asarray(vector, dtype=np.float32)
    return float(1.0 - float(np.sum((q - v) ** 2)) / 2.0)


def int8_distance(query, vector) -> float:
    return float(np.linalg.norm(q8(query).astype(np.float32) - q8(vector).astype(np.float32)))


def at_score(dim: int, score: float, axis: int) -> np.ndarray:
    return at_distance(dim, float(np.sqrt(2.0 * (1.0 - score))), axis)


def not_half_representable(dim: int, cos: float, axis: int) -> np.ndarray:
    """A unit vector within 0.003 of cosine ``cos`` from ``unit(dim, 0)`` whose
    float16 copy scores at least 5e-5 away from it, so a float16 score and a
    float32 score can be told apart."""
    for step in range(10):
        c = cos + 0.0003 * step
        v = at_distance(dim, float(np.sqrt(2.0 * (1.0 - c))), axis)
        if abs(frame_score(_e0(dim), v) - float_score(_e0(dim), v)) >= 5e-5:
            return v
    raise AssertionError(f"no cosine near {cos} separates float16 from float32")


def _e0(dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[0] = 1.0
    return v


def reversed_pairs(dim: int, query, count: int, *, gap: float = 2e-3,
                   seed: int = 7) -> list[tuple[np.ndarray, np.ndarray]]:
    """``count`` pairs ``(a, b)`` of unit vectors near ``query`` where ``a`` is nearer
    by int8 distance and ``b`` scores higher by frame score, by at least ``gap``.
    The pairs are spread so each pair's scores sit below the previous pair's."""
    rng = np.random.default_rng(seed)
    q = np.asarray(query, dtype=np.float32)
    out = []
    level = 0.80
    while len(out) < count:
        for _ in range(20_000):
            pair = []
            for _ in range(2):
                noise = rng.standard_normal(dim).astype(np.float32)
                noise -= noise.dot(q) * q
                noise /= np.linalg.norm(noise)
                c = level + rng.uniform(-0.004, 0.004)
                v = (c * q + np.sqrt(1 - c * c) * noise).astype(np.float32)
                pair.append(v / np.linalg.norm(v))
            a, b = pair
            if int8_distance(q, a) > int8_distance(q, b):
                a, b = b, a
            if (int8_distance(q, a) < int8_distance(q, b)
                    and frame_score(q, b) - frame_score(q, a) >= gap):
                out.append((a, b))
                level -= 0.01
                break
        else:
            raise AssertionError("no reversed pair found; widen the search")
    return out


# -- state ----------------------------------------------------------------------


def moved_flag(index) -> str | None:
    with index.engine.connect() as conn:
        row = conn.execute(
            text("SELECT value FROM index_meta WHERE key = :k"), {"k": MOVED_KEY},
        ).fetchone()
    return None if row is None else str(row[0])


def set_moved(index) -> None:
    index.sql("INSERT OR REPLACE INTO index_meta(key, value) VALUES (:k, '1')", k=MOVED_KEY)


def set_unmoved(index) -> None:
    index.sql("DELETE FROM index_meta WHERE key = :k", k=MOVED_KEY)


def has_frame_table(index) -> bool:
    return index.create_sql(FRAME_TABLE) is not None


def frame_dim(index) -> int:
    sql = index.create_sql(FRAME_TABLE)
    assert sql is not None, f"{FRAME_TABLE} does not exist"
    match = _INT8_DIM.search(sql)
    assert match, f"{FRAME_TABLE} has no int8[N] column: {sql}"
    return int(match.group(1))


def ensure_frame_table(index, dim: int | None = None) -> None:
    """Create the frame table as the Definitions give it, when it is absent."""
    if has_frame_table(index):
        return
    dim = dim or index.dim("vec_clip")
    index.sql(
        f"CREATE VIRTUAL TABLE {FRAME_TABLE} USING vec0(embedding_id TEXT PRIMARY KEY, "
        f"drive TEXT PARTITION KEY, vector int8[{dim}] distance_metric=l2, "
        "+vector16 BLOB)"
    )


def frame_rows(index) -> dict[str, tuple[str | None, bytes, bytes]]:
    """embedding_id -> (drive, int8 vector bytes, vector16 bytes)."""
    assert has_frame_table(index), f"{FRAME_TABLE} does not exist"
    with index.engine.connect() as conn:
        got = conn.execute(
            text(f"SELECT embedding_id, drive, vector, vector16 FROM {FRAME_TABLE}")
        ).fetchall()
    assert len(got) == len({r[0] for r in got}), f"{FRAME_TABLE} holds a duplicate id"
    return {r[0]: (r[1], bytes(r[2]), bytes(r[3])) for r in got}


def expected_frame_row(drive, vector) -> tuple[str | None, bytes, bytes]:
    return (drive, q8(vector).tobytes(), f16(vector))


def homes(index) -> dict[str, str]:
    """embedding_id -> vector_table, for every ``embeddings`` row."""
    with index.engine.connect() as conn:
        return {
            r[0]: r[1] for r in conn.execute(text("SELECT id, vector_table FROM embeddings"))
        }


def clip_partition_ids(index) -> set[str]:
    with index.engine.connect() as conn:
        return {
            r[0] for r in conn.execute(text(
                "SELECT embedding_id FROM vec_clip WHERE embedding_type = 'clip'"
            ))
        }


# -- seeding --------------------------------------------------------------------


class Library:
    """Files, ``embeddings`` rows and vectors in either home, written together.

    ``home="vec_clip_frame"`` stores the frame in the frame table (creating it from
    the spec's DDL when absent); ``home="vec_clip"`` stores it in the keyed
    ``vec_clip`` as every writer before SPEC-ADDON-207 did.
    """

    def __init__(self, index):
        self.index = index
        self.dim = index.dim("vec_clip")
        self._files: dict[str, dict] = {}
        self._rows: list[dict] = []
        self._n = 0
        self.vectors: dict[str, np.ndarray] = {}

    def file(self, file_id, *, drive=HOME, active=True, mime="video/mp4",
             duration=None) -> "Library":
        file_type = mime.split("/")[0]
        if file_type not in ("video", "image", "audio"):
            file_type = "document"
        self._files.setdefault(file_id, dict(
            drive=drive, active=active, mime=mime, file_type=file_type, duration=duration,
        ))
        return self

    def frame(self, file_id, t, vector, *, home=FRAME_TABLE, drive=HOME, active=True,
              row_drive=FILE_DRIVE, etype="clip", partition=None, emb_id=None,
              embedding=True, stored=True, mime="video/mp4") -> str:
        """One row. ``file_id=None`` writes no ``indexed_files`` row;
        ``embedding=False`` no ``embeddings`` row; ``stored=False`` no vector."""
        if file_id is not None:
            self.file(file_id, drive=drive, active=active, mime=mime)
        self._n += 1
        emb_id = emb_id or f"f{self._n:05d}"
        vec = np.asarray(vector, dtype=np.float32)
        self.vectors[emb_id] = vec
        self._rows.append(dict(
            id=emb_id, file_id=file_id, t=t, etype=etype, home=home,
            row_drive=row_drive, partition=etype if partition is None else partition,
            embedding=embedding, stored=stored, vector=vec,
        ))
        return emb_id

    def thumb(self, file_id, vector, **kw) -> str:
        kw.setdefault("mime", "image/jpeg")
        return self.frame(file_id, None, vector, home="vec_clip", etype="clip_thumbnail", **kw)

    def _drive_of(self, row):
        drive = row["row_drive"]
        if drive is FILE_DRIVE:
            return None if row["file_id"] is None else self._files[row["file_id"]]["drive"]
        if drive is NULL:
            return None
        return drive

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
                    embedding_type=r["etype"], vector_table=r["home"],
                    timestamp_start=r["t"], content_preview="x",
                )
                for r in self._rows if r["embedding"]
            ])
        if any(r["home"] == FRAME_TABLE and r["stored"] for r in self._rows):
            ensure_frame_table(self.index)
        with self.index.engine.begin() as conn:
            for r in self._rows:
                if not r["stored"]:
                    continue
                drive = self._drive_of(r)
                if r["home"] == FRAME_TABLE:
                    conn.execute(
                        text(
                            f"INSERT INTO {FRAME_TABLE}(embedding_id, drive, vector, vector16) "
                            "VALUES (:i, :d, vec_int8(:q), :h)"
                        ),
                        {"i": r["id"], "d": drive, "q": q8(r["vector"]).tobytes(),
                         "h": f16(r["vector"])},
                    )
                    continue
                cols, vals = ["embedding_id"], [":i"]
                params = {"i": r["id"], "v": r["vector"].tobytes()}
                if r["partition"] is not NO_TYPE:
                    cols.append("embedding_type")
                    vals.append(":t")
                    params["t"] = r["partition"]
                if r["row_drive"] is not NULL:
                    cols.append("drive")
                    vals.append(":d")
                    params["d"] = drive
                cols.append("vector")
                vals.append(":v")
                conn.execute(
                    text(f"INSERT INTO vec_clip({', '.join(cols)}) VALUES ({', '.join(vals)})"),
                    params,
                )
        self._rows.clear()
        self._files.clear()
