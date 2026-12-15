"""Seeding for the SPEC-ADDON-212 tests: ``vec_text`` rows with an explicit row drive,
and ``vec_text`` put into the keyed or the unkeyed state by hand.

``hand_key`` and ``unkey`` recreate ``vec_text`` with the same rows, so a test can
compare one set of contents in both states. The keyed schema is the one the spec
names: ``embedding_id``, ``embedding_type``, ``drive``, ``vector``.
"""

from __future__ import annotations

import re

import numpy as np
from sqlalchemy import text

import app.database as database
from app.models import Embedding, IndexedFile
from tests.frame_text_split_db import LOFT_MIME, file_type_for

HOME = "family"
OTHER = "elsewhere"
THIRD = "attic"

#: A ``row_drive`` argument meaning "the file's drive".
FILE_DRIVE = object()
#: A ``row_drive`` argument that stores the row without a drive value.
NULL = object()

VIDEO = "video/mp4"
DOC = "text/plain"
PICTURE = "image/jpeg"
AUDIO = "audio/mpeg"
LOFT = LOFT_MIME

_KEY = re.compile(r"\bdrive\s+text\s+partition\s+key", re.IGNORECASE)
_ORDER = re.compile(
    r"embedding_id\b.*\bembedding_type\b.*\bdrive\b.*\bvector\b", re.IGNORECASE | re.DOTALL,
)


def score_at(d: float) -> float:
    return 1.0 - d * d / 2.0


def distance(score: float) -> float:
    return float(np.sqrt(2.0 * (1.0 - score)))


def is_keyed(index) -> bool:
    return _KEY.search(index.create_sql("vec_text") or "") is not None


def has_spec_column_order(index) -> bool:
    return _ORDER.search(index.create_sql("vec_text") or "") is not None


def _columns(index) -> list[str]:
    with index.engine.connect() as conn:
        return [r[1] for r in conn.execute(text("PRAGMA table_info(vec_text)"))]


def rows(index) -> dict[str, tuple[str | None, str | None, bytes]]:
    """embedding_id -> (partition value, row drive, vector bytes). The table must be keyed."""
    assert is_keyed(index), f"vec_text is not keyed: {index.create_sql('vec_text')}"
    with index.engine.connect() as conn:
        got = conn.execute(
            text("SELECT embedding_id, embedding_type, drive, vector FROM vec_text")
        ).fetchall()
    assert len(got) == len({r[0] for r in got}), "vec_text holds a duplicate id"
    return {r[0]: (r[1], r[2], bytes(r[3])) for r in got}


def plain_rows(index) -> dict[str, tuple[str | None, bytes]]:
    """embedding_id -> (partition value, vector bytes), in either state."""
    return index.keyed("vec_text")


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
    dim = index.dim("vec_text")
    cols = _columns(index)
    with index.engine.connect() as conn:
        if "drive" in cols:
            old = conn.execute(
                text("SELECT embedding_id, embedding_type, drive, vector FROM vec_text")
            ).fetchall()
        else:
            old = [
                (r[0], r[1], None, r[2]) for r in conn.execute(
                    text("SELECT embedding_id, embedding_type, vector FROM vec_text")
                )
            ]
    lookup = file_drives(index)
    with index.engine.begin() as conn:
        conn.execute(text("DROP TABLE vec_text"))
        if keyed:
            conn.execute(text(
                "CREATE VIRTUAL TABLE vec_text USING vec0(embedding_id TEXT PRIMARY KEY, "
                "embedding_type TEXT PARTITION KEY, drive TEXT PARTITION KEY, "
                f"vector float[{dim}])"
            ))
            params = []
            for emb_id, etype, drive, vec in old:
                if drives is not None and emb_id in drives:
                    drive = drives[emb_id]
                elif drive is None:
                    drive = lookup.get(emb_id)
                params.append({"i": emb_id, "t": etype, "d": drive, "v": bytes(vec)})
            if params:
                conn.execute(
                    text(
                        "INSERT INTO vec_text(embedding_id, embedding_type, drive, vector) "
                        "VALUES (:i, :t, :d, :v)"
                    ),
                    params,
                )
        else:
            conn.execute(text(
                "CREATE VIRTUAL TABLE vec_text USING vec0(embedding_id TEXT PRIMARY KEY, "
                f"embedding_type TEXT PARTITION KEY, vector float[{dim}])"
            ))
            params = [
                {"i": emb_id, "t": etype, "v": bytes(vec)} for emb_id, etype, _d, vec in old
            ]
            if params:
                conn.execute(
                    text(
                        "INSERT INTO vec_text(embedding_id, embedding_type, vector) "
                        "VALUES (:i, :t, :v)"
                    ),
                    params,
                )


def hand_key(index, drives: dict[str, str | None] | None = None) -> None:
    """Recreate ``vec_text`` keyed, each row in its file drive unless ``drives``
    names another value for it."""
    _recreate(index, keyed=True, drives=drives)


def unkey(index) -> None:
    """Recreate ``vec_text`` as the type-partitioned table without a drive key."""
    _recreate(index, keyed=False)


def is_frame_text(mime: str | None, etype: str) -> bool:
    return mime is not None and file_type_for(mime) == "video" and etype == "text_content"


class Texts:
    """Files, ``embeddings`` rows and ``vec_text`` rows, written together.

    The vec row is written with a ``drive`` value only when the table has the
    column, so the same seeding runs against either state.
    """

    def __init__(self, index):
        self.index = index
        self.dim = index.dim("vec_text")
        self._files: dict[str, dict] = {}
        self._rows: list[dict] = []
        self._n = 0

    def file(self, file_id, *, drive=HOME, active=True, mime=DOC) -> "Texts":
        self._files.setdefault(file_id, dict(drive=drive, active=active, mime=mime))
        return self

    def row(self, file_id, etype, vector, *, mime=DOC, drive=HOME, active=True,
            row_drive=FILE_DRIVE, partition=None, emb_id=None, embedding=True,
            chunk_index=None, start=None, end=None, preview="x") -> str:
        """One text row. ``file_id=None`` writes no ``indexed_files`` row; with
        ``embedding=False`` no ``embeddings`` row either (an orphan). ``partition``
        defaults to the derived partition."""
        if file_id is not None:
            self.file(file_id, drive=drive, active=active, mime=mime)
            mime = self._files[file_id]["mime"]
        self._n += 1
        emb_id = emb_id or f"t{self._n:05d}"
        derived = "frame_text" if is_frame_text(mime if file_id else None, etype) else etype
        self._rows.append(dict(
            id=emb_id, file_id=file_id, etype=etype, row_drive=row_drive,
            partition=derived if partition is None else partition, derived=derived,
            embedding=embedding, chunk_index=chunk_index, start=start, end=end,
            preview=preview, vector=np.asarray(vector, dtype=np.float32),
        ))
        return emb_id

    def expected(self) -> dict[str, tuple]:
        """What a keyed ``vec_text`` holds for the buffered rows once every row is in
        its derived partition and its file drive; orphans are absent."""
        out = {}
        for r in self._rows:
            if not r["embedding"]:
                continue
            drive = None
            if r["file_id"] is not None:
                drive = self._files[r["file_id"]]["drive"]
            out[r["id"]] = (r["derived"], drive, r["vector"].tobytes())
        return out

    def commit(self) -> None:
        with database.get_search_db() as s:
            existing = {
                r[0] for r in s.execute(text("SELECT file_id FROM indexed_files")).fetchall()
            }
            s.add_all([
                IndexedFile(
                    file_id=f, drive=v["drive"], filename=f"{f}.bin",
                    file_path=f"/drives/{v['drive']}/{f}.bin",
                    file_type=file_type_for(v["mime"]), mime_type=v["mime"], file_size=1,
                    active=v["active"],
                )
                for f, v in self._files.items() if f not in existing
            ])
            s.add_all([
                Embedding(
                    id=r["id"], file_id=r["file_id"] or f"nofile_{r['id']}",
                    embedding_type=r["etype"], vector_table="vec_text",
                    content_preview=r["preview"], chunk_index=r["chunk_index"],
                    timestamp_start=r["start"], timestamp_end=r["end"],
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
            if typed:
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
                        f"INSERT INTO vec_text({', '.join(cols)}) "
                        f"VALUES ({', '.join(names[c] for c in cols)})"
                    ),
                    params,
                )
        self._rows.clear()
        self._files.clear()
