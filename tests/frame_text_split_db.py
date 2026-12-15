"""Seeding for the SPEC-ADDON-203 tests: rows of explicit file types and explicit
``vec_text`` partitions, and the split marker.

``vec_partition_db.SearchIndex.add_many`` makes every file a video, which would make
every ``text_content`` row a frame-text row; these helpers name the file type.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sqlalchemy import text

import app.database as database
from app.models import Embedding, IndexedFile

HOME = "family"
OTHER = "elsewhere"
MARKER = "vec_text_frame_split"
LOFT_MIME = "application/vnd.litloft.loft+json"
TEXT_PARTITIONS = ("metadata", "whisper", "text_content", "tfidf_keywords", "vision_description")

#: A partition argument that stores the row without a partition value.
NULL = object()

VIDEO = "video/mp4"
DOC = "text/plain"
PICTURE = "image/jpeg"
AUDIO = "audio/mpeg"


def file_type_for(mime: str) -> str:
    if mime == LOFT_MIME:
        return "video"
    head = mime.split("/")[0]
    return head if head in ("video", "image", "audio") else "document"


@dataclass(frozen=True)
class Row:
    """One ``embeddings`` row and its ``vec_text`` row.

    ``mime=None`` leaves the file without an ``indexed_files`` row. ``partition``
    defaults to the embedding type, as every writer before SPEC-ADDON-203 keyed it.
    """

    file_id: str
    mime: str | None
    emb_id: str
    etype: str
    vector: np.ndarray
    partition: object = None
    drive: str = HOME
    active: bool = True
    chunk_index: int | None = None
    start: float | None = None
    end: float | None = None
    preview: str = "x"

    @property
    def is_frame_text(self) -> bool:
        return (
            self.mime is not None
            and file_type_for(self.mime) == "video"
            and self.etype == "text_content"
        )

    @property
    def stored_partition(self):
        return self.etype if self.partition is None else self.partition


def add_rows(index, rows: list[Row]) -> None:
    files: dict[str, Row] = {}
    for row in rows:
        if row.mime is not None:
            files.setdefault(row.file_id, row)
    with database.get_search_db() as s:
        existing = {
            r[0] for r in s.execute(
                text("SELECT file_id FROM indexed_files")
            ).fetchall()
        }
        s.add_all([
            IndexedFile(
                file_id=f, drive=r.drive, filename=f"{f}.bin",
                file_path=f"/drives/{r.drive}/{f}.bin", file_type=file_type_for(r.mime),
                mime_type=r.mime, file_size=1, active=r.active,
            )
            for f, r in files.items() if f not in existing
        ])
        s.add_all([
            Embedding(
                id=r.emb_id, file_id=r.file_id, embedding_type=r.etype,
                vector_table="vec_text", content_preview=r.preview,
                chunk_index=r.chunk_index, timestamp_start=r.start, timestamp_end=r.end,
            )
            for r in rows
        ])
    keyed = [r for r in rows if r.stored_partition is not NULL]
    unkeyed = [r for r in rows if r.stored_partition is NULL]
    with index.engine.begin() as conn:
        has_drive = "drive" in {
            row[1] for row in conn.execute(text("PRAGMA table_info(vec_text)"))
        }
        if keyed and has_drive:
            conn.execute(
                text(
                    "INSERT INTO vec_text(embedding_id, embedding_type, drive, vector) "
                    "VALUES (:i, :t, :d, :v)"
                ),
                [
                    {"i": r.emb_id, "t": r.stored_partition,
                     "d": r.drive if r.mime is not None else None,
                     "v": np.asarray(r.vector, dtype=np.float32).tobytes()}
                    for r in keyed
                ],
            )
        elif keyed:
            conn.execute(
                text(
                    "INSERT INTO vec_text(embedding_id, embedding_type, vector) "
                    "VALUES (:i, :t, :v)"
                ),
                [
                    {"i": r.emb_id, "t": r.stored_partition,
                     "v": np.asarray(r.vector, dtype=np.float32).tobytes()}
                    for r in keyed
                ],
            )
        if unkeyed:
            conn.execute(
                text("INSERT INTO vec_text(embedding_id, vector) VALUES (:i, :v)"),
                [
                    {"i": r.emb_id, "v": np.asarray(r.vector, dtype=np.float32).tobytes()}
                    for r in unkeyed
                ],
            )


def put_orphan(index, emb_id: str, vector: np.ndarray, partition: str = "text_content") -> None:
    index.put_vector("vec_text", emb_id, vector, partition=partition)


def marker(index) -> str | None:
    with index.engine.connect() as conn:
        row = conn.execute(
            text("SELECT value FROM index_meta WHERE key = :k"), {"k": MARKER},
        ).fetchone()
    return None if row is None else row[0]


def set_split(index) -> None:
    index.sql(
        "INSERT OR REPLACE INTO index_meta(key, value) VALUES (:k, '1')", k=MARKER,
    )


def set_mixed(index) -> None:
    index.sql("DELETE FROM index_meta WHERE key = :k", k=MARKER)


def derived_partition(row: Row) -> str:
    return "frame_text" if row.is_frame_text else row.etype
