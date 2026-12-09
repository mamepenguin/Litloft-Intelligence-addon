"""Reads of the embedding and file rows behind a vector-search id list."""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import select

from app.models import Embedding, IndexedFile

#: Well under SQLite's default bound-variable limit of 999 on older builds.
CHUNK = 500


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def embeddings_by_id(readable, ids: Iterable[str], *columns):
    """``columns`` of the ``embeddings`` rows ``ids`` names, read by primary key.

    Only the ids may condition the statement: next to any other condition,
    ``id IN (...)`` with a few dozen ids makes SQLite start from an index on
    that column and walk the rows under it, whatever the data. The list is
    chunked at SQLite's bound-variable limit.
    """
    wanted = list(dict.fromkeys(ids))
    rows = []
    for chunk in _chunks(wanted, CHUNK):
        rows.extend(
            readable.execute(
                select(*columns).where(Embedding.id.in_(chunk))
            ).all()
        )
    return rows


def files_by_id(readable, file_ids: Iterable[str], *columns):
    """``columns`` of the ``indexed_files`` rows ``file_ids`` names, read by primary key.

    The same shape as ``embeddings_by_id``: the file id list is the
    statement's only condition, so the caller filters drive, activity and
    type itself.
    """
    wanted = list(dict.fromkeys(file_ids))
    rows = []
    for chunk in _chunks(wanted, CHUNK):
        rows.extend(
            readable.execute(
                select(*columns).where(IndexedFile.file_id.in_(chunk))
            ).all()
        )
    return rows
