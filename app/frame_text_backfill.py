"""Replaces the frame-text vectors of videos built under the per-chunk rule.

A video built before the window rule holds one ``text_content`` vector per
stored segment. This pass reads a candidate's stored text, encodes its windows
and rewrites that video's embeddings, leaving its keyword rows and flags alone.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Any

from sqlalchemy import text as sql_text
from sqlalchemy.orm import Session

from app.database import get_search_db, get_search_db_read
from app.frame_text_lines import frame_segments
from app.vec_partition import FRAME_TEXT
from app.workers.frame_ocr import _build_windows, _read_stored_chunks
from app.workers.metadata import _remove_embeddings, _store_embedding, embed_passages

logger = logging.getLogger(__name__)

_PREFIX = "frame text vector backfill"
_POLL_SECONDS = 0.05

_CANDIDATE_WHERE = (
    "f.frame_ocr_indexed "
    "AND (f.frame_text_vector_rule IS NULL OR f.frame_text_vector_rule < 2) "
    "AND EXISTS (SELECT 1 FROM video_frame_texts t WHERE t.file_id = f.file_id)"
)


def _queue_paused() -> bool:
    from app import dependencies

    try:
        return dependencies.get_index_manager().is_paused()
    except RuntimeError:
        return False


def _wait_while_paused(stop: threading.Event) -> bool:
    """Block while the index queue is paused. False when asked to stop."""
    while _queue_paused():
        if stop.wait(_POLL_SECONDS * 4):
            return False
    return not stop.is_set()


def _collect() -> list[str]:
    with get_search_db_read() as session:
        rows = session.execute(
            sql_text(
                "SELECT f.file_id FROM indexed_files f "
                f"WHERE {_CANDIDATE_WHERE} ORDER BY f.file_id"
            )
        ).all()
    return [row[0] for row in rows]


def _still_a_candidate(session: Session, file_id: str) -> bool:
    return session.execute(
        sql_text(
            "SELECT 1 FROM indexed_files f "
            f"WHERE f.file_id = :fid AND {_CANDIDATE_WHERE}"
        ),
        {"fid": file_id},
    ).first() is not None


def _write(file_id: str, windows: list[Any], vectors: list[Any]) -> bool:
    """Store the windows as ``file_id``'s frame-text vectors. False when skipped."""
    with get_search_db() as session:
        if not _still_a_candidate(session, file_id):
            return False
        _remove_embeddings(session, file_id, "text_content")
        for ordinal, (window, vector) in enumerate(zip(windows, vectors)):
            _store_embedding(
                session=session,
                embedding_id=f"txt_{file_id}_{window.chunk_index}_{ordinal:08x}",
                file_id=file_id,
                embedding_type="text_content",
                vector_table="vec_text",
                vector=vector,
                content_preview=window.text[:200],
                page=None,
                chunk_index=window.chunk_index,
                timestamp_start=window.start,
                timestamp_end=window.end,
                partition=FRAME_TEXT,
            )
        session.execute(
            sql_text(
                "UPDATE indexed_files SET frame_text_vector_rule = 2 "
                "WHERE file_id = :fid"
            ),
            {"fid": file_id},
        )
    return True


def _rewrite(file_id: str, stop: threading.Event) -> bool:
    chunks = _read_stored_chunks(file_id)
    windows = _build_windows(frame_segments(chunks))
    vectors = list(embed_passages([window.text for window in windows])) if windows else []
    if stop.is_set():
        return False
    return _write(file_id, windows, vectors)


def run_frame_text_backfill_pass(stop: threading.Event | None = None) -> None:
    """Rewrite every backfill candidate, one file at a time.

    Runs on the calling thread. ``stop`` returns the pass at the next file
    boundary, and no write transaction begins after it is set.
    """
    stop = stop or threading.Event()
    if os.environ.get("INTELLIGENCE_SEARCH_DB_PATH", "").strip():
        return
    try:
        candidates = _collect()
    except Exception:
        logger.exception("%s: failed", _PREFIX)
        return
    if not candidates:
        return

    logger.info("%s: start files=%d", _PREFIX, len(candidates))
    written = failed = 0
    for file_id in candidates:
        if not _wait_while_paused(stop):
            return
        try:
            if _rewrite(file_id, stop):
                written += 1
        except Exception as exc:
            failed += 1
            logger.warning(
                "%s: failed for %s: %s", _PREFIX, file_id, type(exc).__name__,
                exc_info=True,
            )
    if stop.is_set():
        return
    logger.info("%s: done files=%d failed=%d", _PREFIX, written, failed)


async def frame_text_backfill_loop() -> None:
    """Run one backfill pass, then return.

    Cancelling the loop stops the pass at its next file boundary.
    """
    stop = threading.Event()
    pass_task: asyncio.Task | None = None
    try:
        pass_task = asyncio.ensure_future(
            asyncio.to_thread(run_frame_text_backfill_pass, stop)
        )
        await asyncio.shield(pass_task)
    except asyncio.CancelledError:
        stop.set()
        if pass_task is not None:
            await asyncio.wait({pass_task}, timeout=5)
        raise
