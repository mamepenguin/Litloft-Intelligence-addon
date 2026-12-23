"""Index manager: diff detection, queue management, and priority control.

Compares Litloft DB with the search index to detect new, updated,
and removed files. Manages an asyncio-based task queue for processing
files through the indexing pipeline.
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from sqlalchemy import and_, or_, select
from sqlalchemy import text as sql_text

from app.config import resolve_file_path, resolve_stored_path, settings
from app.database import (
    delete_fts_file,
    delete_fts_text_content,
    delete_fts_transcripts,
    get_litloft_db,
    get_search_engine,
    get_search_db,
    get_search_db_read,
    upsert_fts_file,
    validate_vector_table,
)
from app.idf_backfill import mark_idf_terms_stale, request_idf_backfill
from app.models import (
    Embedding,
    FollowupItem,
    IndexedFile,
    KeptOriginal,
    PictureLines,
    PictureText,
    TranscriptChunk,
    TranscriptWord,
    VideoFrameScan,
    VideoFrameText,
)
from app.processing_events import emit_processing_updated
from app.sidecar_match import match_siblings
from app.vec_partition import (
    FRAME_TABLE,
    frames_moved,
    is_clip_drive_keyed,
    is_text_drive_keyed,
    repair_frame_drives,
    repair_unkeyed_rows,
    rekey_frame,
    rekey_vector,
)
from app.workers.blip import check_idle_unload as check_blip_idle_unload
from app.workers.clip_concepts import check_idle_unload as check_clip_concepts_idle_unload
from app.workers.clip import (
    index_clip,
    thumbnails_dir,
    _resolve_thumbnail_abspath,
    IMAGE_TYPES,
    THUMBNAIL_FALLBACK_TYPES,
    VIDEO_TYPES,
    check_idle_unload as check_clip_image_idle_unload,
)
from app.workers.metadata import (
    has_nonempty_page_ocr_text,
    index_metadata_batch,
    index_text_content,
)
from app.workers.frame_ocr import (
    FRAME_OCR_RULE,
    frame_read_is_outdated,
    index_frame_ocr,
)
from app.workers.frame_scan import index_frame_scan
from app.workers.page_ocr import index_page_ocr
from app.workers import aligner
from app.workers import blip
from app.workers import loft_media
from app.workers.ocr import (
    check_idle_unload as check_ocr_idle_unload,
    index_ocr,
    OCR_IMAGE_TYPES,
)
from app.workers.transcription.haas_local import (
    check_idle_unload as check_haas_idle_unload,
)
from app.workers.whisper import (
    check_idle_unload as check_whisper_idle_unload,
    index_tfidf_keywords_backfill,
    index_whisper,
    TRANSCRIBABLE_TYPES,
    LOFT_MIME,
)

logger = logging.getLogger(__name__)

# Under SQLite's bound-parameter limit, so an IN list never overflows it.
_RESET_BATCH_SIZE = 500

# MIME types for text content extraction (shared across all indexing logic)
TEXT_MIMES = frozenset({
    "text/plain", "text/markdown", "text/csv",
    "application/json", "application/pdf",
    "text/srt", "text/vtt",
    # Office Open XML formats
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    # HTML / XHTML (spec 2026-05-12-html-indexing)
    "text/html", "application/xhtml+xml",
    "application/epub+zip",
})


class TaskType(str, Enum):
    METADATA = "metadata"
    CLIP = "clip"
    WHISPER = "whisper"
    TEXT_CONTENT = "text_content"
    TFIDF_KEYWORDS = "tfidf_keywords"
    OCR = "ocr"
    FRAME_OCR = "frame_ocr"
    PAGE_OCR = "page_ocr"
    FRAME_SCAN = "frame_scan"
    LOFT_MEDIA = "loft_media"


class QueueState(str, Enum):
    RUNNING = "running"
    PAUSED = "paused"


@dataclass(frozen=True)
class IndexTask:
    """A single indexing task in the queue."""

    file_id: str
    task_type: TaskType
    priority: int = 0  # Higher = processed first


@dataclass
class QueueStatus:
    """Current state of the indexing queue."""

    state: QueueState = QueueState.RUNNING
    processing_count: int = 0
    waiting_count: int = 0


@dataclass
class IndexStatus:
    """Overall indexing status."""

    total_indexed: int = 0
    metadata_indexed: int = 0
    clip_indexed: int = 0
    clip_thumbnail_indexed: int = 0
    whisper_indexed: int = 0
    text_indexed: int = 0
    tfidf_keywords_indexed: int = 0
    ocr_indexed: int = 0
    frame_ocr_indexed: int = 0
    page_ocr_indexed: int = 0
    frame_scan_indexed: int = 0
    pending_metadata: int = 0
    pending_clip: int = 0
    pending_clip_thumbnail: int = 0
    pending_whisper: int = 0
    pending_text: int = 0
    pending_tfidf_keywords: int = 0
    pending_ocr: int = 0
    pending_frame_ocr: int = 0
    pending_page_ocr: int = 0
    pending_frame_scan: int = 0


def _outdated_frame_read():
    """SQL condition: a native video's stored read was made under an older rule."""
    return and_(
        IndexedFile.mime_type.in_(list(VIDEO_TYPES)),
        IndexedFile.frame_ocr_read.is_(True),
        IndexedFile.frame_ocr_indexed.is_(True),
        or_(
            IndexedFile.frame_ocr_rule.is_(None),
            IndexedFile.frame_ocr_rule < FRAME_OCR_RULE,
        ),
    )


def _outdated_frame_ids(file_ids: set[str]) -> set[str]:
    """The ids among ``file_ids`` whose frame task is a re-read."""
    with get_search_db_read() as session:
        rows = (
            session.query(IndexedFile)
            .filter(IndexedFile.file_id.in_(file_ids))
            .all()
        )
        return {
            row.file_id
            for row in rows
            if frame_read_is_outdated(
                mime_type=row.mime_type,
                frame_ocr_read=bool(row.frame_ocr_read),
                frame_ocr_indexed=bool(row.frame_ocr_indexed),
                frame_ocr_rule=row.frame_ocr_rule,
                mode=settings.features.video_frame_ocr,
            )
        }


def _is_outdated_frame_read(file_id: str) -> bool:
    """Whether ``file_id`` is about to be read again under the current rule."""
    return file_id in _outdated_frame_ids({file_id})


def _drifted_file_ids(rows: list[tuple[str, dict, dict]]) -> list[str]:
    """File ids whose IndexedFile snapshot no longer matches core.

    A different stored path counts only when the path core points at exists on
    disk: a drive that cannot be read for one pass resolves every path to its
    unresolved NFC spelling, and treating that as drift would flip rows between
    spellings.
    """
    drifted: list[str] = []
    for file_id, core, snap in rows:
        expected_path = resolve_stored_path(
            resolve_file_path(core["drive"], core["file_path"])
        )
        if expected_path is None:
            continue
        path_drift = snap["file_path"] != expected_path and os.path.exists(
            expected_path
        )
        if (
            snap["drive"] != core["drive"]
            or path_drift
            or snap["filename"] != core["filename"]
            or snap.get("file_type") != core.get("file_type")
            or snap.get("mime_type") != core.get("mime_type")
        ):
            drifted.append(file_id)
    return drifted


def _reopen_empty_loft_stages(
    session: object, indexed: IndexedFile, file_id: str,
) -> None:
    """Reopen the stages a `.loft` closed without storing anything.

    The media file that replaces a `.loft` is a native video for every stage
    the reference had nothing to give: a stage with rows, or a corrected kind,
    keeps its flag and its rows.
    """
    if (
        not indexed.transcript_corrected
        and session.query(TranscriptChunk.file_id).filter_by(
            file_id=file_id
        ).first() is None
    ):
        indexed.whisper_indexed = False
    if session.query(VideoFrameScan.file_id).filter_by(
        file_id=file_id
    ).first() is None:
        indexed.frame_scan_indexed = False
    if (
        not indexed.picture_text_corrected
        and session.query(VideoFrameText.file_id).filter_by(
            file_id=file_id
        ).first() is None
    ):
        indexed.frame_ocr_read = False
        indexed.frame_ocr_indexed = False
    if session.query(Embedding.file_id).filter_by(
        file_id=file_id, embedding_type="clip"
    ).first() is None:
        indexed.clip_indexed = False


def _loft_needs_reset(file_path: str, chunked: bool) -> bool | None:
    """Whether an indexed loft must be transcribed again; None if unlistable.

    Temp STT audio is an explicit request from Media Import and must re-run
    even when the loft already has VTT chunks.
    """
    loft_path = Path(resolve_stored_path(file_path))
    stem = loft_path.stem
    parent = loft_path.parent
    try:
        if (parent / f"{stem}.stt_temp.m4a").is_file():
            return True
    except OSError:
        return None
    if chunked:
        return False
    try:
        return bool(match_siblings(parent, stem, "*.vtt"))
    except OSError:
        return None


class IndexManager:
    """Manages the indexing pipeline and task queue.

    Provides methods for:
    - Detecting file differences between Litloft DB and search index
    - Queuing files for processing through the pipeline
    - Priority control and pause/resume
    - Periodic reconciliation
    """

    def __init__(
        self,
        auto_tags_worker: object | None = None,
        summaries_worker: object | None = None,
        retrieval_keywords_worker: object | None = None,
        chapter_suggestions_worker: object | None = None,
    ) -> None:
        self._auto_tags_worker = auto_tags_worker
        self._summaries_worker = summaries_worker
        self._retrieval_keywords_worker = retrieval_keywords_worker
        self._chapter_suggestions_worker = chapter_suggestions_worker
        self._queues: dict[TaskType, asyncio.PriorityQueue[tuple[int, float, IndexTask]]] = {
            task_type: asyncio.PriorityQueue()
            for task_type in TaskType
        }
        self._state = QueueState.RUNNING
        self._processing_count = 0
        # Per-task list of file_ids currently being processed, so /status
        # can render "now doing: 文字起こし of foo.mp4" instead of a single
        # opaque count. Lists (not sets) preserve enqueue order which makes
        # the dashboard view stable across polls.
        self._processing_by_type: dict[TaskType, list[str]] = {
            task_type: [] for task_type in TaskType
        }
        self._pause_event = asyncio.Event()
        self._pause_event.set()  # Start unpaused
        self._whisper_parallel = max(1, int(settings.workers.whisper_parallel))
        self._whisper_semaphore = asyncio.Semaphore(self._whisper_parallel)
        # Tracks file_ids already sitting in each per-type queue so that
        # repeated reconcile() / _resume_incomplete() calls (e.g. one per
        # scan-complete webhook) don't pile up duplicate entries.
        self._queued_by_type: dict[TaskType, set[str]] = {
            task_type: set() for task_type in TaskType
        }
        # Frame tasks that are re-reads of an outdated read, tracked while they
        # run so the `.loft` backlog is not held by them once the store has
        # moved the row on to the new rule.
        self._reread_running: set[str] = set()
        self._background_tasks: list[asyncio.Task] = []
        # Lifecycle webhooks (deleted / restored / purged / missing /
        # recovered) flip the same rows in opposite directions. While
        # their DB work ran inline on the event loop they could not
        # interleave; now that each hops to a worker thread they would
        # race for the write lock, which is not FIFO — a later event
        # could commit first and then be overwritten by an earlier one,
        # leaving ``active`` inverted until the next reconcile. This
        # asyncio lock restores the ordering without putting the DB work
        # back on the loop (an asyncio.Lock suspends, it does not block).
        self._lifecycle_lock = asyncio.Lock()

    async def start(self) -> None:
        """Start the background processing workers."""
        logger.info("Starting index manager")

        # Before the first sweep can queue a fetch: no download survives the
        # previous process, and a `.loft` whose stages were closed because no
        # frames could apply gets them reopened.
        loft_media.reset_worker_state()
        removed = await asyncio.to_thread(loft_media.clear_fetch_dir)
        if removed:
            logger.info("Removed %d leftover loft download(s)", removed)
        try:
            reopened = await asyncio.to_thread(_reopen_unclassified_lofts)
        except Exception as exc:  # noqa: BLE001 - the rest of indexing still starts
            logger.error("Loft reopen failed: %s", type(exc).__name__)
        else:
            if reopened:
                logger.info(
                    "Reopened %d unclassified loft(s) for fetching", reopened,
                )

        # Start worker tasks
        clip_count = settings.workers.clip_parallel
        self._background_tasks = [
            asyncio.create_task(self._metadata_worker(), name="metadata_worker"),
            asyncio.create_task(
                self._text_content_worker(), name="text_content_worker"
            ),
            *[
                asyncio.create_task(
                    self._clip_worker(), name=f"clip_worker_{i}"
                )
                for i in range(clip_count)
            ],
            *[
                asyncio.create_task(
                    self._whisper_worker(), name=f"whisper_worker_{i}"
                )
                for i in range(self._whisper_parallel)
            ],
            asyncio.create_task(
                self._tfidf_keywords_worker(), name="tfidf_keywords_worker"
            ),
            asyncio.create_task(self._ocr_worker(), name="ocr_worker"),
            asyncio.create_task(self._frame_ocr_worker(), name="frame_ocr_worker"),
            asyncio.create_task(self._frame_scan_worker(), name="frame_scan_worker"),
            asyncio.create_task(
                self._loft_media_worker(), name="loft_media_worker"
            ),
            asyncio.create_task(self._page_ocr_worker(), name="page_ocr_worker"),
            asyncio.create_task(
                self._reconciliation_worker(), name="reconciliation_worker"
            ),
            asyncio.create_task(
                self._idle_unload_worker(), name="idle_unload_worker"
            ),
        ]

    async def stop(self) -> None:
        """Stop all background workers gracefully."""
        logger.info("Stopping index manager")
        for task in self._background_tasks:
            task.cancel()
        await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks = []

    def pause(self) -> None:
        """Pause queue processing."""
        self._state = QueueState.PAUSED
        self._pause_event.clear()
        logger.info("Queue paused")

    def is_paused(self) -> bool:
        """Whether the queue is paused. Safe to read from any thread."""
        return not self._pause_event.is_set()

    def resume(self) -> None:
        """Resume queue processing."""
        self._state = QueueState.RUNNING
        self._pause_event.set()
        logger.info("Queue resumed")

    def get_queue_status(self) -> QueueStatus:
        """Get current queue status."""
        return QueueStatus(
            state=self._state,
            processing_count=self._processing_count,
            waiting_count=sum(q.qsize() for q in self._queues.values()),
        )

    def get_queue_breakdown(self) -> dict[str, dict[str, Any]]:
        """Per-task queue snapshot for the dashboard.

        Returns a mapping ``{task_type.value: {"waiting": int,
        "processing": [file_id, ...]}}``. ``processing`` is a copy so
        callers can iterate without holding the worker's reference.
        """
        return {
            task_type.value: {
                "waiting": self._queues[task_type].qsize(),
                "processing": list(self._processing_by_type[task_type]),
            }
            for task_type in TaskType
        }

    def get_index_status(self) -> IndexStatus:
        """Get overall indexing status from the database."""
        with get_search_db_read() as session:
            active_files = session.query(IndexedFile).filter(
                IndexedFile.active.is_(True)
            )

            total = active_files.count()
            metadata = active_files.filter(
                IndexedFile.metadata_indexed.is_(True)
            ).count()

            # Filter by applicable MIME types for type-specific counts
            clip_types = list(IMAGE_TYPES | VIDEO_TYPES | THUMBNAIL_FALLBACK_TYPES)
            clip = active_files.filter(
                IndexedFile.clip_indexed.is_(True),
                IndexedFile.mime_type.in_(clip_types),
            ).count()
            clip_thumbnail = active_files.filter(
                IndexedFile.clip_thumbnail_indexed.is_(True),
                IndexedFile.mime_type.in_(clip_types),
            ).count()

            whisper_types = list(TRANSCRIBABLE_TYPES) + [LOFT_MIME]
            whisper = active_files.filter(
                IndexedFile.whisper_indexed.is_(True),
                IndexedFile.mime_type.in_(whisper_types),
            ).count()

            text = active_files.filter(
                IndexedFile.text_indexed.is_(True),
                IndexedFile.mime_type.in_(list(TEXT_MIMES)),
            ).count()

            ocr_types = list(OCR_IMAGE_TYPES)
            ocr = active_files.filter(
                IndexedFile.ocr_indexed.is_(True),
                IndexedFile.mime_type.in_(ocr_types),
            ).count()

            tfidf_kw_types = whisper_types  # same MIME scope
            tfidf_kw = active_files.filter(
                IndexedFile.tfidf_keywords_indexed.is_(True),
                IndexedFile.mime_type.in_(tfidf_kw_types),
            ).count()

            # Count pending by type
            pending_metadata = active_files.filter(
                IndexedFile.metadata_indexed.is_(False),
            ).count()

            pending_clip = active_files.filter(
                IndexedFile.clip_indexed.is_(False),
                IndexedFile.mime_type.in_(clip_types),
            ).count()
            pending_clip_thumbnail = active_files.filter(
                IndexedFile.clip_thumbnail_indexed.is_(False),
                IndexedFile.mime_type.in_(clip_types),
            ).count()

            pending_whisper = active_files.filter(
                IndexedFile.whisper_indexed.is_(False),
                IndexedFile.mime_type.in_(whisper_types),
            ).count()

            pending_text = active_files.filter(
                IndexedFile.text_indexed.is_(False),
                IndexedFile.mime_type.in_(list(TEXT_MIMES)),
            ).count()

            pending_ocr = active_files.filter(
                IndexedFile.ocr_indexed.is_(False),
                IndexedFile.mime_type.in_(ocr_types),
            ).count()

            video_types = list(VIDEO_TYPES)
            # Pipeline videos: native videos, analysable `.loft`s and `.loft`s
            # the fetch has not classified yet. A `.loft` of another source
            # has no scan or frame read and is never counted.
            pipeline_frame = or_(
                IndexedFile.mime_type.in_(video_types),
                and_(
                    IndexedFile.mime_type == LOFT_MIME,
                    or_(
                        IndexedFile.loft_source.in_(("youtube", "web")),
                        IndexedFile.loft_source.is_(None),
                    ),
                ),
            )
            frame_ocr = active_files.filter(
                IndexedFile.frame_ocr_indexed.is_(True),
                pipeline_frame,
            )
            outdated_frames = _outdated_frame_read()
            pending_frame_query = active_files.filter(
                or_(
                    IndexedFile.frame_ocr_indexed.is_(False),
                    outdated_frames,
                ),
                pipeline_frame,
            )
            if settings.features.video_frame_ocr == "on_index":
                # An outdated read counts as pending and not as indexed, so
                # the widget's indexed + pending stays the number of videos.
                frame_ocr_count = frame_ocr.filter(~outdated_frames).count()
                pending_frame_ocr = pending_frame_query.count()
            else:
                frame_ocr_count = frame_ocr.count()
                pending_frame_ocr = 0
            page_ocr = active_files.filter(
                IndexedFile.page_ocr_indexed.is_(True),
                IndexedFile.mime_type == "application/pdf",
            ).count()
            pending_page_ocr = (
                active_files.filter(
                    IndexedFile.page_ocr_indexed.is_(False),
                    IndexedFile.mime_type == "application/pdf",
                ).count()
                if settings.features.scanned_pdf_ocr == "on_index"
                else 0
            )

            pending_tfidf_kw = active_files.filter(
                IndexedFile.tfidf_keywords_indexed.is_(False),
                IndexedFile.whisper_indexed.is_(True),
                IndexedFile.mime_type.in_(tfidf_kw_types),
            ).count()

            frame_scan = active_files.filter(
                IndexedFile.frame_scan_indexed.is_(True),
                pipeline_frame,
            ).count()
            pending_frame_scan = active_files.filter(
                IndexedFile.frame_scan_indexed.is_(False),
                pipeline_frame,
            ).count()

            return IndexStatus(
                total_indexed=total,
                metadata_indexed=metadata,
                clip_indexed=clip,
                clip_thumbnail_indexed=clip_thumbnail,
                whisper_indexed=whisper,
                text_indexed=text,
                tfidf_keywords_indexed=tfidf_kw,
                ocr_indexed=ocr,
                frame_ocr_indexed=frame_ocr_count,
                page_ocr_indexed=page_ocr,
                frame_scan_indexed=frame_scan,
                pending_metadata=pending_metadata,
                pending_clip=pending_clip,
                pending_clip_thumbnail=pending_clip_thumbnail,
                pending_whisper=pending_whisper,
                pending_text=pending_text,
                pending_tfidf_keywords=pending_tfidf_kw,
                pending_ocr=pending_ocr,
                pending_frame_ocr=pending_frame_ocr,
                pending_page_ocr=pending_page_ocr,
                pending_frame_scan=pending_frame_scan,
            )

    async def reconcile(self) -> dict[str, int]:
        """Reconcile search index with Litloft DB.

        Detects new files, removed files, and soft-deleted files. Also
        repairs IndexedFile snapshots whose ``(drive, file_path,
        filename)`` drifted from core (a missed ``files.moved`` webhook
        leaves the index pointing at the old path).

        Returns:
            Dict with counts of added, deactivated, purged, and
            drift_repaired files.
        """
        logger.info("Starting reconciliation with Litloft DB")
        added = 0
        deactivated = 0
        purged = 0
        drift_repaired = 0
        thumbnails_synced = 0

        try:
            # Every DB helper below is synchronous SQLAlchemy over tables
            # that grow with the library (tens of thousands of rows). Run
            # them off the event loop: a scan-complete webhook must never
            # make the addon's endpoints unreachable while it reconciles.
            litloft_files = await asyncio.to_thread(_get_litloft_files)
            indexed_meta = await asyncio.to_thread(_get_indexed_metadata)
            indexed_files = set(indexed_meta)

            litloft_ids = {f["id"] for f in litloft_files}
            # A file is "active" for indexing purposes only if it is neither
            # trashed (deleted_at) nor missing (missing_since). Missing files
            # keep their embeddings but are marked inactive so they don't
            # appear in search results — matching the soft-delete behaviour.
            litloft_active = {
                f["id"]
                for f in litloft_files
                if f["deleted_at"] is None and f.get("missing_since") is None
            }
            litloft_inactive = {
                f["id"]
                for f in litloft_files
                if f["deleted_at"] is not None or f.get("missing_since") is not None
            }
            litloft_by_id = {f["id"]: f for f in litloft_files}

            # New files: in Litloft (active) but not indexed
            new_ids = litloft_active - indexed_files
            if new_ids:
                added = await self._add_new_files(
                    [f for f in litloft_files if f["id"] in new_ids]
                )

            # Inactive (trashed or missing): deactivate in the index.
            # Only rows whose flag actually differs are written — a full
            # rewrite of every row on every scan is what used to stall
            # the loop.
            deactivated = await asyncio.to_thread(
                _set_files_active_bulk,
                {
                    file_id
                    for file_id in litloft_inactive & indexed_files
                    if indexed_meta[file_id]["active"]
                },
                active=False,
            )

            # Active: reactivate (covers "missing → recovered" and
            # "trash → restored" since both flow through this branch)
            # and self-heal IndexedFile snapshot drift (webhook fallback).
            reactivate: set[str] = set()
            to_compare: list[tuple[str, dict, dict]] = []
            for file_id in litloft_active & indexed_files:
                if not indexed_meta[file_id]["active"]:
                    reactivate.add(file_id)

                core = litloft_by_id.get(file_id)
                snap = indexed_meta.get(file_id)
                if core is None or snap is None:
                    continue
                to_compare.append((file_id, core, snap))

            # Listing directories on a slow bind mount must not stall the loop.
            drifted = await asyncio.to_thread(_drifted_file_ids, to_compare)

            await asyncio.to_thread(
                _set_files_active_bulk, reactivate, active=True
            )

            if drifted:
                await self.handle_files_moved(drifted)
                drift_repaired = len(drifted)
                logger.warning(
                    "reconcile() repaired drift on %d IndexedFile rows "
                    "(webhook may be unhealthy): drift_repaired=%d",
                    drift_repaired, drift_repaired,
                )

            # Purged: in index but not in Litloft DB at all
            # (user explicitly called DELETE /purge)
            orphaned = indexed_files - litloft_ids
            if orphaned:
                def _purge_orphans() -> int:
                    for file_id in orphaned:
                        _purge_file(file_id)
                    return len(orphaned)

                purged = await asyncio.to_thread(_purge_orphans)

            # Reset loft refs that were marked complete but have no transcript
            # (caption download may have failed initially and succeeded later)
            await asyncio.to_thread(self._reset_loft_refs_with_new_vtt)

            # A thumbnail rendered after the file was indexed reaches the
            # addon here, and reopening the leg in the same pass lets
            # _resume_incomplete() below queue it without a restart.
            thumbnails_synced = await asyncio.to_thread(
                _sync_thumbnail_paths, litloft_by_id, indexed_meta
            )
            # Unconditional: a CLIP job in flight during the sync read
            # the old path and closes its leg after it, and the next
            # reconcile sees no path change to trigger on.
            await asyncio.to_thread(reset_falsely_completed_clip_thumbnail)

            # Resume incomplete: re-queue files that were interrupted mid-indexing
            resumed = await self._resume_incomplete()

            logger.info(
                "Reconciliation complete: added=%d, deactivated=%d, purged=%d, "
                "drift_repaired=%d, thumbnails_synced=%d, resumed=%d",
                added, deactivated, purged, drift_repaired,
                thumbnails_synced, resumed,
            )

        except Exception as e:
            logger.error("Reconciliation failed: %s", e)
        finally:
            request_idf_backfill()

        return {
            "added": added,
            "deactivated": deactivated,
            "purged": purged,
            "drift_repaired": drift_repaired,
        }

    async def _add_new_files(self, files: list[dict]) -> int:
        """Add new files to the index and queue them for processing.

        Args:
            files: List of file dicts from Litloft DB.

        Returns:
            Number of files added.
        """
        from app.policy_client import is_feature_enabled

        # Per-drive policy gate: drop files whose drive disables the
        # ``index`` feature in drives.json before they touch the search
        # DB. The host already filters the scan-complete webhook for
        # listeners that opt in, but workers run reconcile() unprompted
        # too — so we re-check here. is_feature_enabled fails open on
        # network errors; this is a worker optimisation, not the
        # security boundary.
        permitted: list[dict] = []
        for f in files:
            try:
                if await is_feature_enabled(f["drive"], "index"):
                    permitted.append(f)
                else:
                    logger.debug(
                        "Skipping %s: intelligence.index disabled for drive %s",
                        f["id"], f["drive"],
                    )
            except Exception:
                # Defensive: never let policy lookup block real work.
                permitted.append(f)
        files = permitted

        def _insert_rows() -> int:
            added = 0
            with get_search_db() as session:
                for file_data in files:
                    try:
                        # Build tags text from Litloft DB
                        tags_text = _get_file_tags(file_data["id"])

                        # Resolve relative file_path to absolute using
                        # drive mounts
                        abs_path = resolve_stored_path(resolve_file_path(
                            file_data["drive"], file_data["file_path"]
                        ))
                        if not abs_path:
                            logger.warning(
                                "No mount configured for drive %s, skipping %s",
                                file_data["drive"], file_data["id"],
                            )
                            continue

                        filename = file_data["filename"]
                        title = file_data.get("title", "")
                        description = file_data.get("description", "")

                        indexed_file = IndexedFile(
                            file_id=file_data["id"],
                            drive=file_data["drive"],
                            filename=filename,
                            file_path=abs_path,
                            file_type=file_data["file_type"],
                            mime_type=file_data["mime_type"],
                            file_size=file_data["file_size"],
                            duration=file_data.get("duration"),
                            thumbnail_path=file_data.get("thumbnail_path"),
                            title=title,
                            description=description,
                            tags_text=tags_text,
                        )
                        session.add(indexed_file)

                        # Keep FTS5 trigram index in sync
                        upsert_fts_file(
                            session, file_data["id"],
                            filename, title, description, tags_text,
                        )

                        added += 1
                    except Exception as e:
                        logger.error(
                            "Failed to add file %s to index: %s",
                            file_data["id"], e,
                        )
            return added

        # One row per new file plus an N+1 tag lookup each: keep it off
        # the event loop so a large import stays serviceable.
        added = await asyncio.to_thread(_insert_rows)

        # Queue all new files for processing
        for file_data in files:
            await self._queue_file_tasks(file_data)

        return added

    def _reset_loft_refs_with_new_vtt(self) -> None:
        """Reset whisper_indexed for loft refs that gained VTT or temp audio.

        When caption download fails initially, the loft ref is marked
        whisper_indexed=True with no TranscriptChunks. If captions are
        later downloaded (via retry or refresh), this resets the flag so
        _resume_incomplete will re-queue them. Media Import can also place
        an adjacent ``*.stt_temp.m4a`` after the loft has already been
        indexed; that temp audio intentionally wins even if VTT chunks
        already exist (manual/always STT).
        """
        def _loft_refs(session, file_ids: list[str] | None = None) -> list:
            has_chunks = (
                session.query(TranscriptChunk.file_id)
                .filter(TranscriptChunk.file_id == IndexedFile.file_id)
                .exists()
            )
            query = session.query(
                IndexedFile.file_id, IndexedFile.file_path, has_chunks
            ).filter(
                IndexedFile.active.is_(True),
                IndexedFile.mime_type == LOFT_MIME,
                IndexedFile.whisper_indexed.is_(True),
                # A correction wins over a later VTT or temp audio; the
                # reference leaves this sweep until the owner confirms a
                # regenerate.
                IndexedFile.transcript_corrected.is_(False),
            )
            if file_ids is not None:
                query = query.filter(IndexedFile.file_id.in_(file_ids))
            return query.all()

        with get_search_db_read() as session:
            loft_refs = _loft_refs(session)

        # Listing every loft folder takes minutes on a large library behind
        # a slow bind mount, so it runs without the write lock and only
        # narrows the candidates.
        candidates: list[str] = []
        unlistable_count = 0
        for file_id, file_path, chunked in loft_refs:
            needs_reset = _loft_needs_reset(file_path, chunked)
            if needs_reset is None:
                unlistable_count += 1
            elif needs_reset:
                candidates.append(file_id)

        if unlistable_count:
            logger.warning(
                "Skipped %d loft ref(s) whose folder could not be listed",
                unlistable_count,
            )

        # A whisper job can finish between the scan and the write, so each
        # candidate is decided again under the lock the job writes with.
        reset_count = 0
        for i in range(0, len(candidates), _RESET_BATCH_SIZE):
            batch = candidates[i:i + _RESET_BATCH_SIZE]
            with get_search_db() as session:
                confirmed = [
                    file_id
                    for file_id, file_path, chunked in _loft_refs(session, batch)
                    if _loft_needs_reset(file_path, chunked)
                ]
                if confirmed:
                    reset_count += (
                        session.query(IndexedFile)
                        .filter(IndexedFile.file_id.in_(confirmed))
                        .update(
                            {IndexedFile.whisper_indexed: False},
                            synchronize_session=False,
                        )
                    )

        if reset_count:
            logger.info(
                "Reset %d loft ref(s) with new VTT/STT temp for re-indexing",
                reset_count,
            )

    async def _resume_incomplete(self) -> int:
        """Re-queue active files that have incomplete indexing.

        Finds files where any *_indexed flag is False and queues only
        the missing task types. For index types that don't apply to a
        file's mime_type (e.g., CLIP for audio), the flag is set to True
        directly. This handles recovery after a crash or container restart.

        Returns:
            Number of files re-queued.
        """
        resumed = 0

        clip_mimes = IMAGE_TYPES | VIDEO_TYPES | THUMBNAIL_FALLBACK_TYPES

        def _collect_incomplete() -> list[
            tuple[
                str, str, bool, bool, bool, bool, bool, bool, bool, bool, bool,
                bool, bool, bool, "int | None", bool, bool, "str | None", int,
                bool,
            ]
        ]:
            with get_search_db() as session:
                from sqlalchemy import or_

                from app.models import FollowupItem

                pending_ids = {
                    row[0]
                    for row in session.query(FollowupItem.file_id).all()
                }
                incomplete = (
                    session.query(IndexedFile)
                    .filter(
                        IndexedFile.active.is_(True),
                        or_(
                            IndexedFile.metadata_indexed.is_(False),
                            IndexedFile.clip_indexed.is_(False),
                            # Phase 4: existing files predating the
                            # clip_thumbnail rollout (spec
                            # 2026-05-02-thumbnail-clip-default-shallow-search.md)
                            # surface here so the next CLIP pass will fill
                            # the thumbnail leg.
                            IndexedFile.clip_thumbnail_indexed.is_(False),
                            IndexedFile.whisper_indexed.is_(False),
                            IndexedFile.text_indexed.is_(False),
                            IndexedFile.tfidf_keywords_indexed.is_(False),
                            IndexedFile.ocr_indexed.is_(False),
                            IndexedFile.frame_ocr_indexed.is_(False),
                            IndexedFile.page_ocr_indexed.is_(False),
                            IndexedFile.frame_scan_indexed.is_(False),
                            _outdated_frame_read(),
                            # A `.loft` whose fetch never built the video's
                            # candidates. The mime and source guards matter:
                            # the flag is false by default for every other row,
                            # so an unguarded check would sweep them all.
                            and_(
                                IndexedFile.mime_type == LOFT_MIME,
                                or_(
                                    IndexedFile.loft_source.in_(("youtube", "web")),
                                    IndexedFile.loft_source.is_(None),
                                ),
                                IndexedFile.loft_fetch_failures < 3,
                                IndexedFile.loft_candidates_done.is_(False),
                            ),
                        ),
                    )
                    .all()
                )

                # Mark inapplicable index types as done so they don't appear
                # as permanently incomplete (e.g., clip_indexed for audio)
                newly_done: dict[str, list[str]] = {}
                for f in incomplete:
                    if not f.clip_indexed and f.mime_type not in clip_mimes:
                        f.clip_indexed = True
                    if (
                        not f.clip_thumbnail_indexed
                        and f.mime_type not in clip_mimes
                    ):
                        f.clip_thumbnail_indexed = True
                    if (
                        not f.whisper_indexed
                        and f.mime_type not in TRANSCRIBABLE_TYPES
                        and f.mime_type != LOFT_MIME
                    ):
                        f.whisper_indexed = True
                        newly_done.setdefault(f.drive, []).append(f.file_id)
                    if not f.text_indexed and f.mime_type not in TEXT_MIMES:
                        f.text_indexed = True
                        newly_done.setdefault(f.drive, []).append(f.file_id)
                    # tfidf_keywords: only video/loft files with whisper done
                    if (
                        not f.tfidf_keywords_indexed
                        and not f.whisper_indexed
                        and not f.transcript_corrected
                        and f.file_id not in pending_ids
                    ):
                        f.tfidf_keywords_indexed = True
                    if (
                        not f.tfidf_keywords_indexed
                        and f.mime_type not in TRANSCRIBABLE_TYPES
                        and f.mime_type != LOFT_MIME
                        and not f.transcript_corrected
                        and f.file_id not in pending_ids
                    ):
                        f.tfidf_keywords_indexed = True
                    if not f.ocr_indexed and f.mime_type not in OCR_IMAGE_TYPES:
                        f.ocr_indexed = True
                    # A `.loft` of another source has no frames to read or
                    # scan; an unclassified or analysable one is the fetch's job.
                    loft_stays_open = (
                        f.mime_type == LOFT_MIME and f.loft_source != "other"
                    )
                    if (
                        not f.frame_ocr_indexed
                        and f.mime_type not in VIDEO_TYPES
                        and not loft_stays_open
                    ):
                        f.frame_ocr_read = True
                        f.frame_ocr_indexed = True
                    if (
                        not f.page_ocr_indexed
                        and f.mime_type != "application/pdf"
                    ):
                        f.page_ocr_indexed = True
                    if (
                        not f.frame_scan_indexed
                        and f.mime_type not in VIDEO_TYPES
                        and not loft_stays_open
                    ):
                        f.frame_scan_indexed = True
                    if (
                        not f.loft_candidates_done
                        and f.mime_type == LOFT_MIME
                        and f.loft_source == "other"
                    ):
                        f.loft_candidates_done = True

                # Snapshot what we need for queuing
                snapshot = [
                    (
                        f.file_id,
                        f.mime_type,
                        f.metadata_indexed,
                        f.clip_indexed,
                        f.clip_thumbnail_indexed,
                        f.whisper_indexed,
                        f.text_indexed,
                        f.tfidf_keywords_indexed,
                        f.ocr_indexed,
                        f.transcript_corrected,
                        f.picture_text_corrected,
                        f.file_id in pending_ids,
                        f.frame_ocr_read,
                        f.frame_ocr_indexed,
                        f.frame_ocr_rule,
                        f.page_ocr_indexed,
                        f.frame_scan_indexed,
                        f.loft_source,
                        f.loft_fetch_failures,
                        f.loft_candidates_done,
                    )
                    for f in incomplete
                ]

            # After the write commits: the flags these files gained are
            # the ones the drawer is waiting on.
            for file_drive, changed_ids in newly_done.items():
                emit_processing_updated(file_drive, changed_ids)

            return snapshot

        file_tasks = await asyncio.to_thread(_collect_incomplete)

        for (
            file_id, mime_type,
            meta_done, clip_done, thumb_done, whisper_done, text_done,
            tfidf_kw_done, ocr_done, transcript_corrected,
            picture_text_corrected, has_followup,
            frame_read, frame_done, frame_rule, page_done, frame_scan_done,
            loft_source, loft_failures, loft_candidates_done,
        ) in file_tasks:
            queued_any = False

            if not meta_done:
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.METADATA
                ))
                queued_any = True

            # CLIP queue runs ``index_clip`` which handles both the
            # scene route (clip_indexed) and the thumbnail route
            # (clip_thumbnail_indexed) in one job — re-enqueue if
            # *either* leg is incomplete.
            if not clip_done or not thumb_done:
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.CLIP
                ))
                queued_any = True

            if not whisper_done and not transcript_corrected:
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.WHISPER
                ))
                queued_any = True

            if not text_done:
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.TEXT_CONTENT, priority=-10
                ))
                queued_any = True

            # Backfill: file has transcript but no tfidf_keywords embedding.
            # New files get this automatically from _persist_transcript hook.
            if (
                not tfidf_kw_done
                and whisper_done
                and not transcript_corrected
                and not has_followup
            ):
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.TFIDF_KEYWORDS
                ))
                queued_any = True

            # OCR backlog waits behind fresh on_index work. A corrected
            # picture, and one whose search rows a rebuild item already
            # owns, are not read again.
            if (
                not ocr_done
                and not picture_text_corrected
                and not has_followup
                and settings.features.image_ocr == "on_index"
            ):
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.OCR, priority=-10
                ))
                queued_any = True

            # A video's frame text is read under on_index, but a rebuild-only
            # task (text already stored) runs under every mode. A read stored
            # under an older rule is read again while the mode picks it up.
            frame_outdated = (
                frame_read
                and frame_done
                and (frame_rule is None or int(frame_rule) < FRAME_OCR_RULE)
            )
            if mime_type in VIDEO_TYPES and (
                (
                    not frame_done
                    and (
                        frame_read
                        or settings.features.video_frame_ocr == "on_index"
                    )
                )
                or (
                    frame_outdated
                    and settings.features.video_frame_ocr == "on_index"
                )
            ):
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.FRAME_OCR, priority=-10
                ))
                queued_any = True

            if (
                mime_type == "application/pdf"
                and not page_done
                and settings.features.scanned_pdf_ocr == "on_index"
            ):
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.PAGE_OCR, priority=-10
                ))
                queued_any = True

            # The backfill of already indexed videos waits behind fresh work,
            # as frame OCR's does.
            if mime_type in VIDEO_TYPES and not frame_scan_done:
                await self._enqueue(IndexTask(
                    file_id=file_id, task_type=TaskType.FRAME_SCAN, priority=-10
                ))
                queued_any = True

            # A `.loft` is never scanned or read from its own path: the fetch
            # that downloads the referenced video runs both stages. A stored
            # read whose rows are missing is rebuilt without a download. A
            # capped `.loft` is only reopened again by a user request; the
            # sweep must not spend a download on it.
            if (
                mime_type == LOFT_MIME
                and loft_source != "other"
                and int(loft_failures or 0) < 3
            ):
                ocr_mode = settings.features.video_frame_ocr
                scan_wanted = not frame_scan_done
                ocr_wanted = (
                    not frame_read
                    and ocr_mode != "false"
                    and (ocr_mode == "on_index" or loft_media.is_ocr_requested(file_id))
                )
                any_open = not (frame_scan_done and frame_read and frame_done)
                candidates_wanted = not loft_candidates_done
                if (
                    scan_wanted
                    or ocr_wanted
                    or candidates_wanted
                    or (loft_source is None and any_open)
                ):
                    await self._enqueue(IndexTask(
                        file_id=file_id, task_type=TaskType.LOFT_MEDIA,
                        priority=-10,
                    ))
                    queued_any = True
                if loft_source in ("youtube", "web") and frame_read and not frame_done:
                    await self._enqueue(IndexTask(
                        file_id=file_id, task_type=TaskType.FRAME_OCR,
                        priority=-10,
                    ))
                    queued_any = True

            if queued_any:
                resumed += 1

        return resumed

    async def _queue_file_tasks(self, file_data: dict) -> None:
        """Queue appropriate indexing tasks for a file.

        Args:
            file_data: File data dict from Litloft DB.
        """
        file_id = file_data["id"]
        mime_type = file_data.get("mime_type", "")

        # Always queue metadata embedding
        await self._enqueue(IndexTask(
            file_id=file_id, task_type=TaskType.METADATA
        ))

        # Queue CLIP for images and videos
        if mime_type in IMAGE_TYPES or mime_type in VIDEO_TYPES:
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.CLIP
            ))

        # A new native video is scanned for its change frames at priority 0,
        # ahead of the backfill.
        if mime_type in VIDEO_TYPES:
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.FRAME_SCAN
            ))

        # A `.loft` is read and, if it has a video provider, fetched and run
        # through both frame stages by one task; the reference's own path is
        # never decoded.
        if mime_type == LOFT_MIME:
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.LOFT_MEDIA
            ))

        # Read the words in a picture on the same pass, like CLIP.
        if (
            mime_type in OCR_IMAGE_TYPES
            and settings.features.image_ocr == "on_index"
        ):
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.OCR
            ))

        # Read the words shown in a video, and on a scanned PDF page, on the
        # same pass. SPEC-ADDON-066 A2 / SPEC-ADDON-069 B2.
        if (
            mime_type in VIDEO_TYPES
            and settings.features.video_frame_ocr == "on_index"
        ):
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.FRAME_OCR
            ))
        if (
            mime_type == "application/pdf"
            and settings.features.scanned_pdf_ocr == "on_index"
        ):
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.PAGE_OCR
            ))

        # Vision-describe for images runs in parallel with CLIP — they
        # share no intermediate state. Worker-side ``_should_accept``
        # filters by mime/policy/stickiness; this just kicks the file
        # at the same point CLIP is enqueued.
        if (
            mime_type in IMAGE_TYPES
            and settings.features.vision_describe == "on_index"
        ):
            await self._enqueue_vision_describe(file_id)

        # Queue Whisper for audio/video (or VTT indexing for .loft)
        if mime_type in TRANSCRIBABLE_TYPES or mime_type == LOFT_MIME:
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.WHISPER
            ))

        # Queue text content extraction for documents
        if mime_type in TEXT_MIMES:
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.TEXT_CONTENT
            ))

    async def _enqueue(self, task: IndexTask, *, force: bool = False) -> None:
        """Add a task to the per-type priority queue.

        Skips if the same (file_id, task_type) is already queued or being
        processed — prevents reconcile() / _resume_incomplete() from
        accumulating duplicates across repeated webhook calls.

        Pass ``force=True`` (used by prioritize()) to bypass the dedup check
        so a file can be re-inserted at higher priority.

        Args:
            task: The indexing task to queue.
            force: If True, enqueue even if the file_id is already present.
        """
        queued = self._queued_by_type[task.task_type]
        processing = self._processing_by_type[task.task_type]
        if not force and (task.file_id in queued or task.file_id in processing):
            return
        queued.add(task.file_id)
        queue = self._queues[task.task_type]
        await queue.put((-task.priority, time.monotonic(), task))

    async def prioritize(self, file_id: str) -> bool:
        """Prioritize a specific file for immediate processing.

        Re-queues all pending tasks for the file with high priority.

        Args:
            file_id: The file to prioritize.

        Returns:
            True if the file was found and prioritized.
        """
        # Decide what to queue under the lock, then enqueue outside it:
        # _enqueue() awaits Queue.put(), and suspending while holding the
        # write lock deadlocks the event loop.
        def _collect_pending() -> list[IndexTask] | None:
            """None means "no such active file"; a list means what to queue."""
            pending: list[IndexTask] = []
            with get_search_db() as session:
                file = session.query(IndexedFile).filter_by(
                    file_id=file_id, active=True
                ).first()

                if file is None:
                    return None

                if not file.metadata_indexed:
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.METADATA,
                        priority=100,
                    ))
                if (
                    not file.clip_indexed
                    and file.mime_type in (IMAGE_TYPES | VIDEO_TYPES)
                ):
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.CLIP, priority=100
                    ))
                if not file.whisper_indexed and (
                    file.mime_type in TRANSCRIBABLE_TYPES
                    or file.mime_type == LOFT_MIME
                ):
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.WHISPER,
                        priority=100,
                    ))
                if not file.text_indexed:
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.TEXT_CONTENT,
                        priority=100,
                    ))
                if (
                    not file.ocr_indexed
                    and file.mime_type in OCR_IMAGE_TYPES
                    and settings.features.image_ocr != "false"
                ):
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.OCR, priority=100
                    ))
                frame_outdated = frame_read_is_outdated(
                    mime_type=file.mime_type,
                    frame_ocr_read=bool(file.frame_ocr_read),
                    frame_ocr_indexed=bool(file.frame_ocr_indexed),
                    frame_ocr_rule=file.frame_ocr_rule,
                    mode=settings.features.video_frame_ocr,
                )
                if (
                    (not file.frame_ocr_indexed or frame_outdated)
                    and file.mime_type in VIDEO_TYPES
                    and settings.features.video_frame_ocr != "false"
                ):
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.FRAME_OCR,
                        priority=100,
                    ))
                if (
                    not file.page_ocr_indexed
                    and file.mime_type == "application/pdf"
                    and settings.features.scanned_pdf_ocr != "false"
                ):
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.PAGE_OCR,
                        priority=100,
                    ))
                if (
                    not file.frame_scan_indexed
                    and file.mime_type in VIDEO_TYPES
                ):
                    pending.append(IndexTask(
                        file_id=file_id, task_type=TaskType.FRAME_SCAN,
                        priority=100,
                    ))
                if file.mime_type == LOFT_MIME and file.loft_source != "other":
                    rebuild_only = (
                        file.loft_source in ("youtube", "web")
                        and file.frame_ocr_read
                        and not file.frame_ocr_indexed
                    )
                    wants_candidates = (
                        file.loft_source in ("youtube", "web")
                        and not file.loft_candidates_done
                        and int(file.loft_fetch_failures or 0) < 3
                    )
                    if rebuild_only:
                        pending.append(IndexTask(
                            file_id=file_id, task_type=TaskType.FRAME_OCR,
                            priority=100,
                        ))
                    if wants_candidates or not rebuild_only:
                        pending.append(IndexTask(
                            file_id=file_id, task_type=TaskType.LOFT_MEDIA,
                            priority=100,
                        ))
            return pending

        # Off the loop: the row lookup is O(1), but taking the write lock
        # is not — a bulk writer holding it would otherwise stall every
        # endpoint while we wait.
        pending = await asyncio.to_thread(_collect_pending)
        if pending is None:
            return False

        # Queue with high priority (force=True allows re-inserting even if
        # already queued at normal priority — a duplicate entry is acceptable
        # here since index_* functions are idempotent on the *_indexed flag)
        for task in pending:
            await self._enqueue(task, force=True)

        return True

    # ------------------------------------------------------------------
    # Per-file × per-task reindex hooks
    # ------------------------------------------------------------------
    #
    # Spec ``2026-05-24-intelligence-reindex-controls.md`` §2.1. The
    # router-side handler validates the task name and flips the
    # ``*_indexed`` flag to ``False`` itself (so a single transaction
    # covers all tasks for the request); these helpers exist so the
    # handler can talk to the queue without poking the manager's
    # private state.

    # Spec-name → internal TaskType. The spec uses ``"text"`` for the
    # text-content task; the internal enum keeps ``TEXT_CONTENT`` for
    # parity with the existing worker / queue naming.
    _TASK_NAME_TO_TYPE: dict[str, TaskType] = {
        "metadata": TaskType.METADATA,
        "clip": TaskType.CLIP,
        "whisper": TaskType.WHISPER,
        "text": TaskType.TEXT_CONTENT,
        "ocr": TaskType.OCR,
        "frame_ocr": TaskType.FRAME_OCR,
        "page_ocr": TaskType.PAGE_OCR,
        "frame_scan": TaskType.FRAME_SCAN,
        "loft_media": TaskType.LOFT_MEDIA,
    }

    def is_queued(self, file_id: str, task: str) -> bool:
        """Return ``True`` if ``(file_id, task)`` is already in the queue.

        Used by ``POST /files/{id}/reindex`` to short-circuit with HTTP
        202 ``already_queued`` so connect-clicks from the failed-jobs
        modal don't pile up duplicate flag flips + enqueue entries.

        A `.loft`'s scan and OCR are stages of its fetch, so both answer
        from the ``loft_media`` queue (and ``frame_ocr`` also from a
        rebuild-only entry).
        """
        task_type = self._TASK_NAME_TO_TYPE.get(task)
        if task_type is None:
            return False
        loft_queued = file_id in self._queued_by_type[TaskType.LOFT_MEDIA]
        if task in ("frame_scan", "frame_ocr"):
            return loft_queued or file_id in self._queued_by_type[task_type]
        return file_id in self._queued_by_type[task_type]

    def is_processing(self, file_id: str, task: str) -> bool:
        """Return ``True`` if a worker is running ``(file_id, task)`` now."""
        task_type = self._TASK_NAME_TO_TYPE.get(task)
        if task_type is None:
            return False
        loft_running = file_id in self._processing_by_type[TaskType.LOFT_MEDIA]
        if task in ("frame_scan", "frame_ocr"):
            return loft_running or file_id in self._processing_by_type[task_type]
        return file_id in self._processing_by_type[task_type]

    async def raise_task_priority(self, file_id: str, task: str) -> None:
        """Re-queue one ``(file_id, task)`` at priority 100.

        A queued fetch may sit behind other files; a user request must run
        ahead of them, so its entry is replaced rather than duplicated.
        """
        task_type = self._TASK_NAME_TO_TYPE.get(task)
        if task_type is None:
            return
        queue = self._queues[task_type]
        kept: list[tuple[int, float, IndexTask]] = []
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item[2].file_id != file_id:
                kept.append(item)
        for item in kept:
            await queue.put(item)
        self._queued_by_type[task_type].discard(file_id)
        await self._enqueue(
            IndexTask(file_id=file_id, task_type=task_type, priority=100),
            force=True,
        )

    async def enqueue_task_for_file(self, file_id: str, task: str) -> None:
        """Enqueue a single ``(file_id, task)`` pair at high priority.

        The caller (``reindex_file`` handler) has already flipped the
        flag to ``False`` and verified the file lives in the caller's
        drive. We enqueue with ``priority=100`` so the user-initiated
        reindex is processed ahead of the regular background sweep.
        ``force=True`` lets us re-enqueue if a stale entry already
        exists; ``is_queued`` is the front-line guard against
        double-clicks.
        """
        task_type = self._TASK_NAME_TO_TYPE.get(task)
        if task_type is None:
            return
        await self._enqueue(
            IndexTask(file_id=file_id, task_type=task_type, priority=100),
            force=True,
        )

    async def requeue_after_whisper(self, file_id: str) -> None:
        """Re-enqueue summaries / auto_tags after WHISPER completion.

        Closes the race where METADATA-driven enqueue fires before
        TranscriptChunk rows exist: the LLM workers `insufficient_content`
        silent-return without writing a `file_summaries` / `suggested_tags`
        row, leaving the file stuck until the next intelligence restart
        sweep.

        Conditions match the existing `enqueue_unprocessed` sweep so
        user-deleted summaries / tags are not regenerated — only the
        silent-return trace is rescued.
        """
        def _what_is_missing() -> tuple[bool, bool, bool] | None:
            """None means "not indexed yet"; else (summary, tags, chapters)."""
            with get_search_db() as session:
                row = session.execute(
                    sql_text(
                        "SELECT metadata_indexed FROM indexed_files "
                        "WHERE file_id = :fid AND active = 1"
                    ),
                    {"fid": file_id},
                ).fetchone()
                if row is None or not row[0]:
                    return None

                no_summary = session.execute(
                    sql_text(
                        "SELECT 1 FROM file_summaries "
                        "WHERE file_id = :fid "
                        "AND COALESCE(short_summary, '') != '' LIMIT 1"
                    ),
                    {"fid": file_id},
                ).fetchone() is None
                no_tags = session.execute(
                    sql_text(
                        "SELECT 1 FROM suggested_tags "
                        "WHERE file_id = :fid LIMIT 1"
                    ),
                    {"fid": file_id},
                ).fetchone() is None
                no_chapters = False
                if (
                    self._chapter_suggestions_worker is not None
                    and settings.features.chapter_suggestions == "on_index"
                ):
                    no_chapters = session.execute(
                        sql_text(
                            "SELECT 1 FROM suggested_chapters "
                            "WHERE file_id = :fid LIMIT 1"
                        ),
                        {"fid": file_id},
                    ).fetchone() is None
            return no_summary, no_tags, no_chapters

        # Off the loop for the same reason as prioritize(): the queries
        # are cheap, but waiting on the write lock is not.
        missing = await asyncio.to_thread(_what_is_missing)
        if missing is None:
            return
        no_summary, no_tags, no_chapters = missing

        # SummariesWorker.enqueue gates per-layer (short/long vs detailed)
        # internally — hand it the file when either layer is on_index.
        summaries_on = (
            settings.features.summaries == "on_index"
            or settings.features.detailed_summaries == "on_index"
        )
        if (
            self._summaries_worker is not None
            and no_summary
            and summaries_on
        ):
            await self._summaries_worker.enqueue(file_id)

        if (
            self._auto_tags_worker is not None
            and no_tags
            and settings.features.auto_tags == "on_index"
        ):
            await self._auto_tags_worker.enqueue(file_id)

        if (
            self._chapter_suggestions_worker is not None
            and no_chapters
            and settings.features.chapter_suggestions == "on_index"
        ):
            await self._chapter_suggestions_worker.enqueue(file_id)

    # ``reindex_all`` permanently removed per spec
    # ``2026-05-24-intelligence-reindex-controls.md`` §1. The single
    # caller (``POST /queue/reindex``) was a global blast-radius bug
    # (hako WmAMUDZSsMHlutJFKsyAe). Per-file × per-task reindex lives
    # in ``app.routers.files.reindex_file`` which talks to
    # :meth:`is_queued` + :meth:`enqueue_task_for_file` below.

    async def handle_scan_complete(self, drive: str) -> None:
        """Handle scan-complete webhook from Litloft.

        Args:
            drive: The drive that was scanned.
        """
        from app.policy_client import is_feature_enabled

        if not await is_feature_enabled(drive, "index"):
            logger.info(
                "Skipping reconcile for drive %s (intelligence.index disabled)",
                drive,
            )
            return
        logger.info("Handling scan-complete for drive: %s", drive)
        await self.reconcile()

    async def handle_files_deleted(
        self, file_ids: list[str], delete_type: str
    ) -> None:
        """Handle file deletion webhook.

        Args:
            file_ids: List of deleted file IDs.
            delete_type: "soft_delete" or "hard_delete".
        """
        async with self._lifecycle_lock:
            if delete_type == "soft_delete":
                await asyncio.to_thread(
                    _set_files_active_bulk, set(file_ids), active=False
                )
            else:
                await asyncio.to_thread(_purge_files, file_ids)

    async def handle_files_restored(self, file_ids: list[str]) -> None:
        """Handle file restoration webhook.

        Args:
            file_ids: List of restored file IDs.
        """
        async with self._lifecycle_lock:
            await asyncio.to_thread(
                _set_files_active_bulk, set(file_ids), active=True
            )

    async def handle_files_purged(self, file_ids: list[str]) -> None:
        """Handle file purge webhook (permanent deletion).

        Args:
            file_ids: List of purged file IDs.
        """
        async with self._lifecycle_lock:
            await asyncio.to_thread(_purge_files, file_ids)

    async def handle_files_missing(self, file_ids: list[str]) -> None:
        """Handle files-missing webhook.

        Missing files are kept in the search index but marked inactive so
        they don't appear in search results. Embeddings, transcripts and
        CLIP vectors are preserved for fast reactivation on recovery.

        Args:
            file_ids: IDs of files that vanished from the Litloft filesystem.
        """
        async with self._lifecycle_lock:
            await asyncio.to_thread(
                _set_files_active_bulk, set(file_ids), active=False
            )

    async def handle_files_recovered(self, file_ids: list[str]) -> None:
        """Handle files-recovered webhook.

        Reactivates files that were previously marked missing.

        Args:
            file_ids: IDs of files that reappeared on the Litloft filesystem.
        """
        async with self._lifecycle_lock:
            await asyncio.to_thread(
                _set_files_active_bulk, set(file_ids), active=True
            )

    async def handle_files_moved(self, file_ids: list[str]) -> None:
        """Sync IndexedFile snapshot after rename / move / folder ops in core.

        Refreshes ``drive`` / ``file_path`` / ``filename`` / ``title`` and
        re-upserts the FTS5 row from Litloft DB. ``*_indexed`` flags and
        embeddings are preserved — file content is unchanged.

        Args:
            file_ids: IDs whose path / name changed in core.
        """
        if not file_ids:
            return

        from app.policy_client import is_feature_enabled

        litloft_meta = await asyncio.to_thread(
            _get_litloft_files_by_ids, file_ids
        )
        if not litloft_meta:
            return

        # Per-drive policy gate (fail open). Workers also re-check so this
        # is a worker-fast-path optimisation, not a security boundary.
        # Resolved *before* the write lock is taken: is_feature_enabled()
        # makes an HTTP round-trip to core, and suspending on it while
        # holding the lock deadlocks the event loop.
        indexing_drives: set[str] = set()
        for drive in {meta["drive"] for meta in litloft_meta.values()}:
            try:
                if await is_feature_enabled(drive, "index"):
                    indexing_drives.add(drive)
            except Exception:
                indexing_drives.add(drive)

        def _apply_moves() -> None:
            with get_search_db() as session:
                for file_id, meta in litloft_meta.items():
                    if meta["drive"] not in indexing_drives:
                        continue

                    indexed = (
                        session.query(IndexedFile)
                        .filter_by(file_id=file_id)
                        .first()
                    )
                    if indexed is None:
                        # Not indexed yet; reconcile() will pick it up as
                        # a new file when the drive's policy permits.
                        continue

                    abs_path = resolve_stored_path(resolve_file_path(
                        meta["drive"], meta["file_path"]
                    ))
                    if abs_path is None:
                        logger.warning(
                            "Cannot resolve path for %s after move (drive=%s)",
                            file_id, meta["drive"],
                        )
                        continue

                    title = meta.get("title") or ""
                    if indexed.filename != meta["filename"]:
                        mark_idf_terms_stale(session, file_id)
                    previous_drive = indexed.drive
                    indexed.drive = meta["drive"]
                    indexed.file_path = abs_path
                    indexed.filename = meta["filename"]
                    indexed.title = title
                    # file_type / mime_type drift can come from a core
                    # ``classify()`` rule update (e.g. .loft promoted from
                    # ``other`` to ``video``). Sync them here so reconcile's
                    # drift repair fixes the search-time file_type filter.
                    core_file_type = meta.get("file_type")
                    core_mime_type = meta.get("mime_type")
                    if core_file_type is not None:
                        indexed.file_type = core_file_type
                    if core_mime_type is not None:
                        if (
                            indexed.mime_type == LOFT_MIME
                            and core_mime_type != LOFT_MIME
                        ):
                            _reopen_empty_loft_stages(
                                session, indexed, file_id
                            )
                        indexed.mime_type = core_mime_type
                    # Core derives the thumbnail's own path from the file
                    # path, so a move invalidates it in exactly the same
                    # way it invalidates ``file_path``.
                    indexed.thumbnail_path = meta.get("thumbnail_path")

                    # FTS5 has no UNIQUE on file_id, so ``INSERT OR
                    # REPLACE`` would leave the old row alongside the new
                    # one. Delete first to keep the index single-rowed
                    # per file.
                    delete_fts_file(session, file_id)
                    upsert_fts_file(
                        session, file_id,
                        meta["filename"],
                        title,
                        indexed.description,
                        indexed.tags_text,
                    )

                    if indexed.drive != previous_drive:
                        session.flush()
                        if is_clip_drive_keyed(session):
                            # Not a join with vec_clip: vec0 answers that by scanning
                            # every row of the table, while an id is a point read.
                            frame_rows = session.execute(
                                sql_text(
                                    "SELECT id, embedding_type FROM embeddings "
                                    "WHERE file_id = :f AND vector_table = 'vec_clip'"
                                ),
                                {"f": file_id},
                            ).fetchall()
                            for embedding_id, embedding_type in frame_rows:
                                rekey_vector(
                                    session, "vec_clip", embedding_id, embedding_type,
                                )
                        if is_text_drive_keyed(session):
                            text_rows = session.execute(
                                sql_text(
                                    "SELECT id FROM embeddings "
                                    "WHERE file_id = :f AND vector_table = 'vec_text'"
                                ),
                                {"f": file_id},
                            ).fetchall()
                            for (embedding_id,) in text_rows:
                                stored = session.execute(
                                    sql_text(
                                        "SELECT embedding_type FROM vec_text "
                                        "WHERE embedding_id = :id"
                                    ),
                                    {"id": embedding_id},
                                ).fetchone()
                                if stored is None:
                                    continue
                                rekey_vector(
                                    session, "vec_text", embedding_id, stored[0],
                                )
                        if frames_moved(session):
                            stored_frames = session.execute(
                                sql_text(
                                    "SELECT id FROM embeddings "
                                    "WHERE file_id = :f AND vector_table = :t"
                                ),
                                {"f": file_id, "t": FRAME_TABLE},
                            ).fetchall()
                            for (embedding_id,) in stored_frames:
                                rekey_frame(session, embedding_id, indexed.drive)

        await asyncio.to_thread(_apply_moves)

        # A move can hand a file the first usable thumbnail path it has
        # ever had. Reconcile's sync cannot notice — the path it would
        # compare against was just written here — so the leg has to be
        # reopened at the point the path changes, and queued here too:
        # the next reconcile is an hour away by default.
        reopened = await asyncio.to_thread(
            reset_falsely_completed_clip_thumbnail, list(litloft_meta)
        )
        for file_id in reopened:
            await self._enqueue(IndexTask(
                file_id=file_id, task_type=TaskType.CLIP
            ))

    # --- Background workers ---

    async def _metadata_worker(self) -> None:
        """Process metadata embedding tasks in batches."""
        batch_size = settings.workers.metadata_batch_size

        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.METADATA, batch_size)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                self._processing_count += len(batch)
                file_ids = [t.file_id for t in batch]
                self._processing_by_type[TaskType.METADATA].extend(file_ids)

                try:
                    count = await asyncio.to_thread(
                        index_metadata_batch, file_ids
                    )
                    logger.info("Metadata batch indexed: %d/%d", count, len(batch))

                    # text_content is processed by `_text_content_worker`
                    # off the dedicated TEXT_CONTENT queue. The metadata
                    # worker no longer runs `index_text_content` inline so
                    # files whose metadata is already indexed (e.g. after
                    # an extractor change) still get re-extracted when the
                    # reconciliation worker requeues just the TEXT_CONTENT
                    # task.

                    # Queue auto-tagging for successfully indexed files (on_index mode only)
                    if (
                        self._auto_tags_worker is not None
                        and settings.features.auto_tags == "on_index"
                        and count > 0
                    ):
                        for file_id in file_ids:
                            await self._auto_tags_worker.enqueue(file_id)

                    # Queue summary generation for successfully indexed files.
                    # Triggered for on_index mode on either the short/long
                    # path or the detailed path — the worker decides which
                    # layer actually runs per file.
                    if (
                        self._summaries_worker is not None
                        and count > 0
                        and (
                            settings.features.summaries == "on_index"
                            or settings.features.detailed_summaries == "on_index"
                        )
                    ):
                        for file_id in file_ids:
                            await self._summaries_worker.enqueue(file_id)

                    # Queue retrieval-keywords generation for newly indexed
                    # files (on_index mode only). The worker enqueue gate
                    # rechecks per-drive policy and the unsupported
                    # context-type filter, so this fan-out is safe to call
                    # for every file_id without pre-filtering by type.
                    if (
                        self._retrieval_keywords_worker is not None
                        and count > 0
                        and settings.features.retrieval_keywords == "on_index"
                    ):
                        for file_id in file_ids:
                            await self._retrieval_keywords_worker.enqueue(file_id)

                except Exception as e:
                    logger.error("Metadata batch failed: %s", e)
                    # Re-queue failed batch so they're retried. Use force=True
                    # because the files are still in _processing_by_type at this
                    # point (finally runs after except) and would otherwise be
                    # silently dropped by the dedup check.
                    for task in batch:
                        await self._enqueue(task, force=True)
                finally:
                    self._processing_count -= len(batch)
                    for fid in file_ids:
                        try:
                            self._processing_by_type[TaskType.METADATA].remove(fid)
                        except ValueError:
                            pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Metadata worker error: %s", e)
                await asyncio.sleep(5)

    async def _text_content_worker(self) -> None:
        """Process TEXT_CONTENT extraction tasks one file at a time.

        Independent of the metadata worker so files whose metadata is
        already indexed can still be re-extracted (e.g. after switching
        the PDF extractor to PyMuPDF4LLM, the migration only resets
        ``text_indexed`` and the TEXT_CONTENT queue is the path through
        which the new extraction runs).

        ``index_text_content`` is idempotent and skips files whose
        ``text_indexed`` flag is already True, so concurrent enqueues
        are safe.
        """
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.TEXT_CONTENT, 1)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.TEXT_CONTENT].append(task.file_id)

                try:
                    await asyncio.to_thread(index_text_content, task.file_id)
                    if await asyncio.to_thread(
                        has_nonempty_page_ocr_text, task.file_id
                    ):
                        await self.requeue_after_whisper(task.file_id)
                except Exception as e:
                    logger.error(
                        "Text content indexing failed for %s: %s",
                        task.file_id, e,
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.TEXT_CONTENT].remove(task.file_id)
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Text content worker error: %s", e)
                await asyncio.sleep(5)

    async def _ocr_worker(self) -> None:
        """Read pictures one at a time, off the event loop."""
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.OCR, 1)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.OCR].append(task.file_id)

                try:
                    await asyncio.to_thread(index_ocr, task.file_id)
                except Exception as e:
                    logger.error(
                        "OCR indexing failed for %s: %s", task.file_id, e
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.OCR].remove(task.file_id)
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("OCR worker error: %s", e)
                await asyncio.sleep(5)

    async def _frame_ocr_worker(self) -> None:
        """Read video frames one video at a time, off the event loop."""
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.FRAME_OCR, 1)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.FRAME_OCR].append(task.file_id)

                try:
                    try:
                        is_reread = await asyncio.to_thread(
                            _is_outdated_frame_read, task.file_id
                        )
                    except Exception as e:
                        logger.warning(
                            "Frame OCR re-read lookup failed for %s: %s",
                            task.file_id, e,
                        )
                    else:
                        if is_reread:
                            self._reread_running.add(task.file_id)
                    await asyncio.to_thread(
                        index_frame_ocr, task.file_id, is_paused=self.is_paused
                    )
                except Exception as e:
                    logger.error(
                        "Frame OCR indexing failed for %s: %s", task.file_id, e
                    )
                finally:
                    self._reread_running.discard(task.file_id)
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.FRAME_OCR].remove(
                            task.file_id
                        )
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Frame OCR worker error: %s", e)
                await asyncio.sleep(5)

    async def _frame_scan_worker(self) -> None:
        """Scan one video's change frames at a time, off the event loop."""
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.FRAME_SCAN, 1)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.FRAME_SCAN].append(task.file_id)

                try:
                    scanned = await asyncio.to_thread(
                        index_frame_scan, task.file_id, is_paused=self.is_paused
                    )
                    if scanned:
                        await self._enqueue_video_visual_on_clip(task.file_id, after_scan=True)
                except Exception as e:
                    logger.error(
                        "Frame scan failed for %s: %s", task.file_id, e
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.FRAME_SCAN].remove(
                            task.file_id
                        )
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Frame scan worker error: %s", e)
                await asyncio.sleep(5)

    async def _loft_media_worker(self) -> None:
        """Fetch and process one `.loft` reference's video at a time."""
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.LOFT_MEDIA, 1)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                task = batch[0]
                # The backlog waits for native frame work; a new file or a
                # user request does not.
                if task.priority == -10 and await self._native_frame_busy():
                    await self._enqueue(task, force=True)
                    await asyncio.sleep(2)
                    continue
                # The pause and the backoff hold the backlog only.
                if task.priority == -10 and loft_media.backlog_held():
                    await self._defer_backlog(task)
                    await asyncio.sleep(2)
                    continue

                self._processing_count += 1
                self._processing_by_type[TaskType.LOFT_MEDIA].append(task.file_id)

                try:
                    result = await asyncio.to_thread(
                        loft_media.index_loft_media,
                        task.file_id,
                        is_paused=self.is_paused,
                    )
                    if result.scan_set or result.candidates_set:
                        await self._enqueue_video_visual_on_clip(
                            task.file_id, after_scan=True
                        )
                    if result.requeue:
                        await self._enqueue(IndexTask(
                            file_id=task.file_id,
                            task_type=TaskType.LOFT_MEDIA,
                            priority=100,
                        ), force=True)
                    elif result.retry_backlog:
                        await self._enqueue(IndexTask(
                            file_id=task.file_id,
                            task_type=TaskType.LOFT_MEDIA,
                            priority=-10,
                        ), force=True)
                except Exception as e:
                    logger.error(
                        "Loft media fetch failed for %s: %s", task.file_id, e
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.LOFT_MEDIA].remove(
                            task.file_id
                        )
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Loft media worker error: %s", e)
                await asyncio.sleep(5)

    async def _defer_backlog(self, task: IndexTask) -> None:
        """Put a held backlog task back at the head of the backlog.

        It was the head when taken, so a new tail timestamp would let the
        files queued behind it overtake it on every pause or backoff check.
        """
        self._queued_by_type[task.task_type].add(task.file_id)
        await self._queues[task.task_type].put(
            (-task.priority, float("-inf"), task),
        )

    async def _native_frame_busy(self) -> bool:
        """Whether native frame work other than a re-read is queued or running.

        A re-read of an outdated read runs alongside the backlog instead of
        holding it back.
        """
        if (
            self._queues[TaskType.FRAME_SCAN].qsize()
            or self._processing_by_type[TaskType.FRAME_SCAN]
        ):
            return True
        frame_ids = (
            set(self._queued_by_type[TaskType.FRAME_OCR])
            | set(self._processing_by_type[TaskType.FRAME_OCR])
        ) - self._reread_running
        if not frame_ids:
            return bool(self._queues[TaskType.FRAME_OCR].qsize())
        try:
            rereads = await asyncio.to_thread(_outdated_frame_ids, frame_ids)
        except Exception as exc:
            # A lookup that cannot tell a re-read from other frame work must
            # hold the fetch: letting it raise loses the task already taken
            # from the queue.
            logger.warning(
                "Frame OCR re-read lookup failed for the .loft gate: %s", exc,
            )
            return True
        return bool(frame_ids - rereads)

    async def _page_ocr_worker(self) -> None:
        """Read scanned PDF pages one PDF at a time, off the event loop."""
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.PAGE_OCR, 1)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.PAGE_OCR].append(task.file_id)

                try:
                    needs_text = await asyncio.to_thread(
                        index_page_ocr, task.file_id, is_paused=self.is_paused
                    )
                    if needs_text:
                        await self._enqueue(
                            IndexTask(
                                file_id=task.file_id,
                                task_type=TaskType.TEXT_CONTENT,
                                priority=0,
                            ),
                            force=True,
                        )
                except Exception as e:
                    logger.error(
                        "Page OCR indexing failed for %s: %s", task.file_id, e
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.PAGE_OCR].remove(
                            task.file_id
                        )
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Page OCR worker error: %s", e)
                await asyncio.sleep(5)

    async def _enqueue_vision_describe(self, file_id: str) -> None:
        """Hand the file to the VisionDescribeWorker (on_index hook).

        Looks up the worker singleton from ``app.dependencies`` lazily
        so this module stays importable before the lifespan has wired
        the global. Silently no-ops when the singleton is missing (early
        startup, partial test harness, feature disabled mid-run).
        """
        try:
            from app.dependencies import get_vision_worker

            worker = get_vision_worker()
        except Exception:
            return
        try:
            await worker.enqueue(file_id)
        except Exception as e:
            logger.warning(
                "vision_describe on_index enqueue failed for %s (%s)",
                file_id, type(e).__name__,
            )

    async def _enqueue_video_visual_on_clip(
        self, file_id: str, *, after_scan: bool = False
    ) -> None:
        """Hand the file to the VideoVisualWorker after scene CLIP or a frame scan.

        Mirrors ``_enqueue_vision_describe``. Only meaningful for
        ``on_index`` mode — manual requests go through the router
        directly. The worker's own ``enqueue`` re-checks eligibility
        (mime, policy, CLIP and scan readiness) and decides what an
        automatic request may replace, so this hook is safe to call
        unconditionally on every successful pass. ``after_scan`` is the
        scan's caller: it starts a run only for a file that has none.
        """
        if settings.features.video_visual_index != "on_index":
            return
        try:
            from app.dependencies import get_video_visual_worker

            worker = get_video_visual_worker()
        except Exception:
            return
        try:
            await worker.enqueue(file_id, requested_by="on_index", after_scan=after_scan)
        except Exception as e:
            logger.warning(
                "video_visual on_index enqueue failed for %s (%s)",
                file_id, type(e).__name__,
            )

    async def _clip_worker(self) -> None:
        """Process CLIP embedding tasks."""
        while True:
            try:
                await self._pause_event.wait()
                if blip.is_closed():
                    await asyncio.sleep(1)
                    continue
                batch = await self._collect_batch(TaskType.CLIP, 1)

                if not batch:
                    await asyncio.sleep(2)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.CLIP].append(task.file_id)

                try:
                    success = await index_clip(task.file_id)
                    if success:
                        logger.info("CLIP indexed: %s", task.file_id)
                        await self._enqueue_video_visual_on_clip(task.file_id)
                    else:
                        logger.warning(
                            "CLIP indexing failed for %s, will retry on next reconciliation",
                            task.file_id,
                        )
                except Exception as e:
                    logger.error(
                        "CLIP indexing failed for %s: %s, will retry on next reconciliation",
                        task.file_id, e,
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.CLIP].remove(task.file_id)
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("CLIP worker error: %s", e)
                await asyncio.sleep(5)

    async def _whisper_worker(self) -> None:
        """Process transcription tasks, one file per worker."""
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.WHISPER, 1)

                if not batch:
                    await asyncio.sleep(5)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.WHISPER].append(task.file_id)

                try:
                    async with self._whisper_semaphore:
                        success = await index_whisper(task.file_id)
                        if success:
                            logger.info("Whisper indexed: %s", task.file_id)
                            # Wake the LLM workers now that transcript
                            # chunks exist — METADATA-driven enqueue may
                            # have run before they were available. Must
                            # stay light: still inside whisper_semaphore
                            # to keep ordering simple, so this hook is
                            # restricted to a few SELECTs + a non-blocking
                            # queue put per worker.
                            await self.requeue_after_whisper(task.file_id)
                except Exception as e:
                    logger.error(
                        "Whisper indexing failed for %s: %s",
                        task.file_id, e,
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.WHISPER].remove(task.file_id)
                    except ValueError:
                        pass

            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Whisper worker error: %s", e)
                await asyncio.sleep(10)

    async def _tfidf_keywords_worker(self) -> None:
        """Process TF-IDF keyword embedding tasks."""
        while True:
            try:
                await self._pause_event.wait()
                batch = await self._collect_batch(TaskType.TFIDF_KEYWORDS, 1)

                if not batch:
                    await asyncio.sleep(5)
                    continue

                task = batch[0]
                self._processing_count += 1
                self._processing_by_type[TaskType.TFIDF_KEYWORDS].append(task.file_id)

                try:
                    success = await asyncio.to_thread(
                        index_tfidf_keywords_backfill, task.file_id
                    )
                    if success:
                        logger.info("TF-IDF keywords indexed: %s", task.file_id)
                except Exception as e:
                    logger.error(
                        "TF-IDF keyword indexing failed for %s: %s",
                        task.file_id, e,
                    )
                finally:
                    self._processing_count -= 1
                    try:
                        self._processing_by_type[TaskType.TFIDF_KEYWORDS].remove(task.file_id)
                    except ValueError:
                        pass

            except Exception as e:
                logger.error("TF-IDF keywords worker error: %s", e)
                await asyncio.sleep(5)

    async def _reconciliation_worker(self) -> None:
        """Reconcile index with Litloft DB now, then periodically."""
        interval = settings.indexing.reconciliation_interval

        while True:
            try:
                await self.reconcile()
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Reconciliation worker error: %s", e)
                await asyncio.sleep(60)

    async def _idle_unload_worker(self) -> None:
        """Periodically check if heavy models should be unloaded.

        Models used only during indexing (Whisper, BLIP) are unloaded
        after their configured idle timeout to free RAM. The text CLIP
        encoder stays loaded because the search query path uses it; the
        full SigLIP model is released after its own idle timeout.
        """
        while True:
            try:
                await asyncio.sleep(60)
                check_whisper_idle_unload()
                check_blip_idle_unload()
                aligner.check_idle_unload()
                check_clip_concepts_idle_unload()
                check_haas_idle_unload()
                check_ocr_idle_unload()
                check_clip_image_idle_unload()
            except asyncio.CancelledError:
                return
            except Exception as e:
                logger.error("Idle unload worker error: %s", e)

    async def _collect_batch(
        self, task_type: TaskType, max_size: int
    ) -> list[IndexTask]:
        """Collect tasks from the per-type queue.

        Args:
            task_type: The type of tasks to collect.
            max_size: Maximum batch size.

        Returns:
            List of collected tasks.
        """
        queue = self._queues[task_type]
        collected: list[IndexTask] = []

        queued = self._queued_by_type[task_type]
        processing = self._processing_by_type[task_type]
        while len(collected) < max_size:
            try:
                _, _, task = queue.get_nowait()
                queued.discard(task.file_id)
                if task.file_id in processing:
                    continue
                collected = [*collected, task]
            except asyncio.QueueEmpty:
                break

        return collected


# --- Startup cleanup ---


def _reopen_unclassified_lofts() -> int:
    """Reopen the frame stages of `.loft`s that were never fetched.

    A `.loft` with no loft source and nothing stored has no scan row or frame
    text to prove the stages already ran, so its closed flags are reopened
    for the next fetch. Idempotent.
    """
    from app.models import VideoFrameScan, VideoFrameText

    with get_search_db() as session:
        return (
            session.query(IndexedFile)
            .filter(
                IndexedFile.active.is_(True),
                IndexedFile.mime_type == LOFT_MIME,
                IndexedFile.loft_source.is_(None),
                ~IndexedFile.file_id.in_(
                    select(VideoFrameScan.file_id)
                ),
                ~IndexedFile.file_id.in_(
                    select(VideoFrameText.file_id)
                ),
            )
            .update(
                {
                    IndexedFile.frame_scan_indexed: False,
                    IndexedFile.frame_ocr_read: False,
                    IndexedFile.frame_ocr_indexed: False,
                },
                synchronize_session=False,
            )
        )


def reset_falsely_completed_clip() -> int:
    """Reset clip_indexed for files marked complete but missing vectors.

    Detects files where clip_indexed=True but no CLIP embeddings exist.
    This happens when a previous run failed mid-indexing but still
    marked the file as complete. Called once at startup.

    Images store ``embedding_type='clip_thumbnail'`` (one per file;
    spec ``2026-05-02-thumbnail-clip-default-shallow-search.md``) and
    videos store ``embedding_type='clip'`` (per scene frame), so a
    valid completion is "at least one row of either type exists".

    Returns:
        Number of files reset.
    """
    reset = 0
    clip_mimes = list(IMAGE_TYPES | VIDEO_TYPES)

    with get_search_db() as session:
        placeholders = ", ".join(f":m{i}" for i in range(len(clip_mimes)))
        params = {f"m{i}": m for i, m in enumerate(clip_mimes)}
        falsely_completed = session.execute(
            sql_text(
                "SELECT f.file_id FROM indexed_files f "
                "WHERE f.clip_indexed = 1 AND f.active = 1 "
                f"AND f.mime_type IN ({placeholders}) "
                "AND f.file_id NOT IN ("
                "  SELECT DISTINCT e.file_id FROM embeddings e "
                "  WHERE e.embedding_type IN ('clip', 'clip_thumbnail')"
                ")"
            ),
            params,
        ).fetchall()

        # Also fetch filename + path for operator-visible logging so stuck
        # files can be identified without diving into the DB directly.
        file_meta: dict[str, tuple[str, str]] = {}
        if falsely_completed:
            ids = [row[0] for row in falsely_completed]
            placeholders2 = ", ".join(f":fid{i}" for i in range(len(ids)))
            rows = session.execute(
                sql_text(
                    f"SELECT file_id, filename, file_path FROM indexed_files "
                    f"WHERE file_id IN ({placeholders2})"
                ),
                {f"fid{i}": fid for i, fid in enumerate(ids)},
            ).fetchall()
            file_meta = {row[0]: (row[1], row[2]) for row in rows}

        for (file_id,) in falsely_completed:
            filename, fpath = file_meta.get(file_id, ("?", "?"))
            logger.warning(
                "reset_falsely_completed_clip: resetting %s (%s, path=%s) "
                "— clip_indexed=True but no CLIP embeddings found; "
                "will retry on next reconcile",
                file_id, filename, fpath,
            )
            session.execute(
                sql_text(
                    "UPDATE indexed_files SET clip_indexed = 0 "
                    "WHERE file_id = :file_id"
                ),
                {"file_id": file_id},
            )
            reset += 1

    return reset


def _thumbnail_source_reachable(
    mime_type: str, file_path: str, thumbnail_path: str | None
) -> bool:
    """Whether the image this file's thumbnail leg would read exists.

    Separates "not rendered yet" from "tried and failed for good". The
    dispatcher closes the leg for both, so without this check a JPEG
    that is gone, or a path that escapes the mount root, is reopened on
    every startup, fails, and closes again forever.

    A file that is present but unreadable still churns once per restart.
    Telling that apart needs somewhere to record the attempt, and one
    wasted decode per restart is not worth a column.
    """
    if mime_type in IMAGE_TYPES:
        return os.path.exists(resolve_stored_path(file_path))
    if not thumbnail_path:
        return False
    try:
        return os.path.exists(_resolve_thumbnail_abspath(thumbnail_path))
    except ValueError:
        # Escapes the mount root — the dispatcher rejects it too.
        return False


def reset_falsely_completed_clip_thumbnail(
    file_ids: list[str] | None = None,
) -> list[str]:
    """Reopen the thumbnail leg for files that closed it without a vector.

    ``_index_clip_sync`` closes ``clip_thumbnail_indexed`` whenever the
    representative JPEG cannot be reached — the thumbnail had not been
    rendered yet, or ``data/thumbnails`` was not mounted — so the CLIP
    queue stops re-picking a file it cannot finish. Nothing reopens it
    once the JPEG does arrive, and ``reset_falsely_completed_clip``
    cannot: it accepts ``clip`` **or** ``clip_thumbnail`` as proof of
    completion, and a video's scene rows satisfy that while its
    thumbnail leg is still empty.

    Two gates keep the reset from looping, because a file reopened into
    work that cannot succeed is queued, fails, closes again, and comes
    back on the next restart. A row needs a projected path to stand a
    chance (images are exempt: they embed their own file), and the
    directory those paths resolve under has to be mounted at all — a
    stale ``docker-compose.override.yml`` leaves every video holding a
    perfectly good path to a directory the container cannot see.

    Args:
        file_ids: Restrict the check to these files. Used by the
            files-moved path, which knows exactly which rows it touched.

    Returns:
        The file IDs whose thumbnail leg was reopened. Callers that can
        queue work immediately should; otherwise the next reconcile
        picks them up.
    """
    image_mimes = list(IMAGE_TYPES)
    thumb_mimes = list(IMAGE_TYPES | VIDEO_TYPES | THUMBNAIL_FALLBACK_TYPES)
    if not thumbnails_dir().is_dir():
        # Only the image route can still work; everything else resolves
        # under the directory that is not there.
        thumb_mimes = image_mimes

    with get_search_db() as session:
        thumb_ph = ", ".join(f":t{i}" for i in range(len(thumb_mimes)))
        image_ph = ", ".join(f":i{i}" for i in range(len(image_mimes)))
        params = {f"t{i}": m for i, m in enumerate(thumb_mimes)}
        params.update({f"i{i}": m for i, m in enumerate(image_mimes)})

        only = ""
        if file_ids is not None:
            if not file_ids:
                return []
            only_ph = ", ".join(f":o{i}" for i in range(len(file_ids)))
            params.update({f"o{i}": fid for i, fid in enumerate(file_ids)})
            only = f"AND f.file_id IN ({only_ph}) "

        stranded = session.execute(
            sql_text(
                "SELECT f.file_id, f.filename, f.mime_type, f.file_path, "
                "       f.thumbnail_path "
                "FROM indexed_files f "
                "WHERE f.clip_thumbnail_indexed = 1 AND f.active = 1 "
                f"AND f.mime_type IN ({thumb_ph}) "
                f"{only}"
                f"AND (f.mime_type IN ({image_ph}) OR ("
                "  f.thumbnail_path IS NOT NULL AND f.thumbnail_path != ''"
                ")) "
                "AND f.file_id NOT IN ("
                "  SELECT DISTINCT e.file_id FROM embeddings e "
                "  WHERE e.embedding_type = 'clip_thumbnail'"
                ")"
            ),
            params,
        ).fetchall()

        stranded = [
            row for row in stranded
            if _thumbnail_source_reachable(row[2], row[3], row[4])
        ]

        for file_id, filename, *_ in stranded:
            logger.warning(
                "reset_falsely_completed_clip_thumbnail: reopening %s (%s) "
                "— clip_thumbnail_indexed=True but no thumbnail embedding "
                "found; will retry on next reconcile",
                file_id, filename,
            )
            session.execute(
                sql_text(
                    "UPDATE indexed_files SET clip_thumbnail_indexed = 0 "
                    "WHERE file_id = :file_id"
                ),
                {"file_id": file_id},
            )

    return [row[0] for row in stranded]


def cleanup_orphaned_embeddings() -> int:
    """Remove embeddings whose vectors are missing from vec tables.

    This handles the case where a crash occurred between writing the
    embedding record and inserting/committing the vector, or vice versa.
    Scan rows whose file is gone or inactive are removed here too: nothing
    else revisits a `video_frame_scans` row once its file has left.
    Called once at startup before the index manager starts.

    Returns:
        Number of orphaned records removed.
    """
    cleaned = 0

    with get_search_db() as session:
        # Find embedding records with no matching vector
        for vec_table_name in ("vec_text", "vec_clip", "vec_clip_change", FRAME_TABLE):
            table = validate_vector_table(vec_table_name)
            orphaned = session.execute(
                sql_text(
                    f"SELECT e.id FROM embeddings e "
                    f"WHERE e.vector_table = :table "
                    f"AND e.id NOT IN (SELECT embedding_id FROM {table})"
                ),
                {"table": table},
            ).fetchall()

            for (emb_id,) in orphaned:
                session.execute(
                    sql_text("DELETE FROM embeddings WHERE id = :id"),
                    {"id": emb_id},
                )
                cleaned += 1

        # Find orphaned vectors with no embedding record
        for vec_table_name in ("vec_text", "vec_clip", "vec_clip_change", FRAME_TABLE):
            table = validate_vector_table(vec_table_name)
            orphaned_vecs = session.execute(
                sql_text(
                    f"SELECT v.embedding_id FROM {table} v "
                    f"WHERE v.embedding_id NOT IN (SELECT id FROM embeddings)"
                ),
            ).fetchall()

            for (vec_id,) in orphaned_vecs:
                session.execute(
                    sql_text(
                        f"DELETE FROM {table} WHERE embedding_id = :id"
                    ),
                    {"id": vec_id},
                )
                cleaned += 1

        # A scan row belongs to an active file and to nothing else.
        cleaned += session.execute(
            sql_text(
                "DELETE FROM video_frame_scans WHERE file_id NOT IN "
                "(SELECT file_id FROM indexed_files WHERE active = 1)"
            )
        ).rowcount

    return cleaned


# --- Helper functions for Litloft DB interaction ---


def repair_unkeyed_vec_rows() -> dict[str, int]:
    """Re-key vec rows stored without a partition value. Called once at startup."""
    repaired = repair_unkeyed_rows(get_search_engine())
    repaired["rekeyed"] += repair_frame_drives(get_search_engine())
    return repaired


def _get_litloft_files_by_ids(file_ids: list[str]) -> dict[str, dict]:
    """Look up core file metadata for the given ids.

    Returns ``{file_id: {drive, file_path, filename, title}}``. Missing
    ids (e.g. purged before the webhook arrived) are silently dropped —
    the caller treats absence as "no-op for this id".
    """
    if not file_ids:
        return {}

    from sqlalchemy import bindparam

    with get_litloft_db() as session:
        # ``thumbnail_path`` was added to core's File model long ago, but
        # some test fixtures still create a slimmer ``files`` table. Probe
        # via PRAGMA so the addon stays compatible with both.
        has_thumbnail_path = any(
            row[1] == "thumbnail_path"
            for row in session.execute(sql_text("PRAGMA table_info(files)")).fetchall()
        )

        thumb_select = "thumbnail_path" if has_thumbnail_path else "NULL AS thumbnail_path"
        rows = session.execute(
            sql_text(
                f"SELECT id, drive, file_path, filename, title, {thumb_select}, "
                "file_type, mime_type "
                "FROM files WHERE id IN :ids"
            ).bindparams(bindparam("ids", expanding=True)),
            {"ids": list(file_ids)},
        ).fetchall()

        return {
            row[0]: {
                "drive": row[1],
                "file_path": row[2],
                "filename": row[3],
                "title": row[4],
                "thumbnail_path": row[5],
                "file_type": row[6],
                "mime_type": row[7],
            }
            for row in rows
        }


def _get_litloft_files() -> list[dict]:
    """Get all files from Litloft DB.

    Returns a list of file dicts including the ``missing_since`` column
    so reconcile can distinguish active / missing / trashed states. The
    column is read via PRAGMA check so older Litloft DBs without it
    still work.
    """
    with get_litloft_db() as session:
        cols = {
            row[1]
            for row in session.execute(sql_text("PRAGMA table_info(files)")).fetchall()
        }
        missing_since_select = (
            "missing_since" if "missing_since" in cols else "NULL AS missing_since"
        )
        # Same defensive PRAGMA pattern as ``missing_since``: keeps slim
        # test fixtures (and any pre-thumbnail core schema) working.
        thumb_select = (
            "thumbnail_path" if "thumbnail_path" in cols else "NULL AS thumbnail_path"
        )
        query = (
            "SELECT id, filename, title, description, drive, folder_path, "
            "file_path, file_size, file_type, mime_type, duration, deleted_at, "
            f"{missing_since_select}, {thumb_select} FROM files"
        )

        rows = session.execute(sql_text(query)).fetchall()

        return [
            {
                "id": row[0],
                "filename": row[1],
                "title": row[2],
                "description": row[3],
                "drive": row[4],
                "folder_path": row[5],
                "file_path": row[6],
                "file_size": row[7],
                "file_type": row[8],
                "mime_type": row[9],
                "duration": row[10],
                "deleted_at": row[11],
                "missing_since": row[12],
                "thumbnail_path": row[13],
            }
            for row in rows
        ]


def _get_file_tags(file_id: str) -> str:
    """Get tags for a file from Litloft DB.

    Args:
        file_id: The file ID.

    Returns:
        Space-separated tag names.
    """
    try:
        with get_litloft_db() as session:
            rows = session.execute(
                sql_text(
                    "SELECT t.name FROM tags t "
                    "JOIN file_tags ft ON t.id = ft.tag_id "
                    "WHERE ft.file_id = :file_id"
                ),
                {"file_id": file_id},
            ).fetchall()

            return " ".join(row[0] for row in rows)
    except Exception:
        return ""


def _set_files_active_bulk(file_ids: set[str], *, active: bool) -> int:
    """Flip ``active`` on many indexed files in as few statements as possible.

    Chunked to stay under SQLite's bound-parameter limit.

    Returns:
        Number of rows updated.
    """
    if not file_ids:
        return 0

    ids = list(file_ids)
    chunk_size = 500
    updated = 0
    with get_search_db() as session:
        for start in range(0, len(ids), chunk_size):
            updated += (
                session.query(IndexedFile)
                .filter(IndexedFile.file_id.in_(ids[start:start + chunk_size]))
                .update({IndexedFile.active: active}, synchronize_session=False)
            )
    return updated


def _get_indexed_metadata() -> dict[str, dict]:
    """Get the snapshot fields used by reconcile drift detection.

    Returns drive / file_path / filename / file_type / mime_type per
    IndexedFile so reconcile can repair both path-class drift
    (rename / move missed by webhook) and classification drift
    (core's ``classify()`` rule changed — e.g. a vendor wrapper mime
    promoted from ``other`` to ``video``). ``active`` rides along so
    reconcile can write only the rows whose flag actually changed.

    Doubles as reconcile's "which files are indexed" lookup: the key
    set is exactly that.
    """
    with get_search_db_read() as session:
        rows = session.query(
            IndexedFile.file_id,
            IndexedFile.drive,
            IndexedFile.file_path,
            IndexedFile.filename,
            IndexedFile.file_type,
            IndexedFile.mime_type,
            IndexedFile.active,
            IndexedFile.thumbnail_path,
        ).all()
        return {
            row[0]: {
                "drive": row[1],
                "file_path": row[2],
                "filename": row[3],
                "file_type": row[4],
                "mime_type": row[5],
                "active": row[6],
                "thumbnail_path": row[7],
            }
            for row in rows
        }


def _sync_thumbnail_paths(
    litloft_by_id: dict[str, dict], indexed_meta: dict[str, dict]
) -> int:
    """Copy core's ``thumbnail_path`` onto rows whose copy is stale.

    A file indexed before core rendered its thumbnail is stored with no
    path, and nothing ever revisits that: reconcile's drift check
    compares path, name and classification, none of which changed. The
    thumbnail CLIP route then has nothing to open, so the whole visual
    leg of similar-files stays empty for the file's lifetime.

    Deliberately not folded into the drift check. Drift means "a webhook
    was missed" and logs a warning saying so; a thumbnail that simply
    did not exist yet at index time is the ordinary order of events.

    Returns:
        Number of rows updated.
    """
    stale = {
        file_id: core.get("thumbnail_path")
        for file_id, core in litloft_by_id.items()
        if file_id in indexed_meta
        and core.get("thumbnail_path") != indexed_meta[file_id].get("thumbnail_path")
    }
    if not stale:
        return 0

    with get_search_db() as session:
        for file_id, thumbnail_path in stale.items():
            session.execute(
                sql_text(
                    "UPDATE indexed_files SET thumbnail_path = :tp "
                    "WHERE file_id = :file_id"
                ),
                {"tp": thumbnail_path, "file_id": file_id},
            )

    return len(stale)


def _set_file_active(file_id: str, *, active: bool) -> None:
    """Set the active flag for an indexed file.

    Args:
        file_id: The file ID.
        active: Whether the file should be active.
    """
    with get_search_db() as session:
        file = session.query(IndexedFile).filter_by(file_id=file_id).first()
        if file is not None:
            file.active = active


def _purge_files(file_ids: list[str]) -> int:
    """Purge many files, one transaction each.

    Purging touches vec0 tables, FTS mirrors and several satellite
    tables per file, so it stays per-file rather than becoming one
    giant statement. Callers run it off the event loop.

    Returns:
        Number of files purged.
    """
    for file_id in file_ids:
        _purge_file(file_id)
    return len(file_ids)


def _purge_file(file_id: str) -> None:
    """Permanently remove a file and all its data from the search index.

    Deletes embeddings, transcript chunks, vector entries, FTS rows,
    LLM-generated artifacts (suggested tags and summaries), and the
    indexed file record.

    Args:
        file_id: The file ID to purge.
    """
    with get_search_db() as session:
        # Delete vector entries
        embeddings = session.query(Embedding).filter_by(file_id=file_id).all()

        if embeddings:
            for emb in embeddings:
                table_raw = emb.vector_table or ""
                # Tolerate non-canonical vector_table values (e.g. the
                # short "text"/"clip" form used by vision_description
                # embeddings in some test fixtures). validate_vector_table
                # would otherwise raise and abort the whole purge.
                if table_raw in ("vec_text", "vec_clip", "vec_clip_change", FRAME_TABLE):
                    table = validate_vector_table(table_raw)
                    session.execute(
                        sql_text(
                            f"DELETE FROM {table} WHERE embedding_id = :id"
                        ),
                        {"id": emb.id},
                    )

            for emb in embeddings:
                session.delete(emb)

        # Delete transcript chunks and word-level rows
        session.query(TranscriptChunk).filter_by(file_id=file_id).delete()
        session.query(TranscriptWord).filter_by(file_id=file_id).delete()
        session.query(KeptOriginal).filter_by(file_id=file_id).delete()
        session.query(PictureText).filter_by(file_id=file_id).delete()
        session.query(PictureLines).filter_by(file_id=file_id).delete()
        session.query(FollowupItem).filter_by(file_id=file_id).delete()

        # Remove from FTS5 indexes
        delete_fts_file(session, file_id)
        delete_fts_transcripts(session, file_id)
        delete_fts_text_content(session, file_id)

        # Delete LLM-generated artifacts. These rows outlive embeddings
        # today (no foreign key) so they must be cleaned explicitly —
        # otherwise synthesized content from deleted files survives in DB.
        session.execute(
            sql_text("DELETE FROM suggested_tags WHERE file_id = :fid"),
            {"fid": file_id},
        )
        has_rejected_tags = session.execute(
            sql_text(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='rejected_tags'"
            )
        ).fetchone()
        if has_rejected_tags is not None:
            session.execute(
                sql_text("DELETE FROM rejected_tags WHERE file_id = :fid"),
                {"fid": file_id},
            )
        session.execute(
            sql_text("DELETE FROM suggested_chapters WHERE file_id = :fid"),
            {"fid": file_id},
        )
        session.execute(
            sql_text("DELETE FROM file_summaries WHERE file_id = :fid"),
            {"fid": file_id},
        )
        # retrieval_keywords + its FTS mirror. Older DBs that pre-date
        # Phase 1 of the SIRA retrieval_keywords spec may not have the
        # tables yet — probe sqlite_master before deleting so a missing
        # table doesn't abort the whole purge. Once every install has
        # been started on the current migration, this probe becomes
        # noise and can be removed.
        has_retrieval_kw = session.execute(
            sql_text(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='retrieval_keywords'"
            )
        ).fetchone()
        if has_retrieval_kw is not None:
            from app.database import delete_retrieval_keywords
            delete_retrieval_keywords(session, file_id)
        # detailed_summary_citations: linked 1:N to file_summaries via
        # file_id, so we drop them when the file leaves the index. The
        # table may not exist on very old DBs or in narrow unit-test
        # harnesses that skip its creation — probe sqlite_master first
        # so a missing table doesn't abort the whole purge.
        has_citations = session.execute(
            sql_text(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='detailed_summary_citations'"
            )
        ).fetchone()
        if has_citations is not None:
            session.execute(
                sql_text(
                    "DELETE FROM detailed_summary_citations "
                    "WHERE file_id = :fid"
                ),
                {"fid": file_id},
            )

        # file_insights: cross-DB reference to core File.id with no FK,
        # same pattern as file_summaries. Probe the table first — older
        # DBs / narrow test harnesses may not have it.
        has_insights = session.execute(
            sql_text(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='file_insights'"
            )
        ).fetchone()
        if has_insights is not None:
            session.execute(
                sql_text(
                    "DELETE FROM file_insights WHERE file_id = :fid"
                ),
                {"fid": file_id},
            )

        # The OCR stores and the frame scan's per-second row. Probe the
        # tables so an old DB keeps purging while it upgrades.
        for table in (
            "video_frame_texts", "video_frame_lines", "pdf_page_ocr_texts",
            "video_frame_scans",
        ):
            present = session.execute(
                sql_text(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type='table' AND name=:t"
                ),
                {"t": table},
            ).fetchone()
            if present is not None:
                session.execute(
                    sql_text(f"DELETE FROM {table} WHERE file_id = :fid"),
                    {"fid": file_id},
                )

        # Delete indexed file record
        session.query(IndexedFile).filter_by(file_id=file_id).delete()

    # Drop the on-disk CLIP frame thumbnail cache. Done outside the DB
    # session so a filesystem hiccup doesn't roll back the index purge.
    try:
        from app.frame_cache import purge_frame_cache

        purge_frame_cache(file_id)
    except Exception as exc:  # noqa: BLE001 — best-effort cache cleanup
        logger.warning(
            "purge_file: frame cache cleanup failed for %s (%s)",
            file_id, exc,
        )
