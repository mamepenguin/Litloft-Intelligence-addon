"""Video Visual Index worker: durable run/scene pipeline.

Turns a native video into a seekable visual index: a small set of
representative frames, each carrying a timestamp, a short description
label for navigation, legible on-screen text, and an optional transcript
excerpt. Owned entirely by the intelligence addon — no core table, no
Internal API endpoint (design doc "Video Visual Index", 2026-08-13).

Durability model (design doc §9): ``video_visual_runs`` /
``video_visual_scenes`` rows are the source of truth. The in-memory
``asyncio.Event`` wake signal is only a hint to check the DB sooner;
losing it (container restart) is harmless because :func:`recover_on_startup`
resets stale ``running`` rows back to a resumable state and the worker
loop re-polls on a short timer regardless.

Non-goals (see design doc §16): every frame / every CLIP candidate sent
to Vision, `.loft` / remote frame extraction, multi-frame contact
sheets, a new core entity, automatic tag/chapter/note writes, default
search inclusion, a whole-video summary, manual scene editing, seek-bar
markers, library-wide auto-processing before the pilot review.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import and_, or_, text as sql_text
from sqlalchemy.exc import OperationalError

import app.config as config
from app import llm_routing
from app.addon_events import post_addon_event
from app.vec_partition import insert_vector_sql, is_text_drive_keyed
from app.config import is_video_visual_index_available, settings
from app.database import get_search_db, get_search_db_read
from app.frame_cache import ensure_frame_cached, frame_cache_path
from app.llm import (
    FAILURE_IMAGE_REJECTED,
    FAILURE_MODEL_MISSING,
    FAILURE_REQUEST_FAILED,
    FAILURE_TOKEN_BUDGET,
    FAILURE_VISION_UNSUPPORTED,
    JsonGeneration,
)
from app.llm_routing import Defer, Resolved
from app.models import Embedding, IndexedFile, TranscriptChunk, VideoVisualRun, VideoVisualScene
from app.output_language import configured_language_requirement
from app.policy_client import is_file_feature_enabled
from app.prompt_loader import render
from app.workers.clip import VIDEO_TYPES
from app.workers.whisper import LOFT_MIME
from app.workers.video_visual_selection import (
    compute_candidate_fingerprint,
    load_selection_inputs,
    select_scenes,
    selection_pool,
)

logger = logging.getLogger(__name__)

# Bumped when the selection or the scene contract changes the run's output.
# An automatic request replaces a run of this version whose candidate pool
# changed, and leaves an older run for the user's Regenerate.
PIPELINE_VERSION = 3

# Size caps applied at validation/write time (design doc §5.2, §7.1).
# External model output never reaches the DB unbounded.
MAX_SCENE_LABEL_CHARS = 80
MAX_VISIBLE_TEXT_CHARS = 800
MAX_ERROR_MESSAGE_CHARS = 500

ALLOWED_SCENE_TYPES = frozenset(
    {"slide", "screen", "person", "demonstration", "environment", "object", "action", "other"}
)

# Transcript excerpt selection (design doc §7 step 4).
TRANSCRIPT_WINDOW_SECONDS = 15.0
TRANSCRIPT_EXCERPT_MAX_CHARS = 1200

_READY_EVENTS = {
    "succeeded": "intelligence.video_visual.succeeded",
    "partial": "intelligence.video_visual.partial",
    "failed": "intelligence.video_visual.failed",
}

# Scene ``error_class`` for each vision failure the transport can name.
# ``vision_unsupported`` is absent on purpose: it ends the run rather
# than the scene, so it never reaches ``_fail_scene``.
_SCENE_ERROR_CLASSES = {
    FAILURE_IMAGE_REJECTED: "ImageRejected",
    FAILURE_TOKEN_BUDGET: "TokenBudget",
    FAILURE_REQUEST_FAILED: "RequestFailed",
}

# Outcomes that describe the model rather than the frame, so the run
# stops instead of paying two requests per scene to learn the same
# thing again. The value is the run's ``error_class``; only
# "Unsupported" is what ``_should_accept`` treats as sticky.
_RUN_ENDING_OUTCOMES = {
    "unsupported": "Unsupported",
    "model_missing": "ModelMissing",
}


# ---------------------------------------------------------------------------
# Scene prompt
# ---------------------------------------------------------------------------


def _build_scene_system_prompt(output_language: str | None) -> str:
    return render(
        "video_visual_scene/system.jinja2",
        language_requirement=configured_language_requirement(
            output_language,
            auto_requirement=(
                "Use the language indicated by the filename and nearby transcript "
                "context, defaulting to English."
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Candidate loading
# ---------------------------------------------------------------------------


def _candidate_fingerprint(file_id: str) -> str:
    """Fingerprint the file's current pool: scene candidates and change frames.

    The pool is what the selection chooses from, so a change frame added or
    replaced by a scan makes an existing run stale too.
    """
    inputs = load_selection_inputs(file_id)
    return compute_candidate_fingerprint(list(selection_pool(inputs)))


def _clip_candidates_exist(file_id: str) -> bool:
    with get_search_db_read() as session:
        return (
            session.query(Embedding.id)
            .filter(Embedding.file_id == file_id, Embedding.embedding_type == "clip")
            .first()
            is not None
        )


#: Fetch failures after which a `.loft` is not offered to the Visual Index.
FETCH_FAILURE_CAP = 3


def is_visual_index_file(mime_type: str | None, loft_source: str | None,
                         failures: int | None) -> bool:
    """Whether a stored file may have a Visual Index.

    Native videos always may; a `.loft` only when its fetch classified it as
    an analysable source and has not given it up for good.
    """
    if mime_type in VIDEO_TYPES:
        return True
    return (
        mime_type == LOFT_MIME
        and loft_source in ("youtube", "web")
        and int(failures or 0) < FETCH_FAILURE_CAP
    )


def _frame_source_row(file_id: str) -> tuple[str, str | None, str, int] | None:
    with get_search_db_read() as session:
        row = (
            session.query(IndexedFile)
            .filter(IndexedFile.file_id == file_id, IndexedFile.active.is_(True))
            .first()
        )
        if row is None:
            return None
        return (
            row.mime_type, row.loft_source, row.drive,
            int(row.loft_fetch_failures or 0),
        )


def _read_or_extract_frame(
    file_id: str,
    start_time: float,
    file_path: str,
) -> bytes:
    """Load one frame without exposing synchronous I/O to the event loop.

    A `.loft` has no video of its own: its scene frame is the kept ``small``
    picture when the fetch left one, and otherwise a `small` frame read from
    the reference's stream through the lookup it already does. Neither path
    ever decodes the reference's own file.
    """
    row = _frame_source_row(file_id)
    if row is not None and row[0] == LOFT_MIME:
        if row[1] not in ("youtube", "web"):
            raise RuntimeError("no frame source")
        cache_path = frame_cache_path(file_id, start_time)
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return cache_path.read_bytes()
        from app.youtube_source import ensure_youtube_frame, is_frame_source, read_loft

        source = read_loft(file_path, row[2])
        if source is None or not is_frame_source(
            source.provider, row[1], row[3],
        ):
            raise RuntimeError("no frame source")
        ensure_youtube_frame(file_id, source.url, cache_path, start_time, "small")
        return cache_path.read_bytes()

    cache_path = ensure_frame_cached(file_id, start_time, file_path)
    return cache_path.read_bytes()


async def _load_frame_bytes(
    file_id: str,
    start_time: float,
    file_path: str,
) -> bytes:
    return await asyncio.to_thread(
        _read_or_extract_frame,
        file_id,
        start_time,
        file_path,
    )


# ---------------------------------------------------------------------------
# Transcript excerpt (mechanical, never model-generated — design doc §7.1)
# ---------------------------------------------------------------------------


def _select_transcript_excerpt(file_id: str, start_time: float, end_time: float | None) -> str:
    if end_time is not None and end_time > start_time:
        lo, hi = start_time, end_time
    else:
        lo = max(0.0, start_time - TRANSCRIPT_WINDOW_SECONDS / 2)
        hi = start_time + TRANSCRIPT_WINDOW_SECONDS / 2
    with get_search_db_read() as session:
        chunks = (
            session.query(TranscriptChunk)
            .filter(
                TranscriptChunk.file_id == file_id,
                TranscriptChunk.timestamp_start < hi,
                TranscriptChunk.timestamp_end > lo,
            )
            .order_by(TranscriptChunk.timestamp_start)
            .all()
        )
    text = " ".join(c.text.strip() for c in chunks if c.text and c.text.strip())
    return text[:TRANSCRIPT_EXCERPT_MAX_CHARS]


# ---------------------------------------------------------------------------
# Structured-output validation
# ---------------------------------------------------------------------------


def _validate_scene_output(raw: object) -> dict | None:
    """Normalise + bound-check the model's structured output (§7.1).

    Returns ``None`` when ``raw`` is not a usable scene object — the
    caller treats that as "malformed" and drives the repair-retry /
    scene-failure path. ``scene_label`` is required (non-blank);
    ``visible_text`` and ``scene_type`` are optional and omitted rather
    than guessed when uncertain.
    """
    if not isinstance(raw, dict):
        return None
    label = raw.get("scene_label")
    if not isinstance(label, str) or not label.strip():
        return None
    visible_text_raw = raw.get("visible_text")
    visible_text = visible_text_raw.strip() if isinstance(visible_text_raw, str) else ""
    scene_type = raw.get("scene_type")
    if scene_type not in ALLOWED_SCENE_TYPES:
        scene_type = None
    return {
        "scene_label": label.strip()[:MAX_SCENE_LABEL_CHARS],
        "visible_text": visible_text[:MAX_VISIBLE_TEXT_CHARS],
        "scene_type": scene_type,
    }


# ---------------------------------------------------------------------------
# Scene text embedding (embedding_type="video_visual_scene", vec_text)
# ---------------------------------------------------------------------------


def _scene_embedding_id(scene_id: int) -> str:
    return f"vvs_{scene_id}_{uuid.uuid4().hex[:8]}"


def _embed_scene(
    file_id: str,
    scene_id: int,
    scene_label: str,
    visible_text: str,
    start_time: float,
    end_time: float | None,
) -> None:
    """Embed the scene's text and register a ``video_visual_scene`` row.

    Excluded from default search/RAG at read time (design doc §8); the
    write side has no special-casing beyond the ``embedding_type`` tag.
    """
    combined = " ".join(p for p in (scene_label, visible_text) if p).strip()
    if not combined:
        return
    try:
        from app.workers.embedder import embed_passages
    except Exception as e:
        logger.warning("video_visual: embedder unavailable (%s)", e)
        return
    try:
        vectors = embed_passages([combined])
    except Exception as e:
        logger.warning("video_visual: embed_passages failed (%s)", type(e).__name__)
        return
    if vectors is None or len(vectors) == 0:
        return
    vec = vectors[0]
    embedding_id = _scene_embedding_id(scene_id)
    with get_search_db() as session:
        session.add(
            Embedding(
                id=embedding_id,
                file_id=file_id,
                embedding_type="video_visual_scene",
                timestamp_start=start_time,
                timestamp_end=end_time,
                content_preview=combined[:200],
                vector_table="vec_text",
            )
        )
        session.flush()
        try:
            session.execute(
                sql_text(insert_vector_sql(
                    "vec_text", drive_key=is_text_drive_keyed(session),
                )),
                {"id": embedding_id, "type": "video_visual_scene", "vec": vec.tobytes()},
            )
        except Exception as e:
            logger.warning("video_visual: vec_text insert failed (%s)", type(e).__name__)


def _purge_scene_embeddings(session, scene_ids: list[int]) -> None:
    """Delete ``video_visual_scene`` embeddings tied to ``scene_ids``.

    Used when superseding a run (§5.3) so a superseded run's stale
    vectors don't linger alongside the new active run's for the same
    file. Matches by the ``vvs_{scene_id}_`` embedding-id prefix (the
    only linkage available — ``Embedding`` has no ``scene_id`` column).
    """
    for sid in scene_ids:
        rows = (
            session.query(Embedding)
            .filter(
                Embedding.embedding_type == "video_visual_scene",
                Embedding.id.like(f"vvs_{sid}_%"),
            )
            .all()
        )
        for emb in rows:
            table = emb.vector_table or ""
            if table.startswith("vec_"):
                try:
                    session.execute(
                        sql_text(f"DELETE FROM {table} WHERE embedding_id = :id"),
                        {"id": emb.id},
                    )
                except OperationalError as e:
                    # Missing vec table (narrow test harness) — log and
                    # keep deleting the metadata row below.
                    logger.warning(
                        "video_visual: vec delete failed for %s (%s)",
                        table, type(e).__name__,
                    )
            session.delete(emb)


# ---------------------------------------------------------------------------
# WebSocket / core events
# ---------------------------------------------------------------------------


async def emit_video_visual_event(event: str, data: dict) -> None:
    """Best-effort, drive-scoped completion event through the core WS bridge.

    Mirrors ``app.workers.chapter_suggestions.emit_chapter_suggestions_event``.
    """
    if not await post_addon_event(event, data):
        logger.warning("video_visual: could not emit event %s", event)


# ---------------------------------------------------------------------------
# Startup recovery (design doc §9)
# ---------------------------------------------------------------------------


def recover_on_startup() -> dict[str, int]:
    """Reset orphaned ``running`` rows left by a container restart.

    Stale ``running`` scenes return to ``pending``; stale ``running``
    runs return to ``queued``. Succeeded scene rows are never touched —
    the worker's normal processing loop already skips non-``pending``
    scenes. Queued/nonterminal runs need no explicit re-enqueue: the
    worker claims the next ``queued`` run straight from the DB.
    """
    with get_search_db() as session:
        scenes_reset = (
            session.query(VideoVisualScene)
            .filter(VideoVisualScene.status == "running")
            .update({"status": "pending"}, synchronize_session=False)
        )
        runs_reset = (
            session.query(VideoVisualRun)
            .filter(VideoVisualRun.status == "running")
            .update({"status": "queued"}, synchronize_session=False)
        )
    if scenes_reset or runs_reset:
        logger.info(
            "video_visual: startup recovery reset %d scene(s), %d run(s)",
            scenes_reset, runs_reset,
        )
    return {"scenes_reset": scenes_reset, "runs_reset": runs_reset}


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


class VideoVisualWorker:
    """Single-concurrency durable worker for the video visual index.

    Run/scene rows in the DB are the source of truth (§9); the internal
    queue is only a wake-up signal so the worker doesn't poll on a tight
    busy loop while idle.
    """

    def __init__(self) -> None:
        self._wake = asyncio.Event()
        self._pause_event = asyncio.Event()
        self._pause_event.set()  # start unpaused
        self._stage_lock = asyncio.Lock()
        self._current_file_id: str | None = None
        self._current_run_id: str | None = None

    # -- Status / pause ---------------------------------------------------

    def get_status(self) -> dict[str, object]:
        with get_search_db_read() as session:
            waiting = (
                session.query(VideoVisualRun.id)
                .filter(VideoVisualRun.status == "queued")
                .count()
            )
        return {
            "waiting": waiting,
            "processing": [self._current_file_id] if self._current_file_id else [],
            "current_run_id": self._current_run_id,
        }

    def pause(self) -> None:
        self._pause_event.clear()

    def resume(self) -> None:
        self._pause_event.set()

    # -- Enqueue ------------------------------------------------------------

    async def _should_accept(
        self, file_id: str, *, manual: bool = False
    ) -> tuple[bool, str, Resolved | None]:
        """Shared gate: feature flag + vision_model + drive policy + mime + CLIP + scan + stickiness.

        ``manual`` skips the stickiness check and nothing else, matching
        ``VisionDescribeWorker._should_accept``. Stickiness stops
        automatic sweeps from re-spending on a settled verdict; a person
        asking for this file has decided otherwise, usually because they
        just changed the thing that produced it. Everything else — the
        feature, the policy, the mime, the CLIP and frame-scan
        prerequisites, and a run already in flight — applies to everyone.

        A native video waits for both scene CLIP and its frame scan
        (SPEC-ADDON-113 item 1). Whisper and frame OCR are not waited for:
        either can stay unfinished for good.
        """
        if not is_video_visual_index_available(settings):
            return False, "disabled", None

        try:
            enabled = await is_file_feature_enabled(
                file_id,
                "video_visual_index",
                default_on_failure=False,
            )
        except Exception as e:
            logger.warning(
                "video_visual: policy lookup failed for %s (%s); refusing (fail-closed)",
                file_id, type(e).__name__,
            )
            return False, "policy_lookup_failed", None
        if not enabled:
            return False, "disabled", None

        def _load_file_state() -> tuple[str | None, str | None, str | None, bool]:
            with get_search_db_read() as session:
                file_row = (
                    session.query(IndexedFile)
                    .filter(IndexedFile.file_id == file_id, IndexedFile.active.is_(True))
                    .first()
                )
                if file_row is None:
                    return "not_found", None, None, False
                if not is_visual_index_file(
                    file_row.mime_type,
                    file_row.loft_source,
                    file_row.loft_fetch_failures,
                ):
                    return "not_eligible", None, None, False

                last_run = (
                    session.query(VideoVisualRun)
                    .filter(VideoVisualRun.file_id == file_id)
                    .order_by(VideoVisualRun.created_at.desc())
                    .first()
                )
                # Sticky "provider/model can't do this" — same shape as
                # VisionDescribeWorker._should_accept. A different model for
                # this drive clears it, and so does an explicit request.
                unsupported_model = (
                    (last_run.vision_model or "")
                    if last_run is not None
                    and last_run.status == "failed"
                    and last_run.error_class == "Unsupported"
                    else None
                )
                return (
                    None,
                    unsupported_model,
                    file_row.drive,
                    bool(file_row.frame_scan_indexed),
                )

        rejection, unsupported_model, drive, scanned = await asyncio.to_thread(
            _load_file_state
        )
        if rejection is not None:
            return False, rejection, None

        if not scanned or not await asyncio.to_thread(_clip_candidates_exist, file_id):
            return False, "waiting_clip", None

        resolved = await llm_routing.resolve(drive, "video_visual_index")
        if isinstance(resolved, Defer):
            return False, "policy_lookup_failed", None
        if not isinstance(resolved, Resolved):
            return False, "disabled", None
        if (
            not manual
            and unsupported_model is not None
            and unsupported_model == resolved.profile.config.vision_model
        ):
            return False, "unsupported_sticky", None

        def _find_in_flight() -> object | None:
            with get_search_db_read() as session:
                return (
                    session.query(VideoVisualRun.id)
                    .filter(
                        VideoVisualRun.file_id == file_id,
                        VideoVisualRun.status.in_(("queued", "running")),
                    )
                    .first()
                )

        in_flight = await asyncio.to_thread(_find_in_flight)
        if in_flight is not None:
            return False, "already_queued", None
        return True, "ok", resolved

    async def enqueue(
        self, file_id: str, *, requested_by: str = "manual", after_scan: bool = False
    ) -> dict:
        """Stage a new run for ``file_id``.

        ``requested_by`` is ``"manual"`` (priority 100) or ``"on_index"``
        (priority 0) — execution provenance, not user identity (§5.1).
        When scene CLIP or the frame scan isn't ready yet, a manual request
        prioritizes the file's CLIP task (§6.1); an automatic request is
        simply skipped (the hook retries it).

        ``after_scan`` marks the automatic request the indexer's hook makes
        after a frame scan; the hook also runs after a CLIP pass, which keeps
        today's replacement rule. Neither replaces a run of an older pipeline
        version nor retries a failed one: those stay for the user
        (SPEC-ADDON-113 item 1).
        """
        accepted, reason, resolved = await self._should_accept(
            file_id, manual=(requested_by == "manual")
        )
        if not accepted:
            if reason == "waiting_clip" and requested_by == "manual":
                try:
                    from app.dependencies import get_index_manager

                    await get_index_manager().prioritize(file_id)
                except Exception:
                    pass
            return {"accepted": False, "reason": reason}

        if requested_by == "on_index":
            def _automatic_request_reason() -> str | None:
                """Why this automatic request stages no run, or ``None``."""
                with get_search_db_read() as session:
                    runs = session.query(VideoVisualRun).filter(
                        VideoVisualRun.file_id == file_id
                    )
                    if runs.first() is None:
                        return None
                    if after_scan:
                        return "run_exists"
                    active = runs.filter(
                        VideoVisualRun.is_active.is_(True)
                    ).first()
                if active is None or active.pipeline_version != PIPELINE_VERSION:
                    return "run_exists"
                # Skip a pointless replacement when the pool hasn't actually
                # changed (§12 "Source CLIP fingerprint changes").
                if _candidate_fingerprint(file_id) == active.candidate_fingerprint:
                    return "up_to_date"
                return None

            refusal = await asyncio.to_thread(_automatic_request_reason)
            if refusal is not None:
                return {"accepted": False, "reason": refusal}

        priority = 100 if requested_by == "manual" else 0

        def _insert_run() -> str | None:
            with get_search_db() as session:
                # Re-checked here: the in-flight check in _should_accept is
                # separated from this insert by awaits, so two concurrent
                # requests could both have passed it.
                in_flight = (
                    session.query(VideoVisualRun.id)
                    .filter(
                        VideoVisualRun.file_id == file_id,
                        VideoVisualRun.status.in_(("queued", "running")),
                    )
                    .first()
                )
                if in_flight is not None:
                    return None
                run = VideoVisualRun(
                    file_id=file_id,
                    status="queued",
                    requested_by=requested_by,
                    priority=priority,
                    vision_model=resolved.profile.config.vision_model,
                    pipeline_version=PIPELINE_VERSION,
                    candidate_fingerprint="",
                    created_at=datetime.now(UTC),
                )
                session.add(run)
                session.flush()
                return run.id

        async with self._stage_lock:
            run_id = await asyncio.to_thread(_insert_run)
        if run_id is None:
            return {"accepted": False, "reason": "already_queued"}

        self._wake.set()
        return {"accepted": True, "reason": "queued", "run_id": run_id}

    async def retry(self, file_id: str) -> dict:
        """Re-queue only the failed scenes of the file's most recent
        retryable run (§3.4, §9 "Retry operates on the same staged run
        and failed scene rows")."""

        def _requeue_failed_scenes() -> dict:
            with get_search_db() as session:
                active = (
                    session.query(VideoVisualRun)
                    .filter(
                        VideoVisualRun.file_id == file_id,
                        VideoVisualRun.is_active.is_(True),
                    )
                    .first()
                )
                retryable = session.query(VideoVisualRun).filter(
                    VideoVisualRun.file_id == file_id,
                    VideoVisualRun.status.in_(("partial", "failed")),
                )
                if active is not None:
                    retryable = retryable.filter(
                        or_(
                            VideoVisualRun.id == active.id,
                            VideoVisualRun.created_at > active.created_at,
                        )
                    )
                run = (
                    retryable
                    .order_by(VideoVisualRun.created_at.desc())
                    .first()
                )
                if run is None:
                    return {"accepted": False, "reason": "no_run"}

                failed_scenes = (
                    session.query(VideoVisualScene)
                    .filter(VideoVisualScene.run_id == run.id, VideoVisualScene.status == "failed")
                    .all()
                )
                if not failed_scenes:
                    return {"accepted": False, "reason": "no_failed_scenes"}

                reset_count = 0
                for scene in failed_scenes:
                    scene.status = "pending"
                    scene.error_class = None
                    scene.error_message = None
                    reset_count += 1

                run.failed_count = max(0, run.failed_count - reset_count)
                run.completed_count = max(0, run.completed_count - reset_count)
                run.status = "queued"
                run.priority = 100
                run.completed_at = None
                return {"accepted": True, "run_id": run.id, "reset_count": reset_count}

        result = await asyncio.to_thread(_requeue_failed_scenes)
        if result["accepted"]:
            self._wake.set()
        return result

    async def enqueue_unprocessed(self) -> int:
        """on_index coverage sweep: queue native videos with no run yet."""
        def _load_sweep_rows() -> tuple[set[str], list]:
            with get_search_db_read() as session:
                existing_ids = {r[0] for r in session.query(VideoVisualRun.file_id).distinct().all()}
                rows = (
                    session.query(IndexedFile.file_id)
                    .filter(
                        IndexedFile.active.is_(True),
                        or_(
                            IndexedFile.mime_type.in_(list(VIDEO_TYPES)),
                            and_(
                                IndexedFile.mime_type == LOFT_MIME,
                                IndexedFile.loft_source.in_(("youtube", "web")),
                                IndexedFile.loft_fetch_failures < FETCH_FAILURE_CAP,
                            ),
                        ),
                    )
                    .all()
                )
            return existing_ids, rows

        existing_ids, rows = await asyncio.to_thread(_load_sweep_rows)
        queued = 0
        for (file_id,) in rows:
            if file_id in existing_ids:
                continue
            result = await self.enqueue(file_id, requested_by="on_index")
            if result.get("accepted"):
                queued += 1
        return queued

    # -- Processing -----------------------------------------------------

    def _claim_next_run(self) -> VideoVisualRun | None:
        with get_search_db() as session:
            run = (
                session.query(VideoVisualRun)
                .filter(VideoVisualRun.status == "queued")
                .order_by(VideoVisualRun.priority.desc(), VideoVisualRun.created_at.asc())
                .first()
            )
            if run is None:
                return None
            run.status = "running"
            if run.started_at is None:
                run.started_at = datetime.now(UTC)
            session.flush()
            return run

    async def run(self) -> None:
        """Main loop: claim one run at a time from the DB and drive it."""
        while True:
            try:
                await self._pause_event.wait()
                run_row = await asyncio.to_thread(self._claim_next_run)
                if run_row is None:
                    self._wake.clear()
                    try:
                        await asyncio.wait_for(self._wake.wait(), timeout=5.0)
                    except TimeoutError:
                        pass
                    continue

                self._current_run_id = run_row.id
                self._current_file_id = run_row.file_id
                try:
                    await self._process_run(run_row.id, run_row.file_id)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "video_visual run %s interrupted; re-queueing",
                        run_row.id,
                    )
                    await asyncio.to_thread(
                        self._requeue_interrupted_run,
                        run_row.id,
                    )
                    self._wake.set()
                    await asyncio.sleep(5)
                finally:
                    self._current_run_id = None
                    self._current_file_id = None
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("video_visual worker error")
                await asyncio.sleep(5)

    def _requeue_interrupted_run(self, run_id: str) -> None:
        """Restore a claimed run after an unexpected in-process error."""
        with get_search_db() as session:
            session.query(VideoVisualScene).filter(
                VideoVisualScene.run_id == run_id,
                VideoVisualScene.status == "running",
            ).update({"status": "pending"}, synchronize_session=False)
            session.query(VideoVisualRun).filter(
                VideoVisualRun.id == run_id,
                VideoVisualRun.status == "running",
            ).update({"status": "queued"}, synchronize_session=False)

    async def _process_run(self, run_id: str, file_id: str) -> None:
        def _load_file_row() -> IndexedFile | None:
            with get_search_db_read() as session:
                return (
                    session.query(IndexedFile)
                    .filter(IndexedFile.file_id == file_id, IndexedFile.active.is_(True))
                    .first()
                )

        file_row = await asyncio.to_thread(_load_file_row)
        if file_row is None:
            await asyncio.to_thread(self._fail_run, run_id, "FileUnavailable")
            return
        drive, file_path, filename = file_row.drive, file_row.file_path, file_row.filename

        try:
            enabled = await is_file_feature_enabled(
                file_id,
                "video_visual_index",
                default_on_failure=False,
            )
        except Exception:
            enabled = False
        if not enabled:
            await asyncio.to_thread(self._fail_run, run_id, "PolicyDisabled")
            return
        resolved = await llm_routing.resolve(drive, "video_visual_index")
        if not isinstance(resolved, Resolved):
            await asyncio.to_thread(self._release_unserved_run, run_id)
            return
        await asyncio.to_thread(
            self._stamp_run_model, run_id, resolved.profile.config.vision_model
        )

        await emit_video_visual_event(
            "intelligence.video_visual.started",
            {"file_id": file_id, "run_id": run_id, "drive": drive},
        )

        def _has_scenes() -> bool:
            with get_search_db_read() as session:
                return (
                    session.query(VideoVisualScene.id).filter(VideoVisualScene.run_id == run_id).first()
                    is not None
                )

        if not await asyncio.to_thread(_has_scenes):
            built = await asyncio.to_thread(self._build_scenes, run_id, file_id)
            if not built:
                await asyncio.to_thread(self._fail_run, run_id, "NoCandidates")
                await emit_video_visual_event(
                    _READY_EVENTS["failed"],
                    {"file_id": file_id, "run_id": run_id, "drive": drive, "reason": "no_candidates"},
                )
                return

        def _load_pending_ids() -> list[int]:
            with get_search_db_read() as session:
                return [
                    r[0]
                    for r in session.query(VideoVisualScene.id)
                    .filter(VideoVisualScene.run_id == run_id, VideoVisualScene.status == "pending")
                    .order_by(VideoVisualScene.ordering)
                    .all()
                ]

        pending_ids = await asyncio.to_thread(_load_pending_ids)

        for scene_id in pending_ids:
            await self._pause_event.wait()  # checked between scenes only
            outcome = await self._process_scene(
                resolved, scene_id, run_id, file_id, file_path, filename
            )
            # Both of these are facts about the model, so every
            # remaining scene would meet them too. Only the first is
            # sticky: a model that cannot see stays that way until it
            # is changed, while an absent one comes back with a pull,
            # so its error_class deliberately is not the one
            # ``_should_accept`` latches on.
            if outcome in _RUN_ENDING_OUTCOMES:
                await asyncio.to_thread(self._fail_run, run_id, _RUN_ENDING_OUTCOMES[outcome])
                await emit_video_visual_event(
                    _READY_EVENTS["failed"],
                    {"file_id": file_id, "run_id": run_id, "drive": drive, "reason": outcome},
                )
                return
            await self._emit_progress(run_id, file_id, drive)

        await self._finalize_run(run_id, file_id, drive)

    def _release_unserved_run(self, run_id: str) -> None:
        """Undo a claim the drive's routing can no longer serve.

        A fresh run is removed, so the file reads as never attempted and
        the next sweep picks it up. A retried run keeps the scenes it
        already has and fails as the policy path does.
        """
        with get_search_db() as session:
            has_scenes = (
                session.query(VideoVisualScene.id)
                .filter(VideoVisualScene.run_id == run_id)
                .first()
                is not None
            )
            if not has_scenes:
                session.query(VideoVisualRun).filter_by(id=run_id).delete()
                return
        self._fail_run(run_id, "PolicyDisabled")

    def _stamp_run_model(self, run_id: str, vision_model: str) -> None:
        with get_search_db() as session:
            session.query(VideoVisualRun).filter_by(id=run_id).update(
                {"vision_model": vision_model}, synchronize_session=False
            )

    def _build_scenes(self, run_id: str, file_id: str) -> bool:
        """Stage the run's scenes from the whole file's navigation list."""
        inputs = load_selection_inputs(file_id)
        fingerprint = compute_candidate_fingerprint(list(selection_pool(inputs)))
        selected = select_scenes(inputs, 0.0, inputs.duration).navigation
        with get_search_db() as session:
            run = session.query(VideoVisualRun).filter_by(id=run_id).first()
            if run is None:
                return False
            run.candidate_fingerprint = fingerprint
            # Stamped where the scenes are built, so a run queued before a
            # version change is still built and recorded as this version.
            run.pipeline_version = PIPELINE_VERSION
            if not selected:
                return False
            run.selected_count = len(selected)
            for i, item in enumerate(selected):
                session.add(
                    VideoVisualScene(
                        run_id=run_id,
                        ordering=i,
                        clip_embedding_id=item.embedding_id,
                        start_time=item.frame_time,
                        section_start=item.section_start,
                        section_end=item.section_end,
                        status="pending",
                    )
                )
        return bool(selected)

    def _fail_run(self, run_id: str, error_class: str, error_message: str = "") -> None:
        with get_search_db() as session:
            run = session.query(VideoVisualRun).filter_by(id=run_id).first()
            if run is None:
                return
            run.status = "failed"
            run.error_class = error_class
            run.error_message = error_message[:MAX_ERROR_MESSAGE_CHARS] or None
            run.completed_at = datetime.now(UTC)

    def _fail_scene(self, scene_id: int, run_id: str, error_class: str, error_message: str) -> str:
        with get_search_db() as session:
            scene = session.query(VideoVisualScene).filter_by(id=scene_id).first()
            if scene is not None:
                scene.status = "failed"
                scene.error_class = error_class
                scene.error_message = (error_message or "")[:MAX_ERROR_MESSAGE_CHARS]
                scene.completed_at = datetime.now(UTC)
            run = session.query(VideoVisualRun).filter_by(id=run_id).first()
            if run is not None:
                run.completed_count += 1
                run.failed_count += 1
        return "failed"

    async def _process_scene(
        self,
        resolved: Resolved,
        scene_id: int,
        run_id: str,
        file_id: str,
        file_path: str,
        filename: str,
    ) -> str:
        def _start_scene() -> tuple[float, float | None] | None:
            with get_search_db() as session:
                scene = session.query(VideoVisualScene).filter_by(id=scene_id).first()
                if scene is None:
                    return None
                scene.status = "running"
                scene.attempt_count += 1
                return scene.start_time, scene.end_time

        times = await asyncio.to_thread(_start_scene)
        if times is None:
            return "failed"
        start_time, end_time = times

        if not config.validate_file_path(file_path):
            return await asyncio.to_thread(
                self._fail_scene, scene_id, run_id, "InvalidPath", "file path failed validation"
            )

        try:
            raw_bytes = await _load_frame_bytes(file_id, start_time, file_path)
        except Exception as e:
            return await asyncio.to_thread(
                self._fail_scene, scene_id, run_id, "FrameExtraction", str(e)[:200]
            )

        # Reuse the existing image preprocessing path (bound dimensions/
        # bytes, strip metadata) even though ffmpeg frames normally carry
        # no EXIF — design doc §7 step 3.
        from app.workers.vision import _preprocess_image

        preprocessed = _preprocess_image(raw_bytes, "image/webp")
        if preprocessed is None:
            return await asyncio.to_thread(
                self._fail_scene, scene_id, run_id, "Decode", "frame preprocessing failed"
            )
        image_bytes, image_mime = preprocessed

        transcript_excerpt = await asyncio.to_thread(
            _select_transcript_excerpt, file_id, start_time, end_time
        )

        system_prompt = _build_scene_system_prompt(settings.llm.output_language)
        user_prompt = render(
            "video_visual_scene/user.jinja2",
            filename=filename,
            timestamp_seconds=start_time,
            transcript_context=transcript_excerpt,
        )

        try:
            result = await resolved.client.generate_video_scene_json(
                image_bytes, image_mime, system_prompt, user_prompt
            )
        except Exception as e:
            logger.warning("video_visual: LLM call raised for scene %s (%s)", scene_id, type(e).__name__)
            result = JsonGeneration(None, FAILURE_REQUEST_FAILED)

        # Only a probed verdict about the model ends the whole run; a
        # rejected frame or an absent model is this scene's problem.
        if result.failure == FAILURE_VISION_UNSUPPORTED:
            return "unsupported"
        if result.failure == FAILURE_MODEL_MISSING:
            return "model_missing"

        parsed = _validate_scene_output(result.value)
        if parsed is None:
            # One repair attempt, same frame, no resend of a different
            # image (design doc §12).
            retry_prompt = render(
                "video_visual_scene/retry_user.jinja2", original_prompt=user_prompt
            )
            try:
                result2 = await resolved.client.generate_video_scene_json(
                    image_bytes, image_mime, system_prompt, retry_prompt
                )
            except Exception as e:
                logger.warning(
                    "video_visual: repair LLM call raised for scene %s (%s)",
                    scene_id, type(e).__name__,
                )
                result2 = JsonGeneration(None, FAILURE_REQUEST_FAILED)
            if result2.failure == FAILURE_VISION_UNSUPPORTED:
                return "unsupported"
            if result2.failure == FAILURE_MODEL_MISSING:
                return "model_missing"
            parsed = _validate_scene_output(result2.value)
            if parsed is None:
                return await asyncio.to_thread(
                    self._fail_scene,
                    scene_id, run_id,
                    _SCENE_ERROR_CLASSES.get(result2.failure, "MalformedOutput"),
                    "structured output invalid after repair attempt"
                    if result2.failure is None
                    else f"vision call failed: {result2.failure}",
                )

        def _record_success() -> None:
            with get_search_db() as session:
                scene = session.query(VideoVisualScene).filter_by(id=scene_id).first()
                if scene is not None:
                    scene.status = "succeeded"
                    scene.scene_label = parsed["scene_label"]
                    scene.visible_text = parsed["visible_text"] or None
                    scene.scene_type = parsed["scene_type"]
                    scene.transcript_excerpt = transcript_excerpt or None
                    scene.completed_at = datetime.now(UTC)
                run = session.query(VideoVisualRun).filter_by(id=run_id).first()
                if run is not None:
                    run.completed_count += 1
                    run.succeeded_count += 1

        await asyncio.to_thread(_record_success)

        try:
            await asyncio.to_thread(
                _embed_scene,
                file_id, scene_id,
                parsed["scene_label"], parsed["visible_text"],
                start_time, end_time,
            )
        except Exception as e:
            logger.warning("video_visual: embed_scene failed for %s (%s)", scene_id, type(e).__name__)

        return "succeeded"

    async def _emit_progress(self, run_id: str, file_id: str, drive: str) -> None:
        def _load_counts() -> dict | None:
            with get_search_db_read() as session:
                run = session.query(VideoVisualRun).filter_by(id=run_id).first()
                if run is None:
                    return None
                return {
                    "selected_count": run.selected_count,
                    "completed_count": run.completed_count,
                    "succeeded_count": run.succeeded_count,
                    "failed_count": run.failed_count,
                }

        counts = await asyncio.to_thread(_load_counts)
        if counts is None:
            return
        await emit_video_visual_event(
            "intelligence.video_visual.progress",
            {"file_id": file_id, "run_id": run_id, "drive": drive, **counts},
        )

    async def _finalize_run(self, run_id: str, file_id: str, drive: str) -> None:
        def _settle_run() -> tuple[str, dict] | None:
            with get_search_db() as session:
                run = session.query(VideoVisualRun).filter_by(id=run_id).first()
                if run is None:
                    return None

                if run.succeeded_count > 0 and run.failed_count == 0:
                    final_status = "succeeded"
                elif run.succeeded_count > 0:
                    final_status = "partial"
                else:
                    final_status = "failed"

                run.status = final_status
                run.completed_at = datetime.now(UTC)

                if final_status == "succeeded":
                    old_runs = (
                        session.query(VideoVisualRun)
                        .filter(
                            VideoVisualRun.file_id == file_id,
                            VideoVisualRun.id != run_id,
                            VideoVisualRun.status.in_(("succeeded", "partial", "failed")),
                        )
                        .all()
                    )
                    old_run_ids = [r.id for r in old_runs]
                    if old_run_ids:
                        old_scene_ids = [
                            s[0]
                            for s in session.query(VideoVisualScene.id)
                            .filter(VideoVisualScene.run_id.in_(old_run_ids))
                            .all()
                        ]
                        _purge_scene_embeddings(session, old_scene_ids)
                        session.query(VideoVisualRun).filter(
                            VideoVisualRun.id.in_(old_run_ids)
                        ).update(
                            {"is_active": False, "status": "superseded"},
                            synchronize_session=False,
                        )
                        session.flush()
                    run.is_active = True
                elif final_status == "partial":
                    has_other_active = (
                        session.query(VideoVisualRun.id)
                        .filter(
                            VideoVisualRun.file_id == file_id,
                            VideoVisualRun.is_active.is_(True),
                            VideoVisualRun.id != run_id,
                        )
                        .first()
                        is not None
                    )
                    if not has_other_active:
                        run.is_active = True
                # failed: is_active stays False, active run (if any) untouched.

                counts = {
                    "selected_count": run.selected_count,
                    "succeeded_count": run.succeeded_count,
                    "failed_count": run.failed_count,
                }
                return final_status, counts

        settled = await asyncio.to_thread(_settle_run)
        if settled is None:
            return
        final_status, counts = settled

        await emit_video_visual_event(
            _READY_EVENTS[final_status],
            {"file_id": file_id, "run_id": run_id, "drive": drive, **counts},
        )


__all__ = [
    "ALLOWED_SCENE_TYPES",
    "MAX_ERROR_MESSAGE_CHARS",
    "MAX_SCENE_LABEL_CHARS",
    "MAX_VISIBLE_TEXT_CHARS",
    "PIPELINE_VERSION",
    "VideoVisualWorker",
    "emit_video_visual_event",
    "recover_on_startup",
]
