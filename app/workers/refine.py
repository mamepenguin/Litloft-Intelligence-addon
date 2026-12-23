"""Transcript AI refine worker.

Windows ``transcript_chunks`` into fixed-size batches and calls the
configured LLM to correct ASR mis-recognitions. Malformed responses,
id mismatches, and LLM exceptions all skip the offending window
instead of corrupting chunks — a window is applied only when the model
answers for every chunk in it.

Public surface (called by ``app.routers.refine`` and tested directly):

* ``WINDOW_SIZE``
* ``refine_chunks(session, llm, chunks, *, model) -> RefineResult``
* ``realign_words_for_chunk(session, file_id, chunk_start, chunk_end,
  refined_text) -> int``
* ``recompute_chunk_embeddings(chunk_ids)``
* ``refine_chunk_ids(session, file_id) -> list[int]``
* ``start_refine_job(file_id, chunk_ids, resolved) -> str`` (sync, needs a running loop)
* ``filter_transcript_file_ids(session, drive, file_ids) -> list[str]``
* ``is_feature_enabled(drive) -> bool``
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text as sql_text

import app.config as config
from app import extraction
from app.addon_events import post_addon_event
from app.vec_partition import insert_vector_sql, is_text_drive_keyed
from app.database import get_search_db, get_search_db_read, upsert_fts_transcripts
from app.idf_backfill import mark_idf_terms_stale
from app.llm_routing import Resolved
from app.models import Embedding, IndexedFile, TranscriptChunk, TranscriptWord
from app.prompt_loader import render
from app.workers import aligner

logger = logging.getLogger(__name__)

WINDOW_SIZE = 10


@dataclass(frozen=True)
class RefineResult:
    """Outcome of a ``refine_chunks`` call."""

    refined_count: int
    skipped_count: int


# --- LLM prompt helpers -----------------------------------------------------

_PUNCTUATION_INSTRUCTIONS: dict[str, str] = {
    "ja": (
        "- Japanese: insert 。at sentence ends and 、at natural clause"
        " boundaries; do not add other words.\n"
    ),
    "en": (
        "- English: add standard punctuation (periods, commas) at natural"
        " clause boundaries; do not add other words.\n"
    ),
}
_DEFAULT_PUNCTUATION = (
    "- Add punctuation at natural clause boundaries following the language's"
    " conventions; do not add other words.\n"
)


def _build_system_prompt() -> str:
    lang = config.settings.llm.output_language
    punct = _PUNCTUATION_INSTRUCTIONS.get(lang, _DEFAULT_PUNCTUATION)
    return render("refine/system.jinja2", punctuation_instruction=punct)


def _build_user_prompt(chunks: list[Any]) -> str:
    payload = [
        {"id": int(c.id), "text": c.text or ""}
        for c in chunks
    ]
    return render(
        "refine/user.jinja2",
        payload_json=json.dumps(payload, ensure_ascii=False),
    )


def _parse_llm_response(
    raw: Any, expected_ids: set[int]
) -> dict[int, str] | None:
    """Validate and normalise the LLM's response for one window.

    Accepts either a bare ``list`` or a ``{"items": [...]}`` wrapper
    because ``response_format={"type": "json_object"}`` forces some
    providers to return an object. Returns ``None`` when the id set
    doesn't match exactly — partial application would desync word
    re-alignment across the window (spec constraint).
    """
    if raw is None:
        return None

    items: Any
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and isinstance(raw.get("items"), list):
        items = raw["items"]
    else:
        return None

    by_id: dict[int, str] = {}
    for entry in items:
        if not isinstance(entry, dict):
            return None
        # Local models answer under the input's key ``text`` instead of
        # the requested ``text_refined``.
        key = "text_refined" if "text_refined" in entry else "text"
        if "id" not in entry or key not in entry:
            return None
        try:
            cid = int(entry["id"])
        except (TypeError, ValueError):
            return None
        refined = entry.get(key)
        if not isinstance(refined, str):
            return None
        by_id[cid] = refined

    if set(by_id.keys()) != expected_ids:
        return None

    return by_id


# --- Core refine ------------------------------------------------------------


async def refine_chunks(
    session: Any, llm: Any, chunks: list[Any], *, model: str
) -> RefineResult:
    """Refine ``chunks`` in windows of ``WINDOW_SIZE`` via the LLM.

    On any failure the full window is preserved (no mutations). On
    success each chunk object in the window receives the refined text
    and marks; the caller decides whether to persist them, because a
    chunk whose words cannot be realigned is left as it was.
    """
    if not chunks:
        return RefineResult(refined_count=0, skipped_count=0)

    refined = 0
    skipped = 0
    now = datetime.now(UTC)

    for offset in range(0, len(chunks), WINDOW_SIZE):
        window = chunks[offset : offset + WINDOW_SIZE]
        expected_ids = {int(c.id) for c in window}

        try:
            raw = await llm.generate_json(
                _build_system_prompt(),
                _build_user_prompt(window),
            )
        except Exception as e:
            logger.warning(
                "refine: LLM call failed for window offset=%d (%s); preserving",
                offset, type(e).__name__,
            )
            skipped += len(window)
            continue

        by_id = _parse_llm_response(raw, expected_ids)
        if by_id is None:
            logger.info(
                "refine: window offset=%d rejected (malformed / id mismatch); "
                "preserving originals",
                offset,
            )
            skipped += len(window)
            continue

        for chunk in window:
            new_text = by_id[int(chunk.id)]
            chunk.text = new_text
            chunk.text_refined_at = now
            chunk.refined_model = model
            refined += 1

    return RefineResult(refined_count=refined, skipped_count=skipped)


# --- Word re-alignment ------------------------------------------------------

def _load_words_in_range(
    session: Any, file_id: str, chunk_start: float, chunk_end: float
) -> list[Any]:
    """Best-effort load of words covering ``[chunk_start, chunk_end]``.

    Tries the ORM query path first; if the underlying session is a
    MagicMock that returns something non-iterable we fall back to an
    empty list so the caller can still exercise the delete branch
    without crashing.
    """
    try:
        rows = (
            session.query(TranscriptWord)
            .filter(
                TranscriptWord.file_id == file_id,
                TranscriptWord.timestamp_start >= chunk_start,
                TranscriptWord.timestamp_end <= chunk_end,
            )
            .order_by(TranscriptWord.timestamp_start, TranscriptWord.id)
            .all()
        )
    except Exception:
        return []
    if not isinstance(rows, list):
        return []
    return rows


def realign_words_for_chunk(
    session: Any,
    file_id: str,
    chunk_start: float,
    chunk_end: float,
    refined_text: str,
    waveform: Any = None,
    language_override: str | None = None,
) -> int:
    """Re-derive ``transcript_words`` rows via acoustic forced alignment.

    Calls :mod:`app.workers.aligner` to map ``refined_text`` back onto
    the audio inside ``[chunk_start, chunk_end]``. On any aligner
    failure (missing waveform, unsupported language, OOM, …) we return
    0 **without touching existing rows** — the original Whisper word
    timestamps stay as-is rather than being replaced by a degraded
    time-proportional fallback (decision: hako iG6Uotc_uQ8cpXufZQf6v).
    A return of 0 covers both "no word rows in the span" and "alignment
    failed"; callers that must tell them apart check the rows first.

    LoftRef-origin chunks have no ``TranscriptWord`` rows and no audio
    we can realign against; they're short-circuited here so the
    aligner is never invoked for them.
    """
    existing = _load_words_in_range(session, file_id, chunk_start, chunk_end)
    if not existing:
        # LoftRef path or never-indexed chunk — nothing to align against.
        return 0

    if waveform is None:
        # Audio unavailable (missing file / failed decode). Keep the
        # original Whisper word rows untouched.
        return 0

    language = language_override or getattr(existing[0], "language", "") or ""

    aligned = aligner.align_segment(
        waveform=waveform,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        text=refined_text,
        language=language,
    )
    if not aligned:
        # Aligner failed or produced nothing useful — preserve existing
        # rows. align_segment already clamps output to the chunk window,
        # so anything returned is safe to DELETE-and-replace below.
        return 0

    session.execute(
        sql_text(
            "DELETE FROM transcript_words "
            "WHERE file_id = :fid "
            "AND timestamp_start >= :ts "
            "AND timestamp_end <= :te"
        ),
        {"fid": file_id, "ts": chunk_start, "te": chunk_end},
    )

    for unit in aligned:
        row = TranscriptWord(
            file_id=file_id,
            text=unit["text"],
            language=language,
            timestamp_start=float(unit["timestamp_start"]),
            timestamp_end=float(unit["timestamp_end"]),
            # Phase 1C of cloud-transcription-providers spec: refine
            # rewrites the word stream via WhisperX forced alignment;
            # the original ↔ new mapping is N:M with no provider
            # awareness, so we drop diarisation rather than mis-assign
            # speakers. A future speaker UI may either inherit by
            # time-overlap or display "edited (no speaker info)".
            speaker_id=None,
        )
        session.add(row)

    return len(aligned)


# --- Re-chunk from word timestamps ------------------------------------------


def rechunk_from_words(
    session: Any, file_id: str, *, refined_model: str
) -> list[int]:
    """Rebuild ``transcript_chunks`` rows from current ``transcript_words``.

    Whisper-small transcribes Japanese with almost no punctuation, so
    original chunk boundaries are dictated by silence gaps and the
    max-duration cap — frequently landing mid-thought. After refine the
    LLM has inserted sentence-final 。 and phrase-level 、, and the
    aligner has attached zero-duration rows for each punctuation char.
    Re-chunking now uses those punctuation anchors as the primary break
    signal, producing single-sentence chunks that embed cleanly and
    yield precise RAG citations.

    All old chunk rows + their embeddings are deleted and replaced with
    the new set. Word rows are not touched. A rebuilt chunk carries the
    refined marks only when its span overlaps a chunk that was refined
    before the rebuild. Returns the list of new chunk IDs so the caller
    can drive ``recompute_chunk_embeddings``.
    """
    from app.workers.whisper import _build_chunks_from_words

    words = (
        session.query(TranscriptWord)
        .filter(TranscriptWord.file_id == file_id)
        .order_by(TranscriptWord.timestamp_start, TranscriptWord.id)
        .all()
    )

    # A corrected utterance whose alignment produced no words has no word
    # row to rebuild from; keep its row (and its marks) and build the new
    # utterances only from the words outside its span.
    kept: list[dict[str, Any]] = []
    kept_spans: list[tuple[float, float]] = []
    all_chunks = (
        session.query(TranscriptChunk)
        .filter(TranscriptChunk.file_id == file_id)
        .order_by(TranscriptChunk.chunk_index)
        .all()
    )
    for chunk in all_chunks:
        if chunk.corrected_at is None:
            continue
        if any(
            w.timestamp_start >= chunk.timestamp_start
            and w.timestamp_end <= chunk.timestamp_end
            for w in words
        ):
            continue
        earlier = [
            c for c in all_chunks if c.timestamp_start < chunk.timestamp_start
        ]
        prev_end = (
            max(c.timestamp_end for c in earlier) if earlier else None
        )
        kept.append({
            "text": chunk.text,
            "start": float(chunk.timestamp_start),
            "end": float(chunk.timestamp_end),
            "language": chunk.language,
            "refined_at": chunk.text_refined_at,
            "refined_model": chunk.refined_model,
            "speaker_id": chunk.speaker_id,
            "corrected_at": chunk.corrected_at,
            "words_pending": bool(chunk.words_pending),
            "prev_end": prev_end,
        })
        kept_spans.append((chunk.timestamp_start, chunk.timestamp_end))

    refined_spans = [
        (float(c.timestamp_start), float(c.timestamp_end))
        for c in all_chunks
        if c.text_refined_at is not None
    ]

    if not words and not kept:
        return []

    # Shape for the whisper helper: it expects {text, start, end, language}
    # dicts ordered by start time. Our TranscriptWord rows already satisfy
    # the ordering invariant by construction.
    language = (getattr(words[0], "language", "") or "").lower() if words else ""
    word_dicts = [
        {
            "text": w.text or "",
            "start": float(w.timestamp_start),
            "end": float(w.timestamp_end),
            "language": language,
        }
        for w in words
        if (w.text or "").strip()
        and not any(
            start <= w.timestamp_start
            and w.timestamp_end <= end
            and not (
                w.timestamp_start == w.timestamp_end == start
                and kept_prev_end == start
            )
            for (start, end), kept_prev_end in zip(
                kept_spans, [k["prev_end"] for k in kept]
            )
        )
    ]

    import app.config as _cfg

    # Read from the new ``transcription.whisper_local`` config tree.
    # ``_parse_transcription`` populates this from legacy
    # ``indexing.whisper.*`` keys when present, so existing
    # deployments keep working without YAML changes.
    whisper_cfg = _cfg.settings.transcription.whisper_local
    new_chunks = []
    if word_dicts:
        new_chunks = _build_chunks_from_words(
            word_dicts,
            whisper_cfg.min_segment_duration,
            whisper_cfg.max_segment_duration,
        )
    if not new_chunks and not kept:
        return []

    # Delete existing chunk rows AND their embedding rows in the same
    # transaction. vec_text is scoped by embedding_id so we purge it via
    # the resolved embedding IDs; leaving orphan vec_text rows would
    # silently bloat the ANN search space.
    old_embeddings = (
        session.query(Embedding)
        .filter(
            Embedding.file_id == file_id,
            Embedding.embedding_type == "whisper",
        )
        .all()
    )
    for emb in old_embeddings:
        session.execute(
            sql_text("DELETE FROM vec_text WHERE embedding_id = :id"),
            {"id": emb.id},
        )
        session.delete(emb)

    session.query(TranscriptChunk).filter_by(file_id=file_id).delete()
    mark_idf_terms_stale(session, file_id)
    session.flush()

    now = datetime.now(UTC)
    combined: list[dict[str, Any]] = []
    for chunk in new_chunks:
        overlaps_refined = any(
            chunk["start"] < end and start < chunk["end"]
            for start, end in refined_spans
        )
        combined.append({
            "text": chunk["text"],
            "start": chunk["start"],
            "end": chunk["end"],
            "language": chunk.get("language", language),
            "refined_at": now if overlaps_refined else None,
            "refined_model": refined_model if overlaps_refined else None,
            "speaker_id": None,
            "corrected_at": None,
            "words_pending": False,
        })
    combined.extend(kept)
    combined.sort(key=lambda c: (c["start"], c["end"]))

    new_ids: list[int] = []
    for idx, chunk in enumerate(combined):
        row = TranscriptChunk(
            file_id=file_id,
            chunk_index=idx,
            text=chunk["text"],
            language=chunk.get("language", language),
            timestamp_start=float(chunk["start"]),
            timestamp_end=float(chunk["end"]),
            text_refined_at=chunk.get("refined_at"),
            refined_model=chunk.get("refined_model"),
            # Phase 1C: refine intentionally drops chunk-level
            # speaker_id (matches the word-level NULL contract above).
            # ``_build_chunks_from_words`` may have produced a value
            # if the word rows still carried speaker_ids from before
            # realignment; ignore it so the chunk is reported as
            # "edited / no speaker" downstream.
            speaker_id=chunk.get("speaker_id"),
            corrected_at=chunk.get("corrected_at"),
            words_pending=bool(chunk.get("words_pending")),
        )
        session.add(row)
        session.flush()
        new_ids.append(int(row.id))

    return new_ids


def _reindex_keywords(session: Any, file_id: str) -> None:
    """Replace the file's keyword index rows with its current chunk rows."""
    session.flush()
    chunks = (
        session.query(TranscriptChunk.chunk_index, TranscriptChunk.text)
        .filter(TranscriptChunk.file_id == file_id)
        .order_by(TranscriptChunk.chunk_index)
        .all()
    )
    upsert_fts_transcripts(
        session,
        file_id,
        [
            {"chunk_index": idx, "text": text}
            for idx, text in chunks
            if (text or "").strip()
        ],
    )


# --- Embedding re-compute ---------------------------------------------------


async def recompute_chunk_embeddings(chunk_ids: list[int]) -> None:
    """Re-embed ``transcript_chunks`` in-place after refine.

    Deletes the prior ``embeddings`` + ``vec_text`` rows for each chunk
    (scoped by timestamp to match the whisper indexer's shape) and
    inserts new vectors from the refined text. Isolated in a
    best-effort ``try`` so a broken ML path doesn't undo the refine —
    the chunks themselves have already been updated.

    Owns its sessions rather than borrowing the caller's: embedding runs
    off-thread, so it must happen between two short write blocks instead
    of inside one. Call it *after* the block that persisted the refined
    text, never from within one — the write lock is not reentrant.
    """
    if not chunk_ids:
        return

    try:
        from app.workers.embedder import embed_passages
    except Exception as e:
        logger.warning("refine: embedder unavailable (%s); skipping re-embed", e)
        return

    # Snapshot under a read session: plain SELECTs need no write lock, and
    # the ORM rows must not outlive it.
    def _snapshot() -> list[dict]:
        with get_search_db_read() as session:
            rows = (
                session.query(TranscriptChunk)
                .filter(TranscriptChunk.id.in_(chunk_ids))
                .all()
            )
            return [
                {
                    "id": int(r.id),
                    "file_id": r.file_id,
                    "chunk_index": r.chunk_index,
                    "text": r.text or "",
                    "timestamp_start": r.timestamp_start,
                    "timestamp_end": r.timestamp_end,
                }
                for r in rows
            ]

    snapshots = await asyncio.to_thread(_snapshot)

    texts = [snap["text"] for snap in snapshots]
    if not any(t.strip() for t in texts):
        return

    # Embedding is off-thread and slow; no lock is held across it.
    try:
        vectors = await asyncio.to_thread(embed_passages, texts)
    except Exception as e:
        logger.warning("refine: embed_passages failed (%s)", e)
        return

    def _store() -> None:
        with get_search_db() as session:
            for snap, vec in zip(snapshots, vectors, strict=False):
                existing = (
                    session.query(Embedding)
                    .filter(
                        Embedding.file_id == snap["file_id"],
                        Embedding.embedding_type == "whisper",
                        Embedding.timestamp_start == snap["timestamp_start"],
                        Embedding.timestamp_end == snap["timestamp_end"],
                    )
                    .all()
                )
                for emb in existing:
                    session.execute(
                        sql_text("DELETE FROM vec_text WHERE embedding_id = :id"),
                        {"id": emb.id},
                    )
                    session.delete(emb)

                embedding_id = (
                    f"wh_{snap['file_id']}_{snap['chunk_index']}_"
                    f"{uuid.uuid4().hex[:8]}"
                )
                embedding_record = Embedding(
                    id=embedding_id,
                    file_id=snap["file_id"],
                    embedding_type="whisper",
                    vector_table="vec_text",
                    content_preview=snap["text"][:200],
                    timestamp_start=snap["timestamp_start"],
                    timestamp_end=snap["timestamp_end"],
                )
                session.add(embedding_record)
                session.flush()
                try:
                    session.execute(
                        sql_text(insert_vector_sql(
                            "vec_text", drive_key=is_text_drive_keyed(session),
                        )),
                        {"id": embedding_id, "type": "whisper", "vec": vec.tobytes()},
                    )
                except Exception as e:
                    logger.warning(
                        "refine: vec_text insert failed for %s: %s", snap["id"], e
                    )

    await asyncio.to_thread(_store)


# --- Folder scan + policy ---------------------------------------------------


def filter_transcript_file_ids(
    session: Any, drive: str, file_ids: list[str]
) -> list[str]:
    """Narrow ``file_ids`` to active transcript-bearing files in ``drive``.

    Mirrors the ``/batch/summaries`` shape: the frontend already has
    the file_ids it wants to refine (it just rendered them), so we
    let it pass them in and re-filter here. The previous path-prefix
    scan over ``indexed_files.file_path`` was broken because the
    column stores absolute filesystem paths (``/drives/<slug>/...``)
    while the frontend sends drive-relative folder paths — they never
    matched.

    Cross-drive ids and files without transcript_chunks are silently
    dropped so a caller authorised for drive A can't probe drive B's
    transcript inventory through this endpoint.
    """
    if not file_ids:
        return []
    try:
        placeholders = ",".join(f":id{i}" for i in range(len(file_ids)))
        params: dict[str, Any] = {f"id{i}": fid for i, fid in enumerate(file_ids)}
        params["drive"] = drive
        rows = session.execute(
            sql_text(
                "SELECT DISTINCT f.file_id FROM indexed_files f "
                "INNER JOIN transcript_chunks c ON c.file_id = f.file_id "
                "WHERE f.drive = :drive AND f.active = 1 "
                f"AND f.file_id IN ({placeholders})"
            ),
            params,
        ).fetchall()
    except Exception as e:
        logger.warning("refine: file_ids filter failed: %s", e)
        return []
    accepted = {row[0] for row in rows}
    # Preserve caller order so the queued list response is predictable.
    return [fid for fid in file_ids if fid in accepted]


async def is_feature_enabled(drive: str) -> bool:
    """Combined features-flag + per-drive policy gate.

    Async so FastAPI route handlers can ``await`` it from inside the
    running event loop. The sync-in-async hack from before returned
    True unconditionally for the production call path, which silently
    defeated per-drive policy. Now we always await the real policy
    client, matching its fail-open posture on upstream errors.
    """
    if config.settings.features.transcript_refine == "false":
        return False
    try:
        from app.policy_client import is_feature_enabled as _policy

        return await _policy(drive, "transcript_refine")
    except Exception:
        # Fail open on unexpected failures (matches policy_client).
        return True


# --- Job orchestration ------------------------------------------------------


async def _emit_ws_event(event: str, data: dict) -> None:
    """Best-effort progress event emission.

    The host forwards the posted JSON to its WebSocket broadcaster;
    delivery failures are swallowed so a flaky core never fails the
    refine job. Tests monkeypatch this function.

    Drive scoping happens in :func:`app.addon_events.post_addon_event`,
    which lifts ``data["drive"]`` to the top-level
    ``AddonEventRequest.drive`` so the host's
    ``ConnectionManager.broadcast`` filter can suppress delivery to
    viewers without access to the protected drive (hako pattern
    ``HpeftQ_io8n7sJ5xxlasC``).
    """
    logger.info("refine-event %s %s", event, data)
    await post_addon_event(event, data)


# Module-level set of refine jobs currently in flight, keyed by file_id.
# Refine has no centralised queue (jobs are fire-and-forget asyncio
# tasks), so the dashboard's /status endpoint reads this directly via
# ``get_refine_status``. Add/remove is handled inside ``_run_refine_job``.
_active_refine_files: set[str] = set()


def get_refine_status() -> dict[str, object]:
    """Snapshot for /status: ``{waiting, processing}``.

    Refine doesn't queue — every job runs concurrently as its own
    asyncio task — so ``waiting`` is always 0 and ``processing`` carries
    the in-flight file_ids.
    """
    return {
        "waiting": 0,
        "processing": list(_active_refine_files),
    }


async def _run_refine_job(
    file_id: str, job_id: str, chunk_ids_snapshot: list[int], resolved: Resolved
) -> None:
    """Background task body for a single-file refine job."""
    _active_refine_files.add(file_id)

    llm = resolved.client

    # Snapshot phase: load chunk data into plain objects then release the
    # write lock so the minutes-long LLM round-trips below don't hold it.
    # The original implementation held get_search_db() (threading.Lock +
    # session) across every window's LLM call, which froze every other
    # intelligence endpoint (including /status) for the entire job.
    from types import SimpleNamespace

    def _snapshot() -> tuple[list[SimpleNamespace], str | None, str | None]:
        with get_search_db() as session:
            rows = (
                session.query(TranscriptChunk)
                .filter(TranscriptChunk.file_id == file_id)
                .order_by(TranscriptChunk.chunk_index)
                .all()
            )
            words = (
                session.query(
                    TranscriptWord.timestamp_start,
                    TranscriptWord.timestamp_end,
                    TranscriptWord.language,
                )
                .filter(TranscriptWord.file_id == file_id)
                .order_by(TranscriptWord.timestamp_start, TranscriptWord.id)
                .all()
            )
            snapshots = []
            for r in rows:
                chunk_words = [
                    (start, end, language)
                    for start, end, language in words
                    if start >= r.timestamp_start and end <= r.timestamp_end
                ]
                has_words = bool(chunk_words)
                if r.corrected_at is not None and not has_words:
                    # A corrected utterance whose alignment failed has no
                    # word rows; Refine must not rewrite it.
                    continue
                snapshots.append(
                    SimpleNamespace(
                        id=int(r.id),
                        file_id=r.file_id,
                        chunk_index=r.chunk_index,
                        text=r.text,
                        text_refined_at=None,
                        refined_model=None,
                        timestamp_start=r.timestamp_start,
                        timestamp_end=r.timestamp_end,
                        has_words=has_words,
                        word_language=(chunk_words[0][2] or "") if has_words else "",
                    )
                )
            file_row = (
                session.query(IndexedFile).filter_by(file_id=file_id).first()
            )
            return (
                snapshots,
                file_row.file_path if file_row is not None else None,
                file_row.drive if file_row is not None else None,
            )

    drive: str | None = None
    try:
        snapshots, audio_path, drive = await asyncio.to_thread(_snapshot)
    except Exception as e:
        logger.exception("refine job snapshot failed for %s", file_id)
        await _emit_ws_event(
            "intelligence.refine.failed",
            {
                "file_id": file_id,
                "drive": drive,
                "job_id": job_id,
                "error": str(e),
            },
        )
        await post_addon_event(
            "intelligence.transcript.updated",
            {"file_id": file_id, "drive": drive, "reason": "ended"},
        )
        _active_refine_files.discard(file_id)
        return

    # The snapshot row is the only drive lookup this job makes; emit
    # started after it so the event can name that drive.
    await _emit_ws_event(
        "intelligence.refine.started",
        {
            "file_id": file_id,
            "drive": drive,
            "chunk_count": len(chunk_ids_snapshot),
            "job_id": job_id,
        },
    )

    if not snapshots:
        await _emit_ws_event(
            "intelligence.refine.completed",
            {
                "file_id": file_id,
                "drive": drive,
                "job_id": job_id,
                "refined_count": 0,
                "skipped_count": 0,
            },
        )
        _active_refine_files.discard(file_id)
        return

    # Load audio waveform once for the whole job so per-chunk alignment
    # doesn't re-decode the file each time. Missing/unreadable audio is
    # non-fatal: realign_words_for_chunk will see waveform=None and keep
    # the original Whisper word timestamps untouched.
    from app.config import validate_file_path

    total = len(snapshots)
    refined_total = 0
    skipped_total = 0
    aligned_total = 0
    aligner_skipped_total = 0

    languages: list[str] = []
    seen_languages: set[str] = set()
    for snap in snapshots:
        if not snap.has_words:
            continue
        code = aligner._normalise_lang(snap.word_language)
        if not code or code in seen_languages:
            continue
        seen_languages.add(code)
        languages.append(code)
        if len(languages) >= 2:
            break

    # ``job_scope`` ref-counts the aligner across parallel folder-batch
    # jobs and follow-up items and releases it once the last scope exits
    # — on normal return, exception, or cancellation.
    try:
        with aligner.job_scope():
            handle: Any = None
            if (
                any(s.has_words for s in snapshots)
                and audio_path
                and validate_file_path(audio_path)
            ):
                try:
                    handle = await asyncio.to_thread(
                        aligner.load_waveform, audio_path, languages
                    )
                except aligner.AlignerUnavailable as e:
                    raise aligner.AlignerUnavailable(
                        f"aligner unavailable: {e}"
                    ) from e
            reloads = 0

            for offset in range(0, total, WINDOW_SIZE):
                window = snapshots[offset : offset + WINDOW_SIZE]

                # LLM call runs WITHOUT the write lock. refine_chunks only
                # mutates the passed-in objects (no ORM / session access).
                result = await refine_chunks(
                    None, llm, window, model=resolved.profile.config.model
                )
                skipped_total += result.skipped_count

                refined_window = [s for s in window if s.text_refined_at is not None]
                if refined_window:
                    if handle is not None and any(
                        s.has_words for s in refined_window
                    ):
                        if not aligner.is_loaded(handle):
                            if reloads >= 3:
                                raise aligner.AlignerUnavailable(
                                    "aligner unavailable: reload limit reached"
                                )
                            reloads += 1
                            try:
                                handle = await asyncio.to_thread(
                                    aligner.load_waveform, audio_path, languages
                                )
                            except aligner.AlignerUnavailable as e:
                                raise aligner.AlignerUnavailable(
                                    f"aligner unavailable: {e}"
                                ) from e
                    # Short-lived session per window: apply mutations and
                    # realign words, then release the lock before re-embedding.
                    def _apply(window_=refined_window) -> list[int]:
                        nonlocal aligned_total, aligner_skipped_total
                        applied_ids: list[int] = []
                        with get_search_db() as session:
                            snapshot = None
                            if not extraction.has_original(
                                session, file_id, extraction.KIND_TRANSCRIPT
                            ):
                                snapshot = extraction.snapshot_transcript(
                                    session, file_id
                                )
                            fresh = (
                                session.query(TranscriptChunk)
                                .filter(
                                    TranscriptChunk.id.in_(
                                        [s.id for s in window_]
                                    )
                                )
                                .all()
                            )
                            by_id = {int(c.id): c for c in fresh}
                            with aligner.window_budget():
                                for snap in window_:
                                    orm = by_id.get(snap.id)
                                    if orm is None:
                                        continue
                                    has_words = bool(
                                        _load_words_in_range(
                                            session,
                                            orm.file_id,
                                            orm.timestamp_start,
                                            orm.timestamp_end,
                                        )
                                    )
                                    if has_words:
                                        aligned = realign_words_for_chunk(
                                            session,
                                            orm.file_id,
                                            orm.timestamp_start,
                                            orm.timestamp_end,
                                            snap.text,
                                            waveform=handle,
                                        )
                                        if aligned <= 0:
                                            aligner_skipped_total += 1
                                            continue
                                        aligned_total += 1
                                    if snapshot is not None:
                                        # First chunk this run actually applies:
                                        # the original is still the pre-run state.
                                        extraction.store_original_if_absent(
                                            session,
                                            file_id,
                                            extraction.KIND_TRANSCRIPT,
                                            "refine",
                                            snapshot=snapshot,
                                        )
                                        snapshot = None
                                    orm.text = snap.text
                                    orm.text_refined_at = snap.text_refined_at
                                    orm.refined_model = snap.refined_model
                                    applied_ids.append(int(orm.id))
                            if applied_ids:
                                _reindex_keywords(session, file_id)
                                mark_idf_terms_stale(session, file_id)
                                extraction.bump_generation(
                                    session, file_id, extraction.KIND_TRANSCRIPT
                                )
                        return applied_ids

                    applied_ids = await asyncio.to_thread(_apply)
                    refined_total += len(applied_ids)
                    skipped_total += len(refined_window) - len(applied_ids)

                    # Outside the write block: recompute_chunk_embeddings()
                    # embeds off-thread and takes the lock itself.
                    if applied_ids:
                        await recompute_chunk_embeddings(applied_ids)

                await _emit_ws_event(
                    "intelligence.refine.progress",
                    {
                        "file_id": file_id,
                        "drive": drive,
                        "job_id": job_id,
                        "done": min(offset + WINDOW_SIZE, total),
                        "total": total,
                    },
                )

            # Re-chunk at sentence boundaries now that punctuation is in
            # place. Runs once after all windows settle so we don't
            # thrash chunk IDs while per-window embeddings are recomputed.
            # Skip if no chunk was applied — the chunker's output would be
            # identical to the originals and the mass-delete + re-insert
            # would churn IDs for no RAG benefit.
            if aligner_skipped_total:
                logger.warning(
                    "refine: %s: left %d chunk(s) as they were because "
                    "realignment failed",
                    file_id,
                    aligner_skipped_total,
                )
            rechunked_count = 0
            if refined_total > 0:
                def _rechunk() -> list[int]:
                    with get_search_db() as session:
                        new_ids = rechunk_from_words(
                            session, file_id, refined_model=resolved.profile.config.model
                        ) or []
                        if new_ids:
                            _reindex_keywords(session, file_id)
                            extraction.drop_items(
                                session, file_id, extraction.KIND_TRANSCRIPT
                            )
                            extraction.bump_generation(
                                session, file_id, extraction.KIND_TRANSCRIPT
                            )
                        return new_ids

                new_ids = await asyncio.to_thread(_rechunk)
                if new_ids:
                    await recompute_chunk_embeddings(new_ids)
                    rechunked_count = len(new_ids)

        await _emit_ws_event(
            "intelligence.refine.completed",
            {
                "file_id": file_id,
                "drive": drive,
                "job_id": job_id,
                "refined_count": refined_total,
                "skipped_count": skipped_total,
                "aligned_count": aligned_total,
                "aligner_skipped": aligner_skipped_total,
                "rechunked_count": rechunked_count,
            },
        )
        await post_addon_event(
            "intelligence.transcript.updated",
            {
                "file_id": file_id,
                "drive": drive,
                "reason": "replaced",
            },
        )
    except Exception as e:
        logger.exception("refine job failed for %s", file_id)
        await _emit_ws_event(
            "intelligence.refine.failed",
            {
                "file_id": file_id,
                "drive": drive,
                "job_id": job_id,
                "error": str(e),
            },
        )
        await post_addon_event(
            "intelligence.transcript.updated",
            {"file_id": file_id, "drive": drive, "reason": "ended"},
        )
    finally:
        _active_refine_files.discard(file_id)


def refine_chunk_ids(session: Any, file_id: str) -> list[int]:
    """Chunk ids a refine job for ``file_id`` will snapshot."""
    try:
        rows = (
            session.query(TranscriptChunk.id)
            .filter(TranscriptChunk.file_id == file_id)
            .all()
        )
        return [int(r[0]) for r in rows] if rows else []
    except Exception:
        return []


def start_refine_job(file_id: str, chunk_ids: list[int], resolved: Resolved) -> str:
    """Kick off an async refine job on the running loop. Returns the job_id."""
    job_id = uuid.uuid4().hex
    # Claim before answering: a second Refine of this file sees busy.
    _active_refine_files.add(file_id)
    asyncio.create_task(
        _run_refine_job(file_id, job_id, chunk_ids, resolved),
        name=f"refine_job_{job_id}",
    )
    return job_id
