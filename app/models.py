"""SQLAlchemy models for the semantic search index database.

These models track indexed files, their embeddings, and transcript chunks.
The search DB is separate from Litloft's main SQLite database.
"""

import secrets
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    JSON,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def generate_insight_id() -> str:
    """12-char URL-safe ID for FileInsight rows (matches core File.id width)."""
    return secrets.token_urlsafe(9)[:12]


def generate_video_visual_run_id() -> str:
    """``vvr_`` + 16 URL-safe chars — one attempt at a file's visual index."""
    return f"vvr_{secrets.token_urlsafe(12)[:16]}"


class IndexedFile(Base):
    """Tracks files that have been indexed for semantic search.

    Maps 1:1 with Litloft's File table via file_id.
    The active flag supports soft-delete synchronization.
    """

    __tablename__ = "indexed_files"

    file_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    drive: Mapped[str] = mapped_column(String, nullable=False)
    filename: Mapped[str] = mapped_column(String, nullable=False)
    file_path: Mapped[str] = mapped_column(String, nullable=False)
    file_type: Mapped[str] = mapped_column(String, nullable=False)
    mime_type: Mapped[str] = mapped_column(String, nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    duration: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Projection of core File.thumbnail_path. Read by the CLIP worker
    # to embed the representative thumbnail (`embedding_type="clip_thumbnail"`)
    # without a per-file Internal API roundtrip. May be NULL when core
    # has not generated/downloaded a thumbnail yet (e.g. legacy `.loft`
    # rows from before media_import Phase 2).
    thumbnail_path: Mapped[str | None] = mapped_column(String, nullable=True)

    # Index state flags
    active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default="1"
    )
    metadata_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    clip_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # Tracks completion of `embedding_type="clip_thumbnail"` indexing
    # (the "1 representative frame" route, distinct from `clip_indexed`
    # which covers scene-detected video frames). Spec
    # 2026-05-02-thumbnail-clip-default-shallow-search.md.
    clip_thumbnail_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    whisper_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    text_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # True when the picture's OCR text has been read (stored, empty, or
    # unreadable). Meaningful for pictures only. SPEC-ADDON-050.
    ocr_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # True when a video's frames have been read (text stored, none found, or
    # the file was unreachable afterwards). Meaningful for videos only.
    frame_ocr_read: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # True when the video's frame text has its ``text_content`` rows and
    # ``frame_ocr_read`` is true. SPEC-ADDON-066.
    frame_ocr_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # The selection rule the stored frame read was made under; NULL is a read
    # from before the rules were numbered.
    frame_ocr_rule: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # How the video's ``text_content`` vectors were built: 2 is one vector per
    # window of the lines new on screen; NULL is per stored chunk, or none.
    frame_text_vector_rule: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    # True when the video's per-second change hashes and change frames are
    # stored, or the file is not a native video.
    frame_scan_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # True when a PDF's scanned pages have been read. SPEC-ADDON-069.
    page_ocr_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # The provider category a ``.loft`` reference was classified as by the
    # fetch that read it: ``"youtube"``, ``"web"``, ``"other"``, or NULL while
    # unread. Meaningful for ``.loft`` rows only.
    loft_source: Mapped[str | None] = mapped_column(String, nullable=True)
    # Counted failures of the ``.loft`` fetch; the cap is 3.
    loft_fetch_failures: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    # True when a ``.loft``'s scene candidates are settled: built from the
    # downloaded video, or closed for a source that has none. Read for
    # ``.loft`` rows only. SPEC-ADDON-146.
    loft_candidates_done: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    tfidf_keywords_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # True when ``idf_doc_terms`` holds the term set of the file's current
    # transcript and filename. ``idf_terms_gen`` is bumped by every write
    # that changes either, so the backfill can tell that its read is stale.
    idf_terms_indexed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    idf_terms_gen: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    # Extraction correction state, one triple per kind. ``*_corrected``
    # marks a saved human correction; ``*_redo`` is the confirmed
    # regenerate that may replace it; ``*_redo_ended`` reports a
    # confirmed run that ended without a result; ``*_generation`` moves
    # whenever the whole stored text of that kind is replaced.
    transcript_corrected: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    picture_text_corrected: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    transcript_redo: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    picture_text_redo: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    transcript_redo_ended: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    picture_text_redo_ended: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    transcript_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    picture_text_generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    # Metadata snapshot (for keyword matching)
    title: Mapped[str] = mapped_column(String, nullable=False, default="")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    tags_text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    indexed_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )

    __table_args__ = (
        Index("idx_indexed_files_drive", "drive"),
        Index("idx_indexed_files_active", "active"),
        Index("idx_indexed_files_file_type", "file_type"),
        Index("idx_indexed_files_metadata_indexed", "metadata_indexed"),
        Index("idx_indexed_files_clip_indexed", "clip_indexed"),
        Index(
            "idx_indexed_files_clip_thumbnail_indexed",
            "clip_thumbnail_indexed",
        ),
        Index("idx_indexed_files_whisper_indexed", "whisper_indexed"),
        Index("idx_indexed_files_text_indexed", "text_indexed"),
        Index("idx_indexed_files_tfidf_keywords_indexed", "tfidf_keywords_indexed"),
        Index("idx_indexed_files_idf_terms_indexed", "idf_terms_indexed"),
        Index("idx_indexed_files_frame_scan_indexed", "frame_scan_indexed"),
    )


class RejectedTag(Base):
    """A tag rejected for a file; only the file's own suggestions and its
    neighbors' k-NN votes consult it."""

    __tablename__ = "rejected_tags"

    file_id: Mapped[str] = mapped_column(String, primary_key=True)
    tag: Mapped[str] = mapped_column(String, primary_key=True)
    rejected_at: Mapped[str] = mapped_column(String, nullable=False)


class IdfDocTerm(Base):
    """One distinct term of a file's TF-IDF document, for the corpus IDF."""

    __tablename__ = "idf_doc_terms"

    file_id: Mapped[str] = mapped_column(
        String(12),
        ForeignKey("indexed_files.file_id", ondelete="CASCADE"),
        primary_key=True,
    )
    term: Mapped[str] = mapped_column(String, primary_key=True)

    __table_args__ = {"sqlite_with_rowid": False}


class Embedding(Base):
    """Stores embedding references for vector search.

    Each embedding links to a vector in the sqlite-vec virtual tables.
    The embedding_type determines which vec table to query.
    """

    __tablename__ = "embeddings"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    file_id: Mapped[str] = mapped_column(String(12), nullable=False, index=True)

    # "metadata", "clip", "whisper", "text_content"
    embedding_type: Mapped[str] = mapped_column(String(20), nullable=False)

    # For time-based segments (clip frames, whisper chunks)
    timestamp_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    timestamp_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Which chunk of the file this covers, matching the chunk_index in
    # fts_text_content. Populated for text_content; whisper rows are
    # found by their timestamps instead.
    chunk_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Human-readable content snippet for search result display
    content_preview: Mapped[str] = mapped_column(Text, nullable=False, default="")

    # The vec0 table that holds this row's vector: "vec_text", "vec_clip",
    # "vec_clip_change" or "vec_clip_frame".
    vector_table: Mapped[str] = mapped_column(String(20), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(UTC)
    )

    __table_args__ = (
        Index("idx_embeddings_file_type", "file_id", "embedding_type"),
        Index("idx_embeddings_vector_table", "vector_table"),
    )


class TranscriptChunk(Base):
    """Stores Whisper transcription results as timestamped text chunks.

    These are separate from embeddings to allow full-text display
    and re-embedding if the text model changes.
    """

    __tablename__ = "transcript_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(String(12), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="")

    timestamp_start: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp_end: Mapped[float] = mapped_column(Float, nullable=False)

    # Non-null marks the chunk as AI-refined.
    text_refined_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )
    refined_model: Mapped[str | None] = mapped_column(String, nullable=True)

    # Diarization speaker label, populated by providers that return
    # diarized output (Deepgram / ElevenLabs Scribe). NULL for
    # whisper_local / openai_compatible chunks and for AI-refined
    # chunks (refine deletes/regenerates words; speaker linkage is
    # not preserved across the realign).
    speaker_id: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Set when the owner saved a corrected text for this utterance.
    corrected_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )
    # True until the follow-up worker has aligned the corrected text,
    # or decided it cannot.
    words_pending: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # Counts only the attempts that may be retried (model load failure,
    # unreachable audio); the third ends the utterance without words.
    words_pending_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(UTC)
    )

    __table_args__ = (
        Index("idx_transcript_file_chunk", "file_id", "chunk_index"),
    )


class TranscriptWord(Base):
    """Stores Whisper word-level timestamps for subtitle rendering and precise seek.

    Complements TranscriptChunk (which is optimised for embedding/search at
    10–30 s granularity). Word rows are the fine-grained source of truth
    used to build subtitles (1–5 s cues) and to seek inside a segment hit.

    Populated only when Whisper runs against the file. LoftRef files (which
    derive chunks from adjacent .vtt) do not produce word rows because
    WebVTT cues rarely carry word-level timing.
    """

    __tablename__ = "transcript_words"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(String(12), nullable=False, index=True)

    text: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="")

    timestamp_start: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp_end: Mapped[float] = mapped_column(Float, nullable=False)

    # Diarization speaker label, populated by providers that return
    # diarized output. See ``TranscriptChunk.speaker_id`` for details.
    speaker_id: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(UTC)
    )

    __table_args__ = (
        Index("idx_transcript_words_file_ts", "file_id", "timestamp_start"),
    )


class KeptOriginal(Base):
    """The one machine-produced text a file keeps per kind.

    Written in the same transaction as the first correction or the first
    applied Refine window, before that write; deleted by a restore, by a
    stored machine result and by a purge. ``chunks_json`` / ``words_json``
    hold a transcript snapshot; ``text`` holds a picture's text.
    """

    __tablename__ = "kept_originals"

    file_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    # "transcript" | "picture_text"
    kind: Mapped[str] = mapped_column(String(16), primary_key=True)
    # "correction" | "refine"
    trigger: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(UTC)
    )

    text: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunks_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    words_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class PictureText(Base):
    """The text the OCR worker read from one picture, as one string."""

    __tablename__ = "picture_texts"

    file_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class PictureLines(Base):
    """Where each line of the OCR text sits in one picture."""

    __tablename__ = "picture_lines"

    file_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    lines_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class FollowupItem(Base):
    """A queued unit of work for the extraction follow-up worker.

    ``generation`` and ``expected_text`` are what make an item stale: a
    write that replaces the stored text, or a newer correction of the
    same utterance, makes the older item write nothing.
    """

    __tablename__ = "followup_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(String(12), nullable=False, index=True)
    # "transcript" | "picture_text"
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    # "utterance" | "keyword" | "picture" | "rebuild" | "restore"
    item_type: Mapped[str] = mapped_column(String(16), nullable=False)
    chunk_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    generation: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    expected_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    last_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(UTC)
    )

    __table_args__ = (
        Index("idx_followup_items_file", "file_id", "kind"),
    )


class FileInsight(Base):
    """Append-only history of AI-generated artefacts for a file.

    Each row is one Transformation output event (e.g. detailed_summary
    generation, user edit, revert, regenerate). Exactly one row per
    (file_id, kind) is ``status='active'`` at a time; older rows move
    to ``'superseded'``. See hako vdPrMz0_adP-3C6Ogkjds for the role
    definition — this table is the AI-output log layer, not a generic
    metadata change history.

    Lifecycle hooks:
    - ``files.purged`` webhook → rows for that file_id are deleted via
      ``_purge_file`` (same pattern as ``file_summaries`` /
      ``transcript_chunks``; no cross-DB FK).
    - Regenerate (``_delete_detailed_summary``) → rows for (file_id,
      kind) are deleted outright; history is discarded along with the
      body because the user explicitly asked for a clean slate.
    - Drive purge (policy flip) → inherits the per-file purge loop in
      ``purge_drive``.
    """

    __tablename__ = "file_insights"

    id: Mapped[str] = mapped_column(
        String(12), primary_key=True, default=generate_insight_id
    )
    file_id: Mapped[str] = mapped_column(String(12), nullable=False)

    # "detailed_summary" in Step 1. Reserved for future kinds:
    # "auto_tags", "key_questions", etc. Free-form string so adding a
    # new kind does not require a migration.
    kind: Mapped[str] = mapped_column(String(32), nullable=False)

    # Raw LLM output. Markdown for summaries, JSON string for tag
    # lists (when auto_tags migrates). Frontend / consumer decides how
    # to render based on ``kind``.
    content: Mapped[str] = mapped_column(Text, nullable=False)

    # JSON-encoded generation metadata: model, context_chars,
    # was_truncated, edited_at (for manual edits), reverted_from_manual
    # (for reverts), prompt_version (future). Never structured into
    # columns — the shape is kind-dependent and we do not query on it.
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # "active" | "superseded" | "invalidated"
    # Step 1 uses only active/superseded. ``invalidated_at`` + status
    # "invalidated" is reserved for chain-invalidation (transcript
    # refine → dependent insights) in a later step.
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="active"
    )

    # "intelligence" — generated by summaries worker or similar LLM run
    # "manual"       — user-edited content saved through edit endpoint
    # "knowledge"    — reserved for Knowledge-originated insights (future)
    created_by: Mapped[str] = mapped_column(String(32), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(UTC)
    )
    invalidated_at: Mapped[datetime | None] = mapped_column(
        DateTime, nullable=True
    )

    __table_args__ = (
        Index(
            "idx_file_insights_file_kind_status",
            "file_id", "kind", "status",
        ),
        Index("idx_file_insights_kind_status", "kind", "status"),
    )


class PickupProfile(Base):
    """Bookkeeping for one viewer's Pickup feed in one drive.

    Paired with the ``PickupItem`` rows that hold the feed itself. Kept
    separate so ``total`` and the checkpoint can be read without
    touching the items, which is what the endpoint does on every call.
    """

    __tablename__ = "pickup_profile"

    drive_id: Mapped[str] = mapped_column(String, primary_key=True)
    viewer_id: Mapped[str] = mapped_column(String(16), primary_key=True)

    #: Rows held for this viewer, so callers never count eligible files
    #: themselves — that would mean scanning every unopened file.
    total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    computed_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(UTC)
    )

    #: Hash of this viewer's own watched file_ids — used to skip
    #: recomputation when their history has not moved.
    watch_history_checkpoint: Mapped[str | None] = mapped_column(
        String(32), nullable=True
    )


class PickupItem(Base):
    """One row of a viewer's Pickup feed, in emission order.

    Replaces a JSON array documented as holding "up to 12 items": the
    feed is a few hundred rows and is paged, which an array in one
    column cannot serve.

    ``cluster_id`` and ``channel`` are not read by the UI. They are what
    lets "why did this appear?" be answered later without recomputing
    the profile, which the previous shape could not do at all.
    """

    __tablename__ = "pickup_item"

    drive_id: Mapped[str] = mapped_column(String, primary_key=True)
    viewer_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer, primary_key=True)

    file_id: Mapped[str] = mapped_column(String(12), nullable=False)
    cluster_id: Mapped[str] = mapped_column(String(64), nullable=False)
    channel: Mapped[str] = mapped_column(String(20), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)

    __table_args__ = (
        Index("idx_pickup_item_viewer", "drive_id", "viewer_id", "rank"),
    )


class PickupFeedLog(Base):
    """The top of each Pickup feed as it was stored, for measurement.

    One row per committed feed, appended by the worker, so accuracy can
    be scored afterwards against what a viewer was actually shown. Kept
    for 180 days; nothing serves it over an endpoint.
    """

    __tablename__ = "pickup_feed_log"

    drive_id: Mapped[str] = mapped_column(String, primary_key=True)
    viewer_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime, primary_key=True)

    profile_version: Mapped[int] = mapped_column(Integer, nullable=False)
    #: JSON array of the feed's first 40 file ids, in stored rank order.
    file_ids: Mapped[str] = mapped_column(Text, nullable=False)

    __table_args__ = (
        Index("idx_pickup_feed_log_computed_at", "computed_at"),
    )


class PickupNotInterested(Base):
    """A video its viewer told Pickup not to suggest in this drive.

    Separate from Continue's set-aside (``watch_history.dismissed_at``),
    which changes engagement: a mark leaves no trace in the profile and
    only keeps the file out of that viewer's feed. It stays a candidate
    for every other viewer and drive.
    """

    __tablename__ = "pickup_not_interested"

    drive_id: Mapped[str] = mapped_column(String, primary_key=True)
    viewer_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    file_id: Mapped[str] = mapped_column(String(12), primary_key=True)

    marked_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)


class PdfMarkdown(Base):
    """Markdown rendering of a PDF file produced by PyMuPDF4LLM.

    One row per indexed PDF. Generated during the text-content indexing
    step alongside chunk embeddings; exposed through a read-only API so
    the frontend can show a structured Markdown view of the document.

    ``extractor`` records which path produced the body:
    - ``"pymupdf4llm"``  Markdown-rich primary path.
    - ``"fitz_fallback"``  fitz raw-text fallback after PyMuPDF4LLM
      raised. The fallback is plain text rather than Markdown, so the
      indexing pipeline writes ``markdown=None`` (no row inserted) in
      that case. The literal is reserved here for forward compatibility
      and external readers that may persist plain-text bodies.

    The row is removed automatically when the corresponding
    ``indexed_files`` row goes away (FK ON DELETE CASCADE).
    """

    __tablename__ = "pdf_markdown"

    file_id: Mapped[str] = mapped_column(
        String(12),
        ForeignKey("indexed_files.file_id", ondelete="CASCADE"),
        primary_key=True,
    )
    markdown: Mapped[str] = mapped_column(Text, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False)
    extractor: Mapped[str] = mapped_column(String(32), nullable=False)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(UTC)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class DocumentSection(Base):
    """Title of one section of a sectioned document (an EPUB spine item).

    ``page`` is the 1-based section number that the file's chunks carry
    in their own ``page`` column. Only titled sections have a row.
    """

    __tablename__ = "document_sections"

    file_id: Mapped[str] = mapped_column(
        String(12),
        ForeignKey("indexed_files.file_id", ondelete="CASCADE"),
        primary_key=True,
    )
    page: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)


class JobRecord(Base):
    """Per-attempt history row for transcription / embedding / summary jobs.

    Spec ``2026-05-07-cloud-transcription-providers.md`` §"Schema 変更"
    introduces this table as the **fail-loud** persistence layer for
    asynchronous worker jobs. The previous design returned ``True`` from
    ``_index_whisper_sync`` even on provider error and silently flipped
    ``whisper_indexed=True``, which made operator-side failure
    observation impossible.

    Status lifecycle:

    * ``running``  — job claimed, work in progress
    * ``succeeded`` — provider returned data (or 0 segments for silent
      audio); worker committed transcript chunks
    * ``failed``   — provider raised an error or container restarted
      mid-job (startup hook flips orphaned ``running`` rows to
      ``failed`` with ``error_class="ContainerRestart"``)
    * ``skipped``  — Phase 2F: the file was never offered to a provider
      because its MIME type is not transcribable. ``provider=NULL``,
      ``error_class="UnsupportedMimeType"``, ``error_message="mime=..."``.
      Kept distinct from ``failed`` so retry-eligible failures can be
      filtered separately.

    ``error_class`` records the concrete exception name
    (``"TransientError"`` / ``"RateLimitError"`` / ``"FatalError"`` /
    ``"CircuitBreakerOpen"`` / ``"ContainerRestart"`` /
    ``"UnsupportedMimeType"``) so SQL queries can group failures
    without parsing the message body.

    ``provider`` is nullable so kinds without a provider (future
    embedding / summary jobs) can reuse the table.

    The FK targets ``indexed_files.file_id`` (the intelligence DB's
    canonical file table) — ``CASCADE`` cleans up history when the
    file is purged. ``index=True`` on ``file_id`` keeps the
    "all attempts for file X" lookup fast.
    """

    __tablename__ = "job_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(
        String(12),
        ForeignKey("indexed_files.file_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    # "transcription" | "embedding" | "summary" — free-form so adding
    # a new kind does not require a migration.
    job_kind: Mapped[str] = mapped_column(String, nullable=False)
    # Provider name (e.g. "whisper_local", "deepgram") for transcription
    # jobs; NULL for kinds that have no provider concept.
    provider: Mapped[str | None] = mapped_column(String, nullable=True)
    # "running" | "succeeded" | "failed" | "skipped".
    status: Mapped[str] = mapped_column(String, nullable=False)
    error_class: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        default=lambda: datetime.now(UTC),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        Index("idx_job_records_file_kind", "file_id", "job_kind"),
        Index("idx_job_records_status", "status"),
    )


class VideoVisualRun(Base):
    """One attempt to produce a complete visual index for a video file.

    Owned entirely by the intelligence addon (Video Visual Index design,
    2026-08-13). ``status`` lifecycle: ``queued`` -> ``running`` ->
    ``succeeded`` | ``partial`` | ``failed``, and a previously-active run
    additionally moves to ``superseded`` when a later run activates.
    ``is_active`` marks the run whose scenes the UI currently reads; at
    most one run per file may be active at a time (see the partial
    unique index below). See :class:`VideoVisualScene` for per-scene rows
    and the activation rules in ``app.workers.video_visual``.
    """

    __tablename__ = "video_visual_runs"

    id: Mapped[str] = mapped_column(
        String(20), primary_key=True, default=generate_video_visual_run_id
    )
    file_id: Mapped[str] = mapped_column(
        String(12),
        ForeignKey("indexed_files.file_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # "queued" | "running" | "succeeded" | "partial" | "failed" | "superseded"
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    # "manual" (priority 100) or "on_index" (priority 0) — execution
    # provenance, not a user identity.
    requested_by: Mapped[str] = mapped_column(String(16), nullable=False)
    priority: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    vision_model: Mapped[str] = mapped_column(String, nullable=False)
    pipeline_version: Mapped[int] = mapped_column(Integer, nullable=False)
    # Hash of the ordered candidate embedding IDs + timestamps this run
    # selected from. Rebuilding scene CLIP changes it, making a stale
    # visual result detectable without storing vectors twice.
    candidate_fingerprint: Mapped[str] = mapped_column(String, nullable=False)
    selected_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    completed_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    succeeded_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    failed_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    error_class: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=lambda: datetime.now(UTC)
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    __table_args__ = (
        Index("idx_video_visual_runs_file", "file_id", "created_at"),
        # At most one active run per file. SQLite partial unique index —
        # inactive/superseded runs are unconstrained so history accumulates
        # freely while activation stays exclusive.
        Index(
            "uq_video_visual_active_file",
            "file_id",
            unique=True,
            sqlite_where=text("is_active = 1"),
        ),
    )


class VideoVisualScene(Base):
    """One selected representative scene within a :class:`VideoVisualRun`.

    ``clip_embedding_id`` traces back to the scene-CLIP ``Embedding`` row
    the candidate was selected from (not a foreign key — CLIP embeddings
    can be purged/rebuilt independently and a dangling reference here is
    harmless, it just means the source frame vector is no longer
    available for future re-selection). ``status`` lifecycle: ``pending``
    -> ``running`` -> ``succeeded`` | ``failed``.
    """

    __tablename__ = "video_visual_scenes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(20),
        ForeignKey("video_visual_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ordering: Mapped[int] = mapped_column(Integer, nullable=False)
    clip_embedding_id: Mapped[str] = mapped_column(String(32), nullable=False)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    # The section this scene represents; null when only the frame time is known.
    section_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    section_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    # "pending" | "running" | "succeeded" | "failed"
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="pending", server_default="pending"
    )
    # "slide" | "screen" | "person" | "demonstration" | "environment" |
    # "object" | "action" | "other" — omitted by the model when uncertain.
    scene_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    scene_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    # Legacy pipeline-v1 payload. Kept in storage so upgrades do not
    # destroy existing results; new generation and API responses use
    # ``scene_label`` instead.
    visual_description: Mapped[str | None] = mapped_column(Text, nullable=True)
    visible_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Selected mechanically by timestamp overlap, never copied from model
    # output (see design doc §7.1).
    transcript_excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempt_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    error_class: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "run_id", "ordering", name="uq_video_visual_scenes_run_ordering"
        ),
        Index("idx_video_visual_scenes_run_order", "run_id", "ordering"),
    )


class VideoFrameText(Base):
    """One chunk of text read from a video's frames (SPEC-ADDON-066).

    A segment is chunked at the extractor's defaults; each chunk keeps the
    segment's start and end so find, search and Ask can seek to it.
    """

    __tablename__ = "video_frame_texts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(String(12), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    __table_args__ = (
        UniqueConstraint(
            "file_id", "chunk_index", name="uq_video_frame_texts_file_chunk"
        ),
    )


class VideoFrameLines(Base):
    """Where each line of one video frame-text segment sits on its frame."""

    __tablename__ = "video_frame_lines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(String(12), nullable=False)
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    lines_json: Mapped[str] = mapped_column(Text, nullable=False)
    #: Pixel width and height of the image the quads were normalised by, for
    #: the frame that opened the segment; NULL when that size is not stored.
    frame_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frame_height: Mapped[int | None] = mapped_column(Integer, nullable=True)

    __table_args__ = (
        UniqueConstraint(
            "file_id", "segment_index", name="uq_video_frame_lines_file_segment"
        ),
        Index("idx_video_frame_lines_file", "file_id"),
    )


class VideoFrameScan(Base):
    """A video's per-second difference hashes and picture sizes.

    Each row holds ``seconds`` entries: the 256 comparison bits of that
    second's picture, packed most significant bit first as ``numpy.packbits``
    does, and the byte size of that picture as a quality-75 JPEG.
    """

    __tablename__ = "video_frame_scans"

    file_id: Mapped[str] = mapped_column(String(12), primary_key=True)
    version: Mapped[int] = mapped_column(
        Integer, nullable=False, default=1, server_default="1"
    )
    seconds: Mapped[int] = mapped_column(Integer, nullable=False)
    hashes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    sizes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(UTC)
    )


class PdfPageOcrText(Base):
    """The OCR text stored for a scanned PDF page (SPEC-ADDON-069)."""

    __tablename__ = "pdf_page_ocr_texts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    file_id: Mapped[str] = mapped_column(String(12), nullable=False, index=True)
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    __table_args__ = (
        UniqueConstraint("file_id", "page", name="uq_pdf_page_ocr_texts_file_page"),
    )
