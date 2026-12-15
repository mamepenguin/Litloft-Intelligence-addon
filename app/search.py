"""Hybrid search logic: vector similarity + keyword matching.

Combines semantic vector search with traditional keyword matching
to provide high-quality search results ranked by combined score.
Results are grouped at file level with segment timestamps.
"""

import json
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from sqlalchemy import text as sql_text

from app.config import settings
from concurrent.futures import ThreadPoolExecutor

from app.database import get_search_db, get_search_db_read, get_search_engine, validate_vector_table
from app.document_sections import EPUB_MIME, load_section_titles
from app.embedding_lookup import embeddings_by_id, files_by_id
from app.exact_search import _ascii_lower
from app.extractors.base import ContentExtractor
from app.file_kind import apply_kind_filter
from app.models import Embedding, IndexedFile, TranscriptChunk
from app.workers.clip import embed_text_clip
from app.workers.embedder import embed_query
from app.workers.whisper import LOFT_MIME
from app.vec_partition import (
    FRAME_TABLE,
    FRAME_TEXT,
    TEXT_PARTITIONS,
    derived_partition,
    frame_knn,
    frame_text_row_sql,
    frames_moved,
    is_clip_drive_keyed,
    is_frame_text_split,
    is_text_drive_keyed,
    read_frame_vectors,
    read_vectors,
)

if TYPE_CHECKING:
    from app.rag.query_transform import RequiredTerm

logger = logging.getLogger(__name__)

# Time window for grouping co-located matches (seconds)
SEGMENT_GROUP_WINDOW = 30

# Search mode:
# - "precision": tuned for human-facing search UI. Uses cosine combiner,
#   strict thresholds, narrow cutoffs. Default.
# - "recall": tuned for RAG / Ask pipeline. LLM can tolerate noise, so
#   we widen thresholds, relax cutoffs, rebalance channel weights toward
#   transcript/text-content (LLM-quotable sources) and downweight CLIP
#   (since the LLM only sees BLIP captions, not raw image bytes).
#   Uses the weighted RRF combiner.
SearchMode = Literal["precision", "recall"]


@dataclass(frozen=True)
class _RecallParams:
    """Threshold + weight overrides for recall (RAG) mode.

    Kept as a frozen dataclass so the recall knobs live in one place.
    Not exposed to config: these values are empirically chosen for the
    LLM's tolerance of noisy candidates and are not meant to be tuned
    by end users the way precision-mode thresholds are.
    """

    # Vector thresholds — looser than precision defaults so borderline
    # true-positives are not dropped at the channel level before RRF
    # has a chance to reinforce them across channels.
    min_score_text: float = 0.75
    score_gap_threshold: float = 0.0  # disabled — flat-set rejection off
    score_cutoff_margin: float = 0.15
    # Combined-score ratio cutoff — applied after RRF fusion.
    # Much more permissive than the precision default so the top_k=5
    # window keeps borderline candidates the LLM might cite.
    score_cutoff_ratio: float = 0.2
    # RRF channel weights. transcript/text_content upweighted because
    # they produce direct quotations the LLM can cite. CLIP downweighted
    # because the LLM receives BLIP captions at best (never raw pixels).
    rrf_weight_text: float = 1.0
    rrf_weight_keyword: float = 1.0
    rrf_weight_transcript_keyword: float = 1.5
    rrf_weight_text_content_keyword: float = 1.5
    rrf_weight_clip: float = 0.2
    # SIRA-style LLM-expanded retrieval keywords (fts_retrieval_keywords).
    # Slightly below other keyword channels because the hits are tier-3
    # (LLM-generated, not first-source) — they should reinforce real
    # signals rather than dominate them on their own. Operators who
    # observe the LLM producing low-quality expansions can dial this to
    # 0 to drop the channel without touching the on_index data.
    rrf_weight_retrieval_keywords: float = 0.8


_RECALL_PARAMS = _RecallParams()


def _recall_clip_enabled() -> bool:
    """Return True when CLIP ranking should participate in recall mode.

    In recall mode the CLIP channel is skipped entirely when BLIP is
    disabled, because without BLIP captions there is nothing readable
    the LLM can quote from an image match — the CLIP hit would just
    steal a top_k slot from a text candidate the LLM could actually use.
    """
    blip = getattr(settings.models, "blip", "") or ""
    return bool(blip.strip())


def _l2_to_cosine_similarity(distance: float) -> float:
    """Convert L2 distance to cosine similarity for normalized vectors.

    For L2-normalized vectors: L2² = 2 - 2·cos(θ)
    Therefore: cos(θ) = 1 - L2²/2

    Args:
        distance: L2 (Euclidean) distance from sqlite-vec.

    Returns:
        Cosine similarity in range [-1, 1].
    """
    return 1.0 - (distance * distance) / 2.0


@dataclass(frozen=True)
class MatchInfo:
    """A single matching segment within a file."""

    match_type: str  # "metadata", "transcript", "clip", "text_content"
    text: str
    score: float
    timestamp_start: float | None = None
    timestamp_end: float | None = None
    page: int | None = None
    chunk_index: int | None = None
    # ``chunk_index`` is a text-chunk index only: ``rag/context.py`` reads it as
    # an ``fts_text_content`` index, so a transcript chunk's index goes here.
    transcript_chunk_index: int | None = None
    channel: Literal["vector", "keyword"] | None = None
    # The FTS row's whole stored text behind the 200-character ``text``; a
    # vector match has none.
    full_text: str | None = None


@dataclass(frozen=True)
class SearchPassage:
    """One place inside a file that a search matched."""

    kind: Literal[
        "utterance", "scene", "section", "page", "picture_text", "text",
        "screen_text",
    ]
    start: float | None
    end: float | None
    page: int | None
    section: int | None
    section_title: str | None
    chunk_index: int | None
    text: str
    score: float
    keyword: bool
    highlight_terms: tuple[str, ...]
    frame_url: str | None
    # The line a keyword frame-text match falls on, the fractions of that line
    # it covers, and the large frame the line can be cropped out of.
    line_box: list[float] | None = None
    line_match: list[float] | None = None
    line_frame_url: str | None = None


@dataclass(frozen=True)
class SegmentGroup:
    """A group of matches within the same time range."""

    time_range: tuple[float, float] | None
    matches: tuple[MatchInfo, ...]


@dataclass(frozen=True)
class SearchResult:
    """A file-level search result with grouped segment matches."""

    file_id: str
    drive: str
    filename: str
    file_type: str
    score: float
    match_types: tuple[str, ...]
    segments: tuple[SegmentGroup, ...]
    mime_type: str | None = None
    # ``(page, title)`` for the matched sections of a sectioned document.
    section_titles: tuple[tuple[int, str], ...] = ()
    # ``None`` when the caller did not ask for passages; an empty tuple means
    # the file matched somewhere no passage describes.
    passages: tuple[SearchPassage, ...] | None = None


@dataclass(frozen=True)
class SearchResponse:
    """Complete search response."""

    results: tuple[SearchResult, ...]
    total: int
    indexed_files: int
    service_version: str


def empty_search_response() -> SearchResponse:
    """An answer with no results, for a filter scope that names no file."""
    with get_search_db_read() as session:
        indexed_count = session.query(IndexedFile).filter(
            IndexedFile.active.is_(True)
        ).count()
    return SearchResponse(
        results=(),
        total=0,
        indexed_files=indexed_count,
        service_version=settings.service_version,
    )


def search(
    query: str,
    limit: int | None = None,
    file_type: str | None = None,
    drive: str | None = None,
    *,
    mode: SearchMode = "precision",
    semantic_query: str | None = None,
    file_id_scope: list[str] | None = None,
    required: "tuple[RequiredTerm, ...] | None" = None,
    include_scene_clip: bool = False,
    file_id_constraint: list[str] | None = None,
    passages: bool = False,
) -> SearchResponse:
    """Execute a hybrid search query.

    Performs vector similarity search across text and CLIP embeddings,
    combines with keyword matching, and returns file-level results.

    Args:
        query: The search query string.
        limit: Maximum number of results.
        file_type: Optional file type filter.
        drive: Optional drive name filter.
        mode: "precision" (default, human-facing UI) uses the weighted
            cosine combiner with strict thresholds; "recall" (RAG /
            Ask pipeline) uses RRF with loosened thresholds and
            rebalanced channel weights. See SearchMode docstring and
            the RAG redesign spec for rationale.
        file_id_scope: Optional allow-list of file_ids. When provided,
            results outside this set are dropped before ranking
            cutoffs are applied. Used by hierarchical RAG (Stage 2)
            to scope chunk-level retrieval to the Stage 1 shortlist.
            ``None`` disables the filter; an empty list short-circuits
            to zero results.
        required: Optional tuple of ``RequiredTerm`` from the structured
            query transform. Each term contributes an OR-of-aliases
            FTS clause; the running intersection across terms narrows
            the effective ``file_id_scope`` so every retrieval channel
            ranks only among files that pass the hard filter. ``None``
            (default) is the legacy behaviour. An empty tuple is also
            no-op so callers do not have to special-case the
            "transform succeeded but found no required terms" path.
        include_scene_clip: When ``False`` (default), CLIP retrieval
            is restricted to ``embedding_type="clip_thumbnail"`` (the
            "video about X" / 1-frame route, spec
            2026-05-02-thumbnail-clip-default-shallow-search.md). When
            ``True``, scene-frame ``embedding_type="clip"`` rows are
            unioned in — the explicit "scene with X" / "シーン検索"
            toggle. The toggle is meant for cases where the user
            specifically wants to find a moment inside a long video
            rather than a video whose subject matches the query.
        file_id_constraint: Optional allow-list of file_ids applied inside
            every retrieval channel, so candidate limits, score
            normalisation and relative cutoffs see in-scope rows only.
            The search UI's ``filter`` sets it; ``file_id_scope`` remains
            the post-filter for Ask and Find. ``None`` disables it; an
            empty list answers zero results without embedding the query.
        passages: When ``True``, each result also describes the places its
            matches point at. Off by default so Ask and Find pay nothing.

    Returns:
        SearchResponse with ranked results.
    """
    search_config = settings.search
    effective_limit = min(
        limit or search_config.default_limit,
        search_config.max_limit,
    )
    candidates = search_config.rrf_candidates
    # The cosine cutoff, not the candidate depth, ends a precision image list,
    # so the depth has to reach as far as the caller asked to see. Scene search
    # and recall mode keep the fixed candidate window.
    clip_depth = (
        max(effective_limit, candidates)
        if mode == "precision" and not include_scene_clip
        else candidates
    )

    # Required-keyword hard filter (Phase 2 of the structured retriever).
    # Computed before any retrieval channel runs so the filter narrows
    # the ranking pool, not just the final ordering. ``None`` from the
    # filter means "no usable required terms" — leave file_id_scope
    # alone. An empty set means the hard filter dropped everything;
    # we feed [] into _build_results which short-circuits to no results
    # without firing vector / RRF work pointlessly.
    required_passing_ids: set[str] = set()
    if required:
        filtered = _required_keyword_filter(required)
        if filtered is not None:
            required_passing_ids = set(filtered)
            if file_id_scope is None:
                file_id_scope = list(required_passing_ids)
            else:
                file_id_scope = list(set(file_id_scope) & required_passing_ids)
            if not file_id_scope:
                # Hard filter dropped everything. Skip retrieval and
                # return an empty response immediately. The caller
                # (retriever) is responsible for triggering the Tier 3
                # fallback (re-search with required=None).
                with get_search_db_read() as session:
                    indexed_count = session.query(IndexedFile).filter(
                        IndexedFile.active.is_(True)
                    ).count()
                return SearchResponse(
                    results=(),
                    total=0,
                    indexed_files=indexed_count,
                    service_version=settings.service_version,
                )

    if file_id_constraint is not None:
        if not file_id_constraint:
            return empty_search_response()
        # ``_build_results`` measures its ratio cutoff over the ids it is
        # given, so the channel constraint also becomes its post-filter.
        if file_id_scope is None:
            file_id_scope = list(file_id_constraint)

    # Generate query embeddings. ``semantic_query`` is the natural-language
    # phrasing used for vector channels, which benefit from full context
    # (question form, particles, etc.). ``query`` is used unchanged for
    # keyword/FTS channels, which benefit from noise-free tokens. When the
    # caller does not pass ``semantic_query`` they get the legacy behaviour
    # of the same string driving both (suitable for direct UI input).
    effective_semantic = semantic_query if semantic_query is not None else query
    text_vector = embed_query(effective_semantic)
    clip_vector = _safe_clip_embed(effective_semantic)

    # Five retrieval systems, each returning top-N candidates.
    # Mode is threaded into the vector channels because their per-channel
    # thresholds differ between precision and recall. Keyword channels
    # are threshold-free so they do not need the mode argument.
    # In recall mode, skip CLIP retrieval entirely when BLIP is disabled —
    # without BLIP captions the LLM cannot read the image, so CLIP hits
    # are candidate-slot noise. See _recall_clip_enabled() docstring.
    skip_clip = mode == "recall" and not _recall_clip_enabled()

    # Six retrieval channels run concurrently. Each opens its own
    # get_search_db_read() session (no write lock) and its own
    # engine.connect() handle. WAL mode allows parallel readers.
    # The retrieval_keywords channel is intentionally additive: a fresh
    # DB without Phase 1 data simply returns [] and contributes nothing.
    with ThreadPoolExecutor(max_workers=6) as _pool:
        _f_text = _pool.submit(
            _vector_search_text, text_vector, candidates,
            mode=mode, file_id_constraint=file_id_constraint, drive=drive,
        )
        _f_clip = (
            _pool.submit(
                _vector_search_clip, clip_vector, clip_depth,
                mode=mode, include_scene_clip=include_scene_clip, drive=drive,
                file_id_constraint=file_id_constraint,
            )
            if clip_vector is not None and not skip_clip
            else None
        )
        _f_kw = _pool.submit(
            _keyword_search, query, candidates,
            file_id_constraint=file_id_constraint, drive=drive,
        )
        _f_tr = _pool.submit(
            _keyword_search_transcripts, query, candidates,
            file_id_constraint=file_id_constraint, drive=drive,
        )
        _f_tc = _pool.submit(
            _keyword_search_text_content, query, candidates,
            file_id_constraint=file_id_constraint, drive=drive,
        )
        _f_rk = _pool.submit(
            _keyword_search_retrieval_keywords, query, candidates,
            file_id_constraint=file_id_constraint, drive=drive,
        )

        text_matches = _f_text.result()
        clip_matches = _f_clip.result() if _f_clip is not None else []
        keyword_matches = _f_kw.result()
        transcript_keyword_matches = _f_tr.result()
        text_content_keyword_matches = _f_tc.result()
        retrieval_keyword_matches = _f_rk.result()

    if mode == "recall":
        # Weighted RRF with recall-tuned channel weights. We drop the
        # CLIP channel weight to near-zero (or zero if BLIP disabled)
        # and upweight transcript/text_content because those are the
        # only channels the LLM can directly quote from.
        file_scores = _combine_scores_rrf(
            text_matches=text_matches,
            clip_matches=clip_matches,
            keyword_matches=keyword_matches,
            transcript_keyword_matches=transcript_keyword_matches,
            text_content_keyword_matches=text_content_keyword_matches,
            retrieval_keyword_matches=retrieval_keyword_matches,
            k=search_config.rrf_k,
            recall_params=_RECALL_PARAMS,
            include_clip=not skip_clip,
        )
    else:
        # Precision: existing weighted cosine combiner.
        file_scores = _combine_scores_cosine(
            text_matches=text_matches,
            clip_matches=clip_matches,
            keyword_matches=keyword_matches,
            transcript_keyword_matches=transcript_keyword_matches,
            text_content_keyword_matches=text_content_keyword_matches,
            retrieval_keyword_matches=retrieval_keyword_matches,
        )

    # Required-pass floor: any file that survived the hard filter but
    # did not surface in any other channel still needs to appear in
    # the result list — otherwise the AND-joined keyword path can drop
    # a Latin proper-noun-only file (e.g. "ViT" mentioned in the doc
    # but no other query term) even though it is the canonical answer
    # to the user's question. We synthesize a small floor score so
    # such files rank below genuine multi-channel hits but still
    # survive the dynamic cutoff downstream.
    if required_passing_ids:
        # The floor must clear the dynamic cutoff in ``_build_results``
        # (``top_score * cutoff_ratio``) — otherwise the entry is
        # added here and immediately discarded. A small buffer above
        # the cutoff guarantees survival without nudging the floor
        # high enough to outrank low-scoring real hits.
        if mode == "recall":
            cutoff_ratio = _RECALL_PARAMS.score_cutoff_ratio
        else:
            cutoff_ratio = settings.search.score_cutoff_ratio
        top_real_score = max(
            (fs.combined_score for fs in file_scores.values()),
            default=0.0,
        )
        # When no other channel produced anything, top_real_score is
        # 0; pick a small absolute fallback so the synthetic entries
        # at least make it into the result list.
        floor_buffer = 0.01  # 1% of top-or-1.0 buffer
        synthetic_floor = max(
            top_real_score * (cutoff_ratio + floor_buffer),
            0.001,
        )
        for fid in required_passing_ids:
            if fid in file_scores:
                continue
            file_scores[fid] = _FileScore(
                file_id=fid,
                combined_score=synthetic_floor,
                matches=[],
                match_types={"required"},
            )

    # Apply filters and build results
    results = _build_results(
        file_scores=file_scores,
        file_type=file_type,
        drive=drive,
        limit=effective_limit,
        mode=mode,
        file_id_scope=file_id_scope,
        passages=passages,
        query=query,
    )

    # Get total indexed count
    with get_search_db_read() as session:
        indexed_count = session.query(IndexedFile).filter(
            IndexedFile.active.is_(True)
        ).count()

    return SearchResponse(
        results=tuple(results),
        total=len(results),
        indexed_files=indexed_count,
        service_version=settings.service_version,
    )


def _safe_clip_embed(query: str) -> np.ndarray | None:
    """Attempt CLIP text embedding, returning None on failure.

    Args:
        query: The search query.

    Returns:
        CLIP embedding vector or None.
    """
    try:
        return embed_text_clip(query)
    except Exception as e:
        logger.warning("CLIP text embedding failed: %s", e)
        return None


#: A scope with at most this many rows of a vector table is ranked exactly;
#: above it the KNN is widened instead, because one read per row stops being
#: cheap. Matches the size ``/search/images`` already reads in one request.
_SCOPE_EXACT_ROWS = 20_000
#: sqlite-vec refuses a KNN ``k`` above 4096.
_SCOPE_FETCH_MAX = 4096
_SCOPE_FETCH_FACTORS = (4, 16, 64)


def _scope_type_sql(
    allowed_types: tuple[str, ...] | None,
    excluded_types: tuple[str, ...],
) -> tuple[str, dict[str, str]]:
    """The ``embedding_type`` predicates a scoped channel reads, and their params."""
    parts: list[str] = []
    params: dict[str, str] = {}
    if allowed_types is not None:
        names = []
        for i, value in enumerate(allowed_types):
            key = f"allowed_{i}"
            params[key] = value
            names.append(f":{key}")
        parts.append("(" + " OR ".join(f"embedding_type = {n}" for n in names) + ")")
    for i, value in enumerate(excluded_types):
        key = f"excluded_{i}"
        params[key] = value
        parts.append(f"embedding_type != :{key}")
    return "".join(f" AND {part}" for part in parts), params


def _scoped_vector_rows(
    engine,
    *,
    table: str,
    vec_bytes: bytes,
    limit: int,
    scope: list[str],
    knn_sql: str,
    allowed_types: tuple[str, ...] | None = None,
    excluded_types: tuple[str, ...] = (),
    exclude_frame_text: bool = False,
) -> list[tuple[str, float]]:
    """The scope's nearest ``limit`` rows of ``table``, as ``(id, distance)``.

    Up to ``_SCOPE_EXACT_ROWS`` scope rows are read by id and ranked exactly,
    so a narrow scope is never crowded out by nearer rows outside it. Above
    that the unconstrained KNN is widened, keeping in-scope rows until
    ``limit`` survives or the table is exhausted.

    ``exclude_frame_text`` leaves a video's ``text_content`` rows out of both
    the count and either read: their vectors are not this channel's evidence.
    """
    scope_json = json.dumps(scope)
    type_sql, type_params = _scope_type_sql(allowed_types, excluded_types)
    type_params = {"table": table, **type_params}
    frame_sql = ""
    if exclude_frame_text:
        frame_sql = " AND NOT " + frame_text_row_sql("embeddings")

    with engine.connect() as conn:
        count = conn.execute(
            sql_text(
                "SELECT COUNT(*) FROM embeddings WHERE "
                "file_id IN (SELECT value FROM json_each(:scope)) "
                "AND vector_table = :table" + type_sql + frame_sql
            ),
            {"scope": scope_json, **type_params},
        ).scalar_one()

    if count <= _SCOPE_EXACT_ROWS:
        with engine.connect() as conn:
            embedding_ids = [
                row[0]
                for row in conn.execute(
                    sql_text(
                        "SELECT id FROM embeddings WHERE "
                        "file_id IN (SELECT value FROM json_each(:scope)) "
                        "AND vector_table = :table" + type_sql + frame_sql
                    ),
                    {"scope": scope_json, **type_params},
                ).fetchall()
            ]
        scored: list[tuple[float, str]] = []
        query_vector = np.frombuffer(vec_bytes, dtype=np.float32)
        with engine.connect() as conn:
            stored = read_vectors(conn, table, embedding_ids)
        if stored:
            matrix = np.stack(
                [np.frombuffer(blob, dtype=np.float32) for blob in stored.values()]
            )
            distances = np.linalg.norm(matrix - query_vector, axis=1)
            scored.extend(zip(distances.tolist(), stored))
        scored.sort(key=lambda item: item[0])
        return [(embedding_id, distance) for distance, embedding_id in scored[:limit]]

    sizes = sorted(
        {min(limit * factor, _SCOPE_FETCH_MAX) for factor in _SCOPE_FETCH_FACTORS}
        | {_SCOPE_FETCH_MAX}
    )
    kept: list[tuple[str, float]] = []
    for asked in sizes:
        with engine.connect() as conn:
            rows = conn.execute(
                sql_text(knn_sql), {"vec": vec_bytes, "limit": asked}
            ).fetchall()
        if not rows:
            return []
        with engine.connect() as conn:
            found = embeddings_by_id(
                conn,
                (row[0] for row in rows),
                Embedding.id,
                Embedding.file_id,
                Embedding.vector_table,
                Embedding.embedding_type,
            )
            in_scope = set(scope)
            visible_rows = [
                (emb_id, file_id, etype)
                for emb_id, file_id, vector_table, etype in found
                if file_id in in_scope
                and vector_table == table
                and (allowed_types is None or etype in allowed_types)
                and etype not in excluded_types
            ]
            if exclude_frame_text:
                file_types = dict(
                    files_by_id(
                        conn,
                        {file_id for _, file_id, _ in visible_rows},
                        IndexedFile.file_id,
                        IndexedFile.file_type,
                    )
                )
                visible_rows = [
                    (emb_id, file_id, etype)
                    for emb_id, file_id, etype in visible_rows
                    if derived_partition(etype, file_types.get(file_id)) != FRAME_TEXT
                ]
            visible = {emb_id for emb_id, _, _ in visible_rows}
        kept = [(row[0], row[1]) for row in rows if row[0] in visible][:limit]
        if len(kept) >= limit or len(rows) < asked:
            break
    return kept


def _scene_neighbours(
    engine,
    query_vector: np.ndarray,
    vec_bytes: bytes,
    asked: int,
    drive: str | None,
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """The moved scene path's thumbnail and frame KNN legs as scored rows."""
    sql = (
        "SELECT embedding_id, distance FROM vec_clip "
        "WHERE vector MATCH :vec AND k = :limit "
        "AND embedding_type = 'clip_thumbnail'"
    )
    params: dict = {"vec": vec_bytes, "limit": asked}
    if drive is not None:
        sql += " AND drive = :drive"
        params["drive"] = drive
    with engine.connect() as conn:
        thumbnail_rows = conn.execute(sql_text(sql), params).fetchall()
        frames = frame_knn(conn, query_vector, asked, drive)
    thumbnails = [
        (row[0], _l2_to_cosine_similarity(row[1])) for row in thumbnail_rows
    ]
    return thumbnails, frames


def _scoped_scene_rows(
    engine,
    query_vector: np.ndarray,
    vec_bytes: bytes,
    limit: int,
    scope: list[str],
    drive: str | None,
) -> list[tuple[str, float]]:
    """The scope's best thumbnails and scene frames of either home, as ``(id, score)``.

    Up to ``_SCOPE_EXACT_ROWS`` scope rows are read by id and ranked exactly.
    Above that the thumbnail and frame legs are widened, keeping their in-scope
    rows, until ``limit`` survive or both legs are exhausted.
    """
    scope_json = json.dumps(scope)
    with engine.connect() as conn:
        count = conn.execute(
            sql_text(
                "SELECT COUNT(*) FROM embeddings WHERE "
                "file_id IN (SELECT value FROM json_each(:scope)) "
                "AND embedding_type IN ('clip', 'clip_thumbnail')"
            ),
            {"scope": scope_json},
        ).scalar_one()

    if count <= _SCOPE_EXACT_ROWS:
        with engine.connect() as conn:
            homes = conn.execute(
                sql_text(
                    "SELECT id, vector_table FROM embeddings WHERE "
                    "file_id IN (SELECT value FROM json_each(:scope)) "
                    "AND embedding_type IN ('clip', 'clip_thumbnail')"
                ),
                {"scope": scope_json},
            ).fetchall()
            stored = {
                **read_frame_vectors(
                    conn,
                    [emb_id for emb_id, home in homes if home == FRAME_TABLE],
                ),
                **read_vectors(
                    conn, "vec_clip",
                    [emb_id for emb_id, home in homes if home == "vec_clip"],
                ),
            }
        q = np.asarray(query_vector, dtype=np.float32)
        scored = [
            (
                embedding_id,
                float(
                    1.0
                    - float(np.sum((q - np.frombuffer(blob, dtype=np.float32)) ** 2))
                    / 2.0
                ),
            )
            for embedding_id, blob in stored.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:limit]

    sizes = sorted(
        {min(limit * factor, _SCOPE_FETCH_MAX) for factor in _SCOPE_FETCH_FACTORS}
        | {_SCOPE_FETCH_MAX}
    )
    in_scope = set(scope)
    kept: list[tuple[str, float]] = []
    for asked in sizes:
        thumbnails, frames = _scene_neighbours(
            engine, query_vector, vec_bytes, asked, drive,
        )
        with engine.connect() as conn:
            found = embeddings_by_id(
                conn,
                (emb_id for emb_id, _ in (*thumbnails, *frames)),
                Embedding.id,
                Embedding.file_id,
            )
            visible = {emb_id for emb_id, file_id in found if file_id in in_scope}
        merged = [
            (emb_id, score)
            for emb_id, score in (*thumbnails, *frames)
            if emb_id in visible
        ]
        merged.sort(key=lambda item: (-item[1], item[0]))
        kept = merged[:asked][:limit]
        if len(kept) >= limit or (
            len(thumbnails) < asked and len(frames) < asked
        ):
            break
    return kept


@dataclass
class _VectorMatch:
    """Internal vector search match."""

    embedding_id: str
    file_id: str
    score: float
    embedding_type: str
    content_preview: str
    timestamp_start: float | None
    timestamp_end: float | None
    page: int | None = None
    chunk_index: int | None = None


def _vector_search_text(
    query_vector: np.ndarray,
    limit: int,
    *,
    mode: SearchMode = "precision",
    include_video_visual_scene: bool = False,
    file_id_constraint: list[str] | None = None,
    drive: str | None = None,
) -> list[_VectorMatch]:
    """Search the text vector table for similar embeddings.

    Applies three filtering stages:
    1. Absolute threshold (min_score_text): discard low-similarity matches
    2. Score gap analysis: if scores are flat (no standout), discard all
    3. Margin cutoff: keep only matches within margin of top score

    In ``mode="recall"``, all three thresholds are loosened: the absolute
    threshold drops from 0.85 to 0.75, the gap check is disabled, and
    the margin cutoff widens from 0.05 to 0.15. This is to avoid
    dropping borderline true-positives before the RAG LLM sees them.

    Args:
        query_vector: Query embedding vector.
        limit: Maximum results.
        mode: precision (default) or recall.
        include_video_visual_scene: When ``False`` (default),
            ``embedding_type="video_visual_scene"`` rows are excluded
            from this channel (design doc "Video Visual Index" §8): a
            long video must not rank as being "about" an object merely
            because it appears in one incidental scene, so scene-level
            evidence is excluded from default file search / shallow Ask
            and reserved for explicit scene search / file-scoped
            retrieval (a future caller opts in here).
        file_id_constraint: Optional allow-list of file_ids. When set, only
            this scope's rows are ranked, and the flat-set gap and CV
            checks are skipped: a narrow scope is flat by construction.

    Returns:
        List of vector matches.
    """
    engine = get_search_engine()
    vec_bytes = query_vector.tobytes()

    with engine.connect() as conn:
        split = is_frame_text_split(conn)

    # ``k`` applies to each partition, so each text partition contributes its
    # own nearest ``limit`` rows; the merge below cuts the total.
    if split:
        partitions = tuple(TEXT_PARTITIONS) + (
            ("video_visual_scene",) if include_video_visual_scene else ()
        )
        names = ", ".join(f"'{part}'" for part in partitions)
        knn_sql = (
            "SELECT embedding_id, distance "
            "FROM vec_text "
            "WHERE vector MATCH :vec AND k = :limit "
            f"AND embedding_type IN ({names}) "
            "ORDER BY distance"
        )
        keyed_knn_sql = (
            "SELECT embedding_id, distance "
            "FROM vec_text "
            "WHERE vector MATCH :vec AND k = :limit "
            f"AND embedding_type IN ({names}) "
            "AND drive = :drive "
            "ORDER BY distance"
        )
    else:
        knn_sql = (
            "SELECT embedding_id, distance "
            "FROM vec_text "
            "WHERE vector MATCH :vec "
            "ORDER BY distance "
            "LIMIT :limit"
        )
        keyed_knn_sql = (
            "SELECT embedding_id, distance "
            "FROM vec_text "
            "WHERE vector MATCH :vec "
            "AND drive = :drive "
            "ORDER BY distance "
            "LIMIT :limit"
        )

    if file_id_constraint is not None:
        rows = _scoped_vector_rows(
            engine,
            table="vec_text",
            vec_bytes=vec_bytes,
            limit=limit,
            scope=file_id_constraint,
            excluded_types=(
                () if include_video_visual_scene else ("video_visual_scene",)
            ),
            knn_sql=knn_sql,
            exclude_frame_text=True,
        )
    else:
        with engine.connect() as conn:
            if drive is not None and is_text_drive_keyed(conn):
                rows = conn.execute(
                    sql_text(keyed_knn_sql),
                    {"vec": vec_bytes, "limit": limit, "drive": drive},
                ).fetchall()
            else:
                rows = conn.execute(
                    sql_text(knn_sql),
                    {"vec": vec_bytes, "limit": limit},
                ).fetchall()

    if not rows:
        return []

    with get_search_db_read() as session:
        found = (
            session.query(Embedding, IndexedFile.file_type)
            .outerjoin(IndexedFile, IndexedFile.file_id == Embedding.file_id)
            .filter(Embedding.id.in_([row[0] for row in rows]))
            .all()
        )
    embeddings = {emb.id: emb for emb, _ in found}
    frame_text_ids = {
        emb.id
        for emb, file_type in found
        if derived_partition(emb.embedding_type, file_type) == FRAME_TEXT
    }
    kept = sorted(
        ((row[0], row[1]) for row in rows if row[0] not in frame_text_ids),
        key=lambda item: item[1],
    )[:limit]
    if not kept:
        return []

    distances = {embedding_id: distance for embedding_id, distance in kept}

    # Convert all distances to cosine similarities for gap analysis
    all_scores = [_l2_to_cosine_similarity(distance) for _, distance in kept]

    search_config = settings.search
    if mode == "recall":
        min_score = _RECALL_PARAMS.min_score_text
        gap_threshold = _RECALL_PARAMS.score_gap_threshold
        margin = _RECALL_PARAMS.score_cutoff_margin
    else:
        min_score = search_config.min_score_text
        gap_threshold = search_config.score_gap_threshold
        margin = search_config.score_cutoff_margin

    # Score gap analysis: check if results are "flat" (no standout match)
    # If top score barely exceeds the mean, everything is equally irrelevant.
    # Recall mode disables this (gap_threshold=0) so borderline candidates
    # survive for the LLM to filter.
    if file_id_constraint is None and all_scores and gap_threshold > 0:
        top_score = all_scores[0]  # already sorted by distance
        mean_score = sum(all_scores) / len(all_scores)
        gap = top_score - mean_score

        if gap < gap_threshold:
            logger.debug(
                "Text vector score gap too small (%.4f < %.4f), "
                "discarding all %d candidates",
                gap, gap_threshold, len(all_scores),
            )
            return []

        # Coefficient of variation check: if scores are bunched in a
        # narrow band the embedding cannot meaningfully distinguish them.
        if len(all_scores) >= 5 and mean_score > 0:
            std = (sum((s - mean_score) ** 2 for s in all_scores) / len(all_scores)) ** 0.5
            cv = std / mean_score
            if cv < 0.01:
                logger.debug(
                    "Text vector CV too small (%.4f), "
                    "discarding all %d candidates",
                    cv, len(all_scores),
                )
                return []

    # Stage 1: type filter + absolute threshold filter
    candidates: list[_VectorMatch] = []
    for embedding_id, _distance in kept:
        emb = embeddings.get(embedding_id)
        if emb is None:
            continue
        if (
            not include_video_visual_scene
            and emb.embedding_type == "video_visual_scene"
        ):
            continue
        score = _l2_to_cosine_similarity(distances[embedding_id])
        if score < min_score:
            continue
        candidates = [
            *candidates,
            _VectorMatch(
                embedding_id=emb.id,
                file_id=emb.file_id,
                score=score,
                embedding_type=emb.embedding_type,
                content_preview=emb.content_preview,
                timestamp_start=emb.timestamp_start,
                timestamp_end=emb.timestamp_end,
                page=emb.page,
                chunk_index=emb.chunk_index,
            ),
        ]

    if not candidates:
        return []

    # Stage 3: margin cutoff — keep only within margin of top score
    best_score = max(c.score for c in candidates)
    results = [c for c in candidates if c.score >= best_score - margin]

    return results


_CLIP_MATCH_TYPES = frozenset({"clip", "clip_thumbnail"})

#: sqlite-vec refuses a KNN ``k`` above 4096.
_CLIP_DRIVE_FETCH_MAX = 4096
_CLIP_DRIVE_FETCH_FACTORS = (4, 16, 64)


def _drive_thumbnail_neighbours(
    engine,
    knn_sql: str,
    vec_bytes: bytes,
    limit: int,
    drive: str,
) -> list[tuple[str, float]]:
    """The ``limit`` nearest thumbnail rows of ``drive``'s active files.

    The thumbnail partition spans every drive, so the fetch widens until
    ``limit`` rows of the drive survive or the partition is exhausted.
    """
    sizes = sorted(
        {min(limit * f, _CLIP_DRIVE_FETCH_MAX) for f in _CLIP_DRIVE_FETCH_FACTORS}
        | {_CLIP_DRIVE_FETCH_MAX}
    )
    kept: list[tuple[str, float]] = []
    for asked in sizes:
        with engine.connect() as conn:
            rows = conn.execute(
                sql_text(knn_sql), {"vec": vec_bytes, "limit": asked}
            ).fetchall()
        if not rows:
            return []
        with get_search_db_read() as session:
            found = embeddings_by_id(
                session, (row[0] for row in rows), Embedding.id, Embedding.file_id,
            )
            visible_files = {
                file_id
                for file_id, file_drive, active in files_by_id(
                    session,
                    {file_id for _, file_id in found},
                    IndexedFile.file_id,
                    IndexedFile.drive,
                    IndexedFile.active,
                )
                if file_drive == drive and active
            }
            visible = {
                emb_id for emb_id, file_id in found if file_id in visible_files
            }
        kept = [(row[0], row[1]) for row in rows if row[0] in visible][:limit]
        if len(kept) >= limit or len(rows) < asked:
            break
    return kept


def _vector_search_clip(
    query_vector: np.ndarray,
    limit: int,
    *,
    mode: SearchMode = "precision",
    include_scene_clip: bool = False,
    drive: str | None = None,
    file_id_constraint: list[str] | None = None,
) -> list[_VectorMatch]:
    """Search the CLIP vector table for similar embeddings.

    Applies an absolute threshold and a margin cutoff. Unlike the text
    channel it has no flat-set check: a subject with many pictures fills
    the nearest rows with near-equal scores, so a flat set here means many
    true matches, not none.

    In ``mode="recall"`` the ``min_score_clip`` absolute threshold is
    deliberately **not** loosened — the CLIP channel weight is already
    reduced in the RRF combiner, and keeping the entry threshold firm
    prevents low-quality image matches from crowding out text hits in
    the top_k window. Only the margin cutoff is widened.

    Args:
        query_vector: CLIP query embedding vector.
        limit: Maximum results.
        mode: precision (default) or recall.
        include_scene_clip: When ``False`` (default), only
            ``embedding_type="clip_thumbnail"`` rows are returned
            (the "video about X" / 1-frame route, spec
            2026-05-02-thumbnail-clip-default-shallow-search.md).
            When ``True``, scene-frame ``embedding_type="clip"`` rows
            are added — the "scene with X" / shipped-from-the-toggle
            route. The default KNN reads only the ``clip_thumbnail``
            partition, so scene rows cannot take its candidate slots.
        drive: The requested drive. With Scene search off, the
            candidates are this drive's active files only, so the
            margin is measured from this drive's best thumbnail.
        file_id_constraint: Optional allow-list of file_ids. When set, only
            this scope's rows are ranked and the drive widening is
            unnecessary: the ids already belong to the request drive.

    Returns:
        List of vector matches.
    """
    engine = get_search_engine()
    vec_bytes = query_vector.tobytes()

    keyed_drive_knn = False
    moved = False
    if include_scene_clip:
        with engine.connect() as conn:
            moved = frames_moved(conn)
            if not moved and drive and file_id_constraint is None:
                keyed_drive_knn = is_clip_drive_keyed(conn)

    if include_scene_clip:
        if keyed_drive_knn:
            knn_sql = (
                "SELECT embedding_id, distance "
                "FROM vec_clip "
                "WHERE vector MATCH :vec AND k = :limit "
                "AND embedding_type IN ('clip', 'clip_thumbnail') "
                "AND drive = :drive "
                "ORDER BY distance"
            )
        else:
            knn_sql = (
                "SELECT embedding_id, distance "
                "FROM vec_clip "
                "WHERE vector MATCH :vec "
                "ORDER BY distance "
                "LIMIT :limit"
            )
    else:
        knn_sql = (
            "SELECT embedding_id, distance "
            "FROM vec_clip "
            "WHERE vector MATCH :vec AND k = :limit "
            "AND embedding_type = 'clip_thumbnail' "
            "ORDER BY distance"
        )

    scores: dict[str, float] | None = None
    if include_scene_clip and moved and file_id_constraint is not None:
        rows = _scoped_scene_rows(
            engine, query_vector, vec_bytes, limit, file_id_constraint, drive,
        )
        scores = dict(rows)
    elif include_scene_clip and moved:
        thumbnails, frames = _scene_neighbours(
            engine, query_vector, vec_bytes, limit, drive,
        )
        rows = sorted(
            [*thumbnails, *frames], key=lambda item: (-item[1], item[0]),
        )[:limit]
        scores = dict(rows)
    elif file_id_constraint is not None:
        rows = _scoped_vector_rows(
            engine,
            table="vec_clip",
            vec_bytes=vec_bytes,
            limit=limit,
            scope=file_id_constraint,
            allowed_types=(
                ("clip_thumbnail", "clip")
                if include_scene_clip
                else ("clip_thumbnail",)
            ),
            knn_sql=knn_sql,
        )
    elif keyed_drive_knn:
        with engine.connect() as conn:
            rows = conn.execute(
                sql_text(knn_sql),
                {"vec": vec_bytes, "limit": limit, "drive": drive},
            ).fetchall()
        rows = sorted(rows, key=lambda row: row[1])[:limit]
    elif drive and not include_scene_clip:
        rows = _drive_thumbnail_neighbours(engine, knn_sql, vec_bytes, limit, drive)
    else:
        with engine.connect() as conn:
            rows = conn.execute(
                sql_text(knn_sql),
                {"vec": vec_bytes, "limit": limit},
            ).fetchall()

    if not rows:
        return []

    embedding_ids = [row[0] for row in rows]
    if scores is None:
        distances = {row[0]: row[1] for row in rows}

    search_config = settings.search
    # min_score_clip is NOT loosened in recall mode (see docstring).
    margin = (
        _RECALL_PARAMS.score_cutoff_margin
        if mode == "recall"
        else search_config.score_cutoff_margin
    )

    # Default: ``clip_thumbnail`` only. Scene CLIP is opt-in via
    # ``include_scene_clip`` (search-modes "シーン検索" toggle, Ask
    # ``include_scenes``). Spec 2026-05-02-thumbnail-clip-default-
    # shallow-search.md.
    allowed_types = (
        ("clip_thumbnail", "clip") if include_scene_clip else ("clip_thumbnail",)
    )
    min_score_by_type = {
        "clip": search_config.min_score_clip,
        "clip_thumbnail": search_config.min_score_clip_thumbnail,
    }

    with get_search_db_read() as session:
        embeddings = (
            session.query(Embedding)
            .filter(
                Embedding.id.in_(embedding_ids),
                Embedding.embedding_type.in_(allowed_types),
            )
            .all()
        )

        candidates: list[_VectorMatch] = []
        for emb in embeddings:
            if scores is not None:
                score = scores.get(emb.id, -1.0)
            else:
                score = _l2_to_cosine_similarity(distances.get(emb.id, 2.0))
            min_score = min_score_by_type.get(
                emb.embedding_type,
                search_config.min_score_clip,
            )
            if score < min_score:
                continue
            candidates = [
                *candidates,
                _VectorMatch(
                    embedding_id=emb.id,
                    file_id=emb.file_id,
                    score=score,
                    embedding_type=emb.embedding_type,
                    content_preview=emb.content_preview,
                    timestamp_start=emb.timestamp_start,
                    timestamp_end=emb.timestamp_end,
                    page=emb.page,
                    chunk_index=emb.chunk_index,
                ),
            ]

        if not candidates:
            return []

        # Margin cutoff
        best_score = max(c.score for c in candidates)
        results = [c for c in candidates if c.score >= best_score - margin]

        return results


#: ``/search/images`` answers at most this many files.
_IMAGE_SEARCH_LIMIT = 2000
#: A statement's variable count is capped, so vectors are read in chunks.
_IMAGE_VECTOR_BATCH = 500


def search_images(
    query_vector: np.ndarray,
    *,
    file_type: str | None = None,
    drive: str | None = None,
    file_id_constraint: list[str] | None = None,
    floor: float | None = None,
    limit: int | None = None,
    raw_score: bool = False,
) -> SearchResponse:
    """Rank the requested drive's representative frames against a CLIP vector.

    Every active file of the drive with a ``clip_thumbnail`` row is scored, so
    the result does not depend on how many nearer frames other drives keep in
    the shared partition. There is no margin cutoff; the absolute floor and the
    ceiling decide the list.

    ``file_id_constraint`` narrows the scored rows to a filter scope; an empty
    scope answers no results without reading a vector. ``floor`` and ``limit``
    default to ``min_score_clip_thumbnail`` and the route's ceiling when
    omitted. ``raw_score`` answers each file's cosine itself, where the
    precision search would scale it by the combiner's weights.
    """
    if file_id_constraint is not None and not file_id_constraint:
        return empty_search_response()

    with get_search_db_read() as session:
        query = (
            session.query(
                Embedding.id,
                Embedding.file_id,
                Embedding.content_preview,
            )
            .join(IndexedFile, IndexedFile.file_id == Embedding.file_id)
            .filter(
                Embedding.embedding_type == "clip_thumbnail",
                IndexedFile.active.is_(True),
            )
        )
        query = apply_kind_filter(query, file_type)
        if drive:
            query = query.filter(IndexedFile.drive == drive)
        if file_id_constraint is not None:
            query = query.filter(
                sql_text(
                    "embeddings.file_id IN (SELECT value FROM json_each(:scope))"
                ).bindparams(scope=json.dumps(file_id_constraint))
            )
        rows = query.all()

    floor = settings.search.min_score_clip_thumbnail if floor is None else floor
    effective_limit = _IMAGE_SEARCH_LIMIT if limit is None else limit
    engine = get_search_engine()
    best_by_file: dict[str, tuple[float, str, str]] = {}

    for start in range(0, len(rows), _IMAGE_VECTOR_BATCH):
        batch = rows[start : start + _IMAGE_VECTOR_BATCH]
        with engine.connect() as conn:
            stored = read_vectors(conn, "vec_clip", [row.id for row in batch])
        for row in batch:
            blob = stored.get(row.id)
            if not blob:
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            score = _l2_to_cosine_similarity(
                float(np.linalg.norm(query_vector - vector))
            )
            if score < floor:
                continue
            current = best_by_file.get(row.file_id)
            if current is None or score > current[0]:
                best_by_file[row.file_id] = (
                    score, row.id, row.content_preview,
                )

    ranked = sorted(
        best_by_file.items(), key=lambda item: (-item[1][0], item[0]),
    )[:effective_limit]

    clip_matches = [
        _VectorMatch(
            embedding_id=embedding_id,
            file_id=file_id,
            score=score,
            embedding_type="clip_thumbnail",
            content_preview=content_preview,
            timestamp_start=None,
            timestamp_end=None,
        )
        for file_id, (score, embedding_id, content_preview) in ranked
    ]
    file_scores = _combine_scores_cosine(
        text_matches=[],
        clip_matches=clip_matches,
        keyword_matches=[],
        transcript_keyword_matches=[],
    )
    results = _build_results(
        file_scores,
        file_type,
        drive,
        effective_limit,
        skip_cutoff=True,
    )
    results = sorted(results, key=lambda r: (-r.score, r.file_id))
    if raw_score:
        results = [
            replace(result, score=best_by_file[result.file_id][0])
            for result in results
        ]

    with get_search_db_read() as session:
        indexed_count = session.query(IndexedFile).filter(
            IndexedFile.active.is_(True)
        ).count()

    return SearchResponse(
        results=tuple(results),
        total=len(results),
        indexed_files=indexed_count,
        service_version=settings.service_version,
    )


@dataclass(frozen=True)
class DocumentPassageData:
    kind: str
    page: int | None
    section: int | None
    section_title: str | None
    chunk_index: int | None
    text: str
    score: float


@dataclass(frozen=True)
class DocumentMatchData:
    file_id: str
    drive: str
    filename: str
    file_type: str
    score: float
    passages: tuple[DocumentPassageData, ...]


#: ``/search/by-image`` keeps at most this many documents and passages per file.
_DOCUMENT_SEARCH_LIMIT = 10
_DOCUMENT_PASSAGES_PER_FILE = 3
_DOCUMENT_CANDIDATES = 50

_TEXT_KNN_SQL = (
    "SELECT embedding_id, distance FROM vec_text "
    "WHERE vector MATCH :vec AND k = :limit AND embedding_type = 'text_content' "
    "ORDER BY distance"
)


def _drive_text_neighbours(
    engine, vec_bytes: bytes, drive: str, limit: int = _DOCUMENT_CANDIDATES,
) -> list[tuple[str, float]]:
    """The ``limit`` nearest ``text_content`` rows of ``drive``'s active,
    non-picture files. Widens past rows of other drives and pictures the way
    the thumbnail fetch does."""
    with engine.connect() as conn:
        keyed = is_text_drive_keyed(conn)
    knn_sql = (
        _TEXT_KNN_SQL.replace(
            " ORDER BY distance", " AND drive = :drive ORDER BY distance",
        )
        if keyed
        else _TEXT_KNN_SQL
    )
    sizes = sorted(
        {min(limit * factor, _CLIP_DRIVE_FETCH_MAX) for factor in _CLIP_DRIVE_FETCH_FACTORS}
        | {_CLIP_DRIVE_FETCH_MAX}
    )
    kept: list[tuple[str, float]] = []
    for asked in sizes:
        params = {"vec": vec_bytes, "limit": asked}
        if keyed:
            params["drive"] = drive
        with engine.connect() as conn:
            rows = conn.execute(sql_text(knn_sql), params).fetchall()
        if not rows:
            return []
        with get_search_db_read() as session:
            found = embeddings_by_id(
                session, (row[0] for row in rows), Embedding.id, Embedding.file_id,
            )
            visible_files = {
                file_id
                for file_id, file_drive, active, file_type in files_by_id(
                    session,
                    {file_id for _, file_id in found},
                    IndexedFile.file_id,
                    IndexedFile.drive,
                    IndexedFile.active,
                    IndexedFile.file_type,
                )
                if file_drive == drive
                and active
                and file_type not in ("image", "video")
            }
            visible = {
                emb_id for emb_id, file_id in found if file_id in visible_files
            }
        kept = [(row[0], row[1]) for row in rows if row[0] in visible][:limit]
        if len(kept) >= limit or len(rows) < asked:
            break
    return kept


def search_documents(
    query_vector: np.ndarray,
    drive: str,
    *,
    floor: float | None = None,
    margin: float | None = None,
    limit: int = _DOCUMENT_SEARCH_LIMIT,
) -> list[DocumentMatchData]:
    """Rank the drive's text chunks against a text query vector.

    Candidates widen past nearer rows of other drives and of pictures until
    ``_DOCUMENT_CANDIDATES`` chunks survive or the partition is exhausted.
    Rows under ``min_score_text`` and more than ``score_cutoff_margin`` below
    the best remaining row are dropped. Files are ordered by their best row
    and keep their three best rows as passages.
    """
    rows = _drive_text_neighbours(
        get_search_engine(), query_vector.tobytes(), drive,
    )
    if not rows:
        return []

    distances = {row[0]: row[1] for row in rows}
    ids = list(distances)
    with get_search_db_read() as session:
        embeddings = (
            session.query(Embedding).filter(Embedding.id.in_(ids)).all()
        )
        file_ids = {emb.file_id for emb in embeddings}
        files = {
            file.file_id: file
            for file in session.query(IndexedFile)
            .filter(IndexedFile.file_id.in_(file_ids))
            .all()
        }
        titles = load_section_titles(
            session,
            [
                (emb.file_id, emb.page)
                for emb in embeddings
                if emb.page is not None
                and files.get(emb.file_id) is not None
                and files[emb.file_id].mime_type == EPUB_MIME
            ],
        )

    scored = [
        (_l2_to_cosine_similarity(distances[emb.id]), emb)
        for emb in embeddings
        if emb.id in distances and emb.file_id in files
    ]
    if not scored:
        return []

    effective_floor = settings.search.min_score_text if floor is None else floor
    scored = [item for item in scored if item[0] >= effective_floor]
    if not scored:
        return []

    best_score = max(score for score, _ in scored)
    effective_margin = (
        settings.search.score_cutoff_margin if margin is None else margin
    )
    scored = [
        item for item in scored if item[0] >= best_score - effective_margin
    ]

    by_file: dict[str, list[tuple[float, Embedding]]] = {}
    for score, emb in scored:
        by_file.setdefault(emb.file_id, []).append((score, emb))

    ranked_files = sorted(
        by_file.items(), key=lambda item: (-max(s for s, _ in item[1]), item[0]),
    )[:limit]

    matches: list[DocumentMatchData] = []
    for file_id, items in ranked_files:
        file = files[file_id]
        items = sorted(
            items,
            key=lambda item: (
                -item[0],
                item[1].chunk_index if item[1].chunk_index is not None else 0,
            ),
        )[:_DOCUMENT_PASSAGES_PER_FILE]
        passages = []
        for score, emb in items:
            kind = text_content_kind(file.mime_type, emb.page, file.file_type)
            if kind == "section":
                section, section_title = emb.page, titles.get((file_id, emb.page))
            else:
                section, section_title = None, None
            passages.append(DocumentPassageData(
                kind=kind,
                page=emb.page,
                section=section,
                section_title=section_title,
                chunk_index=emb.chunk_index,
                text=emb.content_preview,
                score=round(score, 4),
            ))
        matches.append(DocumentMatchData(
            file_id=file_id,
            drive=file.drive,
            filename=file.filename,
            file_type=file.file_type,
            score=round(max(score for score, _ in items), 4),
            passages=tuple(passages),
        ))
    return matches


@dataclass
class _KeywordMatch:
    """Internal keyword search match."""

    file_id: str
    score: float
    matched_field: str


@dataclass(frozen=True)
class _TranscriptKeywordMatch:
    """Internal transcript keyword search match."""

    file_id: str
    score: float
    text: str
    timestamp_start: float | None
    timestamp_end: float | None
    chunk_index: int | None = None
    full_text: str = ""


@dataclass(frozen=True)
class _TextContentKeywordMatch:
    """Internal text content keyword search match."""

    file_id: str
    score: float
    text: str
    page: int | None
    chunk_index: int | None = None
    full_text: str = ""


@dataclass(frozen=True)
class _RetrievalKeywordMatch:
    """Internal retrieval-keywords search match (SIRA-style expansion).

    Carries the term that surfaced the hit so the UI can later annotate
    the result (Phase 2.5+); the time_range / page positional fields
    of the other keyword matches are intentionally absent because the
    LLM expansion does not point at a body location.
    """

    file_id: str
    score: float
    matched_keyword: str


def _keyword_search_transcripts(
    query: str, limit: int, *, file_id_constraint: list[str] | None = None,
    drive: str | None = None,
) -> list[_TranscriptKeywordMatch]:
    """Search transcript chunks using FTS5 trigram index.

    Returns chunk-level matches with timestamps for segment grouping.

    Args:
        query: The search query.
        limit: Maximum results.
        file_id_constraint: Optional allow-list joined into the ``MATCH``
            query, so ``limit`` and the score normalisation see in-scope
            rows only.

    Returns:
        List of transcript keyword matches with timestamps.
    """
    fts_query = _build_fts_query(query)
    if not fts_query:
        return []

    engine = get_search_engine()
    params: dict[str, object] = {"query": fts_query, "limit": limit}
    scope_sql = ""
    if file_id_constraint is not None:
        scope_sql = " AND file_id IN (SELECT value FROM json_each(:scope))"
        params["scope"] = json.dumps(file_id_constraint)

    with engine.connect() as conn:
        if drive is not None:
            drive_scope_sql = ""
            if file_id_constraint is not None:
                drive_scope_sql = (
                    " AND f.file_id IN (SELECT value FROM json_each(:scope))"
                )
            params["drive"] = drive
            rows = conn.execute(
                sql_text(
                    "SELECT f.file_id, f.chunk_index, f.text, -f.rank AS relevance "
                    "FROM fts_transcripts f "
                    "CROSS JOIN indexed_files i ON i.file_id = f.file_id "
                    "WHERE fts_transcripts MATCH :query "
                    "AND i.drive = :drive AND i.active = 1"
                    + drive_scope_sql
                    + " ORDER BY f.rank "
                    "LIMIT :limit"
                ),
                params,
            ).fetchall()
        else:
            rows = conn.execute(
                sql_text(
                    "SELECT file_id, chunk_index, text, -rank AS relevance "
                    "FROM fts_transcripts "
                    "WHERE fts_transcripts MATCH :query"
                    + scope_sql
                    + " ORDER BY rank "
                    "LIMIT :limit"
                ),
                params,
            ).fetchall()

    if not rows:
        return []

    # Look up timestamps from transcript_chunks table
    file_chunk_pairs = [(row[0], int(row[1])) for row in rows]
    file_ids = {pair[0] for pair in file_chunk_pairs}

    with get_search_db_read() as session:
        # Verify files are active
        active_ids = {
            f.file_id
            for f in session.query(IndexedFile.file_id)
            .filter(
                IndexedFile.file_id.in_(file_ids),
                IndexedFile.active.is_(True),
            )
            .all()
        }

        # Get timestamps for matched chunks
        chunks_by_key: dict[tuple[str, int], TranscriptChunk] = {}
        if file_chunk_pairs:
            all_chunks = (
                session.query(TranscriptChunk)
                .filter(TranscriptChunk.file_id.in_(file_ids))
                .all()
            )
            for chunk in all_chunks:
                chunks_by_key[(chunk.file_id, chunk.chunk_index)] = chunk

    # Normalize scores
    max_relevance = max(row[3] for row in rows) if rows else 1.0
    normalizer = max_relevance if max_relevance > 0 else 1.0

    results: list[_TranscriptKeywordMatch] = []
    for row in rows:
        fid, chunk_idx, matched_text, relevance = row[0], int(row[1]), row[2], row[3]
        if fid not in active_ids:
            continue

        chunk = chunks_by_key.get((fid, chunk_idx))
        results = [
            *results,
            _TranscriptKeywordMatch(
                file_id=fid,
                score=min(relevance / normalizer, 1.0),
                text=matched_text[:200],
                timestamp_start=chunk.timestamp_start if chunk else None,
                timestamp_end=chunk.timestamp_end if chunk else None,
                chunk_index=chunk_idx,
                full_text=matched_text,
            ),
        ]

    return results


def _to_katakana(text: str) -> str:
    """Convert hiragana characters to katakana."""
    return "".join(
        chr(ord(c) + 0x60) if "\u3041" <= c <= "\u3096" else c
        for c in text
    )


def _to_hiragana(text: str) -> str:
    """Convert katakana characters to hiragana."""
    return "".join(
        chr(ord(c) - 0x60) if "\u30A1" <= c <= "\u30F6" else c
        for c in text
    )


def _term_variants(query: str) -> list[list[str]]:
    """Each query term with its hiragana and katakana variants, deduplicated."""
    term_variants: list[list[str]] = []
    for term in (t.strip() for t in query.split()):
        if not term:
            continue
        sanitized = term.replace(chr(34), "")
        if not sanitized:
            continue
        katakana = _to_katakana(sanitized)
        hiragana = _to_hiragana(sanitized)
        term_variants.append(
            list(dict.fromkeys([sanitized, katakana, hiragana]))
        )
    return term_variants


def _highlight_terms(query: str) -> tuple[str, ...]:
    """The strings ``_build_fts_query`` matched, deduplicated across terms."""
    return tuple(dict.fromkeys(
        variant for variants in _term_variants(query) for variant in variants
    ))


def _build_fts_query(query: str) -> str:
    """Build an FTS5 trigram query string with kana normalization.

    Each term is expanded to match both hiragana and katakana variants.
    For example, "みかん先輩" matches both "みかん先輩" and "ミカン先輩".

    Args:
        query: Raw search query.

    Returns:
        FTS5 query string safe for the trigram tokenizer.
    """
    term_clauses: list[str] = []
    for variants in _term_variants(query):
        if len(variants) == 1:
            term_clauses = [*term_clauses, f'"{variants[0]}"']
        else:
            # OR across kana variants for this term
            or_clause = " OR ".join(f'"{v}"' for v in variants)
            term_clauses = [*term_clauses, f"({or_clause})"]

    if not term_clauses:
        return ""
    return " AND ".join(term_clauses)


def _keyword_search(
    query: str, limit: int, *, file_id_constraint: list[str] | None = None,
    drive: str | None = None,
) -> list[_KeywordMatch]:
    """Search indexed files using FTS5 trigram index.

    Uses SQLite FTS5 with trigram tokenizer for efficient substring
    matching across filename, title, description, and tags.

    Args:
        query: The search query.
        limit: Maximum results.
        file_id_constraint: Optional allow-list joined into the ``MATCH``
            query, so ``limit`` and the score normalisation see in-scope
            rows only.

    Returns:
        List of keyword matches with relevance scores.
    """
    fts_query = _build_fts_query(query)
    if not fts_query:
        return []

    engine = get_search_engine()
    params: dict[str, object] = {"query": fts_query, "limit": limit}
    scope_sql = ""
    if file_id_constraint is not None:
        scope_sql = " AND f.file_id IN (SELECT value FROM json_each(:scope))"
        params["scope"] = json.dumps(file_id_constraint)

    with engine.connect() as conn:
        # FTS5 rank is negative (more negative = more relevant)
        if drive is not None:
            drive_scope_sql = ""
            if file_id_constraint is not None:
                drive_scope_sql = (
                    " AND f.file_id IN (SELECT value FROM json_each(:scope))"
                )
            params["drive"] = drive
            rows = conn.execute(
                sql_text(
                    "SELECT f.file_id, -f.rank AS relevance "
                    "FROM fts_files f "
                    "CROSS JOIN indexed_files i ON i.file_id = f.file_id "
                    "WHERE fts_files MATCH :query "
                    "AND i.drive = :drive AND i.active = 1"
                    + drive_scope_sql
                    + " ORDER BY f.rank "
                    "LIMIT :limit"
                ),
                params,
            ).fetchall()
        else:
            rows = conn.execute(
                sql_text(
                    "SELECT f.file_id, -f.rank AS relevance "
                    "FROM fts_files f "
                    "WHERE fts_files MATCH :query"
                    + scope_sql
                    + " ORDER BY f.rank "
                    "LIMIT :limit"
                ),
                params,
            ).fetchall()

    if not rows:
        return []

    # Normalize scores to 0-1 range
    max_relevance = max(row[1] for row in rows) if rows else 1.0
    normalizer = max_relevance if max_relevance > 0 else 1.0

    # Filter to only active files
    file_ids = [row[0] for row in rows]
    with get_search_db_read() as session:
        active_ids = {
            f.file_id
            for f in session.query(IndexedFile.file_id)
            .filter(
                IndexedFile.file_id.in_(file_ids),
                IndexedFile.active.is_(True),
            )
            .all()
        }

    return [
        _KeywordMatch(
            file_id=row[0],
            score=min(row[1] / normalizer, 1.0),
            matched_field="fts",
        )
        for row in rows
        if row[0] in active_ids
    ]


def _keyword_search_retrieval_keywords(
    query: str, limit: int, *, file_id_constraint: list[str] | None = None,
    drive: str | None = None,
) -> list[_RetrievalKeywordMatch]:
    """Search SIRA-style LLM-expanded retrieval keywords (fts_retrieval_keywords).

    Returns file-level matches with the matched keyword surfaced for
    UI annotation. Falls back to an empty list whenever the table is
    missing (legacy DBs that haven't run the Phase 1 migration) or
    when the query produces no FTS hits.

    Args:
        query: The raw user query — the same string used for the other
            keyword channels. ``_build_fts_query`` is applied for FTS5
            tokenisation so katakana/hiragana variants land alongside
            the literal form.
        limit: Maximum results returned to the caller (the combiner
            slices further if needed).
        file_id_constraint: Optional allow-list joined into the ``MATCH``
            query, so ``limit`` and the score normalisation see in-scope
            rows only.

    Returns:
        Ranked list of ``_RetrievalKeywordMatch``. Scores are
        normalised 0-1 against the top hit, matching the convention
        of the other FTS channels so RRF / cosine combiners can mix
        them without extra rescaling.
    """
    fts_query = _build_fts_query(query)
    if not fts_query:
        return []

    engine = get_search_engine()
    params: dict[str, object] = {"query": fts_query, "limit": limit}
    scope_sql = ""
    if file_id_constraint is not None:
        scope_sql = " AND file_id IN (SELECT value FROM json_each(:scope))"
        params["scope"] = json.dumps(file_id_constraint)

    with engine.connect() as conn:
        # Defensive: fts_retrieval_keywords lands in the Phase 1
        # migration. A search service started against an old DB before
        # _create_vec_tables has run would 500 here; treat the table
        # missing as "no expansions yet" instead.
        try:
            if drive is not None:
                drive_scope_sql = ""
                if file_id_constraint is not None:
                    drive_scope_sql = (
                        " AND f.file_id IN (SELECT value FROM json_each(:scope))"
                    )
                params["drive"] = drive
                rows = conn.execute(
                    sql_text(
                        "SELECT f.file_id, f.keywords, -f.rank AS relevance "
                        "FROM fts_retrieval_keywords f "
                        "CROSS JOIN indexed_files i ON i.file_id = f.file_id "
                        "WHERE fts_retrieval_keywords MATCH :query "
                        "AND i.drive = :drive AND i.active = 1"
                        + drive_scope_sql
                        + " ORDER BY f.rank "
                        "LIMIT :limit"
                    ),
                    params,
                ).fetchall()
            else:
                rows = conn.execute(
                    sql_text(
                        "SELECT file_id, keywords, -rank AS relevance "
                        "FROM fts_retrieval_keywords "
                        "WHERE fts_retrieval_keywords MATCH :query"
                        + scope_sql
                        + " ORDER BY rank "
                        "LIMIT :limit"
                    ),
                    params,
                ).fetchall()
        except Exception as exc:
            # SQLite errors quote the query text; log only the exception type.
            logger.warning(
                "retrieval keywords search failed: %s", type(exc).__name__
            )
            return []

    if not rows:
        return []

    # Verify files are active (matches the existing channel pattern).
    file_ids = [row[0] for row in rows]
    with get_search_db_read() as session:
        active_ids = {
            f.file_id
            for f in session.query(IndexedFile.file_id)
            .filter(
                IndexedFile.file_id.in_(file_ids),
                IndexedFile.active.is_(True),
            )
            .all()
        }

    max_relevance = max(row[2] for row in rows) if rows else 1.0
    normalizer = max_relevance if max_relevance > 0 else 1.0

    return [
        _RetrievalKeywordMatch(
            file_id=row[0],
            score=min(row[2] / normalizer, 1.0),
            # The whole keywords field is what the FTS matched against;
            # we surface it as-is so the UI can later show which term
            # surfaced this hit. Truncate to keep wire size predictable.
            matched_keyword=(row[1] or "")[:200],
        )
        for row in rows
        if row[0] in active_ids
    ]


def _keyword_search_text_content(
    query: str, limit: int, *, file_id_constraint: list[str] | None = None,
    drive: str | None = None,
) -> list[_TextContentKeywordMatch]:
    """Search text content chunks using FTS5 trigram index.

    Returns chunk-level matches with page numbers for PDF and similar docs.

    Args:
        query: The search query.
        limit: Maximum results.
        file_id_constraint: Optional allow-list joined into the ``MATCH``
            query, so ``limit`` and the score normalisation see in-scope
            rows only.

    Returns:
        List of text content keyword matches with page info.
    """
    fts_query = _build_fts_query(query)
    if not fts_query:
        return []

    engine = get_search_engine()
    params: dict[str, object] = {"query": fts_query, "limit": limit}
    scope_sql = ""
    if file_id_constraint is not None:
        scope_sql = " AND file_id IN (SELECT value FROM json_each(:scope))"
        params["scope"] = json.dumps(file_id_constraint)

    with engine.connect() as conn:
        if drive is not None:
            drive_scope_sql = ""
            if file_id_constraint is not None:
                drive_scope_sql = (
                    " AND f.file_id IN (SELECT value FROM json_each(:scope))"
                )
            params["drive"] = drive
            rows = conn.execute(
                sql_text(
                    "SELECT f.file_id, f.chunk_index, f.page, f.text, "
                    "-f.rank AS relevance "
                    "FROM fts_text_content f "
                    "CROSS JOIN indexed_files i ON i.file_id = f.file_id "
                    "WHERE fts_text_content MATCH :query "
                    "AND i.drive = :drive AND i.active = 1"
                    + drive_scope_sql
                    + " ORDER BY f.rank "
                    "LIMIT :limit"
                ),
                params,
            ).fetchall()
        else:
            rows = conn.execute(
                sql_text(
                    "SELECT file_id, chunk_index, page, text, -rank AS relevance "
                    "FROM fts_text_content "
                    "WHERE fts_text_content MATCH :query"
                    + scope_sql
                    + " ORDER BY rank "
                    "LIMIT :limit"
                ),
                params,
            ).fetchall()

    if not rows:
        return []

    # Verify files are active
    file_ids = {row[0] for row in rows}
    with get_search_db_read() as session:
        active_ids = {
            f.file_id
            for f in session.query(IndexedFile.file_id)
            .filter(
                IndexedFile.file_id.in_(file_ids),
                IndexedFile.active.is_(True),
            )
            .all()
        }

    # Normalize scores
    max_relevance = max(row[4] for row in rows) if rows else 1.0
    normalizer = max_relevance if max_relevance > 0 else 1.0

    results: list[_TextContentKeywordMatch] = []
    for row in rows:
        fid = row[0]
        if fid not in active_ids:
            continue

        page_str = row[2]
        page_num = int(page_str) if page_str and page_str.isdigit() else None

        results = [
            *results,
            _TextContentKeywordMatch(
                file_id=fid,
                score=min(row[4] / normalizer, 1.0),
                text=row[3][:200],
                page=page_num,
                chunk_index=int(row[1]) if str(row[1]).isdigit() else None,
                full_text=row[3],
            ),
        ]

    return results


@dataclass
class _FileScore:
    """Aggregated score for a file across all match sources."""

    file_id: str
    combined_score: float
    matches: list[MatchInfo] = field(default_factory=list)
    match_types: set[str] = field(default_factory=set)


def _file_ranking_from_vector(
    matches: list[_VectorMatch],
) -> tuple[dict[str, int], dict[str, float]]:
    """Aggregate vector matches to file level and produce a ranking.

    Takes the best score per file, then ranks files by that best score.

    Args:
        matches: Embedding-level vector matches.

    Returns:
        Tuple of (file_id → 0-based rank, file_id → best score).
    """
    file_best: dict[str, float] = {}
    for m in matches:
        file_best[m.file_id] = max(file_best.get(m.file_id, 0.0), m.score)

    sorted_files = sorted(file_best.items(), key=lambda x: x[1], reverse=True)
    ranking = {fid: rank for rank, (fid, _) in enumerate(sorted_files)}
    return ranking, file_best


def _file_ranking_from_keywords(
    matches: (
        list[_KeywordMatch]
        | list[_TranscriptKeywordMatch]
        | list[_TextContentKeywordMatch]
        | list[_RetrievalKeywordMatch]
    ),
) -> dict[str, int]:
    """Produce a file-level ranking from keyword matches.

    For transcript/text-content keywords, multiple chunks per file are
    collapsed to the best score before ranking.

    Args:
        matches: Keyword match list (already ordered by relevance).

    Returns:
        Dict mapping file_id to 0-based rank.
    """
    file_best: dict[str, float] = {}
    for m in matches:
        file_best[m.file_id] = max(file_best.get(m.file_id, 0.0), m.score)

    sorted_files = sorted(file_best.items(), key=lambda x: x[1], reverse=True)
    return {fid: rank for rank, (fid, _) in enumerate(sorted_files)}


def _combine_scores_rrf(
    text_matches: list[_VectorMatch],
    clip_matches: list[_VectorMatch],
    keyword_matches: list[_KeywordMatch],
    transcript_keyword_matches: list[_TranscriptKeywordMatch],
    text_content_keyword_matches: list[_TextContentKeywordMatch] | None = None,
    retrieval_keyword_matches: list[_RetrievalKeywordMatch] | None = None,
    *,
    k: int,
    recall_params: _RecallParams | None = None,
    include_clip: bool = True,
) -> dict[str, _FileScore]:
    """Combine search results using Reciprocal Rank Fusion (RRF).

    Each retrieval system produces a file-level ranking. RRF merges them:
        score = Σ weight / (k + rank + 1)
    Files appearing in multiple systems are naturally boosted.

    Args:
        text_matches: Text vector search results.
        clip_matches: CLIP vector search results.
        keyword_matches: Keyword search results (metadata fields).
        transcript_keyword_matches: Keyword search results (transcript text).
        text_content_keyword_matches: Keyword search results (text content).
        k: RRF smoothing constant (typically 60).
        recall_params: Optional recall-mode channel weight overrides.
            When None, the legacy precision-mode RRF weights are used
            (all channels 1.0 except CLIP which uses
            ``settings.search.rrf_weight_clip``). When provided, the
            RAG-tuned weights from ``_RecallParams`` are applied.
        include_clip: When False, the CLIP channel is excluded entirely
            (weight set to 0). Used in recall mode when BLIP is disabled:
            without BLIP captions there is nothing the LLM can read from
            an image, so CLIP hits would only waste candidate slots.

    Returns:
        Dict mapping file_id to aggregated scores.
    """
    # --- Collect match info for display (separate from scoring) ---
    file_matches: dict[str, list[MatchInfo]] = {}
    file_match_types: dict[str, set[str]] = {}

    for m in text_matches:
        file_match_types.setdefault(m.file_id, set()).add(m.embedding_type)
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type=m.embedding_type,
            text=m.content_preview,
            score=m.score,
            timestamp_start=m.timestamp_start,
            timestamp_end=m.timestamp_end,
            page=m.page,
            chunk_index=m.chunk_index,
            channel="vector",
        ))

    for m in clip_matches:
        match_label = m.embedding_type or "clip"
        file_match_types.setdefault(m.file_id, set()).add(match_label)
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type=match_label,
            text=m.content_preview,
            score=m.score,
            timestamp_start=m.timestamp_start,
            timestamp_end=m.timestamp_end,
            page=m.page,
            chunk_index=m.chunk_index,
            channel="vector",
        ))

    for m in keyword_matches:
        file_match_types.setdefault(m.file_id, set()).add("keyword")

    for m in transcript_keyword_matches:
        file_match_types.setdefault(m.file_id, set()).add("transcript_keyword")
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type="transcript",
            text=m.text,
            score=m.score,
            timestamp_start=m.timestamp_start,
            timestamp_end=m.timestamp_end,
            transcript_chunk_index=m.chunk_index,
            channel="keyword",
            full_text=m.full_text,
        ))

    for m in (text_content_keyword_matches or []):
        file_match_types.setdefault(m.file_id, set()).add("text_content_keyword")
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type="text_content",
            text=m.text,
            score=m.score,
            page=m.page,
            chunk_index=m.chunk_index,
            channel="keyword",
            full_text=m.full_text,
        ))

    # SIRA retrieval-keywords hits: contribute a chip-only entry. The
    # MatchInfo carries the matched keyword string as ``text`` so the
    # UI can surface it later, but no time_range / page is set — the
    # expansion does not point at a body location, so search_merge
    # treats it as a chip-only badge rather than a jump target.
    for m in (retrieval_keyword_matches or []):
        file_match_types.setdefault(m.file_id, set()).add("retrieval_keywords")
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type="retrieval_keywords",
            text=m.matched_keyword,
            score=m.score,
            channel="keyword",
        ))

    # --- Build per-system file rankings ---
    text_ranking, _ = _file_ranking_from_vector(text_matches)
    clip_ranking, _ = _file_ranking_from_vector(clip_matches)
    keyword_ranking = _file_ranking_from_keywords(keyword_matches)
    transcript_kw_ranking = _file_ranking_from_keywords(transcript_keyword_matches)
    text_content_kw_ranking = _file_ranking_from_keywords(
        text_content_keyword_matches or []
    )
    retrieval_kw_ranking = _file_ranking_from_keywords(
        retrieval_keyword_matches or []
    )

    # Weighted RRF. Precision mode uses the legacy weights (text/keyword
    # at 1.0, CLIP at the configured rrf_weight_clip default 0.5).
    # Recall mode uses the _RecallParams weights, which upweight
    # transcript/text_content to 1.5 (so the LLM gets quotable sources
    # ranked higher) and push CLIP down to 0.2 (BLIP captions are thin
    # information; raw pixels never reach the LLM). When include_clip
    # is False, the CLIP channel weight is forced to 0.
    if recall_params is not None:
        clip_weight = (
            recall_params.rrf_weight_clip if include_clip else 0.0
        )
        weighted_rankings: list[tuple[dict[str, int], float]] = [
            (text_ranking, recall_params.rrf_weight_text),
            (clip_ranking, clip_weight),
            (keyword_ranking, recall_params.rrf_weight_keyword),
            (transcript_kw_ranking, recall_params.rrf_weight_transcript_keyword),
            (text_content_kw_ranking, recall_params.rrf_weight_text_content_keyword),
            (retrieval_kw_ranking, recall_params.rrf_weight_retrieval_keywords),
        ]
    else:
        clip_weight = (
            settings.search.rrf_weight_clip if include_clip else 0.0
        )
        weighted_rankings = [
            (text_ranking, 1.0),
            (clip_ranking, clip_weight),
            (keyword_ranking, 1.0),
            (transcript_kw_ranking, 1.0),
            (text_content_kw_ranking, 1.0),
            # Precision mode mirrors the other keyword channels at
            # weight 1.0; the small-than-keyword bias lives in
            # _RecallParams.rrf_weight_retrieval_keywords (recall-mode
            # only) where the cost of an LLM-only hit is more visible.
            (retrieval_kw_ranking, 1.0),
        ]

    # --- RRF fusion ---
    all_file_ids: set[str] = set()
    for ranking, _ in weighted_rankings:
        all_file_ids.update(ranking.keys())

    file_scores: dict[str, _FileScore] = {}

    for fid in all_file_ids:
        rrf_score = 0.0
        for ranking, weight in weighted_rankings:
            if fid in ranking:
                rrf_score = rrf_score + weight / (k + ranking[fid] + 1)

        file_scores[fid] = _FileScore(
            file_id=fid,
            combined_score=rrf_score,
            matches=file_matches.get(fid, []),
            match_types=file_match_types.get(fid, set()),
        )

    return file_scores


def _build_results(
    file_scores: dict[str, _FileScore],
    file_type: str | None,
    drive: str | None,
    limit: int,
    *,
    skip_cutoff: bool = False,
    mode: SearchMode = "precision",
    file_id_scope: list[str] | None = None,
    passages: bool = False,
    query: str = "",
) -> list[SearchResult]:
    """Build final search results from aggregated scores.

    Applies filters, groups matches into segments, and sorts by score.

    Args:
        file_scores: Aggregated file scores.
        file_type: Optional file type filter.
        drive: Optional drive filter.
        limit: Maximum results.
        skip_cutoff: If True, skip the dynamic score cutoff.
        mode: precision (default) uses ``settings.search.score_cutoff_ratio``;
            recall uses the much more permissive ``_RECALL_PARAMS``
            ratio so borderline RAG candidates are not stripped before
            they reach the LLM.
        file_id_scope: Optional allow-list. ``None`` disables; ``[]``
            short-circuits to zero results. Filter runs BEFORE the
            cutoff so cutoff thresholds reflect the in-scope cohort.
        passages: When ``True``, each surviving result also describes the
            places its matches point at.
        query: The raw query, whose terms a keyword passage highlights.

    Returns:
        Sorted list of SearchResult objects.
    """
    if not file_scores:
        return []

    # Hierarchical RAG scope filter (Phase 2). Empty list short-circuits
    # to zero results — the caller asked for "nothing in scope" and we
    # honour that rather than silently falling back to unscoped search.
    if file_id_scope is not None:
        scope_set = set(file_id_scope)
        if not scope_set:
            return []
        file_scores = {
            fid: fs for fid, fs in file_scores.items() if fid in scope_set
        }
        if not file_scores:
            return []

    file_ids = list(file_scores.keys())

    with get_search_db_read() as session:
        file_query = session.query(IndexedFile).filter(
            IndexedFile.file_id.in_(file_ids),
            IndexedFile.active.is_(True),
        )

        file_query = apply_kind_filter(file_query, file_type)
        if drive:
            file_query = file_query.filter(IndexedFile.drive == drive)

        files = {f.file_id: f for f in file_query.all()}
        titles = load_section_titles(
            session,
            [
                (file_id, m.page)
                for file_id, fs in file_scores.items()
                if file_id in files and files[file_id].mime_type == EPUB_MIME
                for m in fs.matches
                if m.page is not None
            ],
        )

    results: list[SearchResult] = []

    for file_id, fs in file_scores.items():
        file = files.get(file_id)
        if file is None:
            continue

        segments = _group_matches_into_segments(fs.matches)

        result = SearchResult(
            file_id=file_id,
            drive=file.drive,
            filename=file.filename,
            file_type=file.file_type,
            score=fs.combined_score,
            match_types=tuple(sorted(fs.match_types)),
            segments=tuple(segments),
            mime_type=file.mime_type,
            section_titles=tuple(sorted(
                (page, title)
                for (fid, page), title in titles.items()
                if fid == file_id
            )),
        )
        results = [*results, result]

    # Sort by score descending
    results = sorted(results, key=lambda r: r.score, reverse=True)

    # Dynamic cutoff: discard results far below the top score.
    # Ratio-based cutoff works well for RRF scores (which vary proportionally,
    # unlike cosine similarities that cluster in narrow absolute ranges).
    if results and not skip_cutoff:
        if mode == "recall":
            cutoff_ratio = _RECALL_PARAMS.score_cutoff_ratio
        else:
            cutoff_ratio = settings.search.score_cutoff_ratio
        top_score = results[0].score
        min_combined = top_score * cutoff_ratio
        # Image cosines sit on a far lower scale than keyword scores, so the
        # ratio would remove every picture as soon as one document mentions
        # the word.
        results = [
            r for r in results
            if r.score >= min_combined
            or (mode != "recall" and _CLIP_MATCH_TYPES & set(r.match_types))
        ]

    results = results[:limit]

    if passages:
        terms = _highlight_terms(query)
        reader = FrameLineReader()
        results = [
            replace(
                result,
                passages=_build_passages(
                    result, file_scores[result.file_id].matches, terms, reader,
                ),
            )
            for result in results
        ]

    return results


def _group_matches_into_segments(
    matches: list[MatchInfo],
) -> list[SegmentGroup]:
    """Group co-located matches into time-based segments.

    Matches without timestamps are grouped as "general" matches.
    Timed matches are grouped if they fall within SEGMENT_GROUP_WINDOW.

    Args:
        matches: List of individual matches.

    Returns:
        List of grouped segments.
    """
    timed: list[MatchInfo] = []
    general: list[MatchInfo] = []

    for match in matches:
        if match.timestamp_start is not None:
            timed = [*timed, match]
        else:
            general = [*general, match]

    segments: list[SegmentGroup] = []

    # Group general matches
    if general:
        segments = [
            *segments,
            SegmentGroup(time_range=None, matches=tuple(general)),
        ]

    # Group timed matches by proximity
    if timed:
        sorted_timed = sorted(timed, key=lambda m: m.timestamp_start or 0)
        current_group: list[MatchInfo] = [sorted_timed[0]]
        group_start = sorted_timed[0].timestamp_start or 0
        group_end = sorted_timed[0].timestamp_end or group_start + SEGMENT_GROUP_WINDOW

        for match in sorted_timed[1:]:
            match_start = match.timestamp_start or 0

            if match_start <= group_end + SEGMENT_GROUP_WINDOW:
                # Extend current group
                current_group = [*current_group, match]
                match_end = match.timestamp_end or match_start + SEGMENT_GROUP_WINDOW
                group_end = max(group_end, match_end)
            else:
                # Flush current group and start new one
                segments = [
                    *segments,
                    SegmentGroup(
                        time_range=(group_start, group_end),
                        matches=tuple(current_group),
                    ),
                ]
                current_group = [match]
                group_start = match_start
                group_end = match.timestamp_end or match_start + SEGMENT_GROUP_WINDOW

        # Flush final group
        if current_group:
            segments = [
                *segments,
                SegmentGroup(
                    time_range=(group_start, group_end),
                    matches=tuple(current_group),
                ),
            ]

    return segments


# ---------------------------------------------------------------------------
# Passages: the places a hit's matches point at
# ---------------------------------------------------------------------------

_FRAME_URL = "/api/addons/intelligence/files/{file_id}/frame?t={second}"
_FRAME_LINE_URL = (
    "/api/addons/intelligence/files/{file_id}/frame?t={start:.3f}&size=large"
)
#: How much stored text precedes a keyword excerpt's first occurrence.
_EXCERPT_LEAD = 40
_EXCERPT_LENGTH = 200
_CLIP_TYPES = ("clip", "clip_thumbnail")


def text_content_kind(
    mime_type: str | None, page: int | None, file_type: str,
) -> str:
    """The passage kind of a ``text_content`` chunk at ``page``."""
    if mime_type == EPUB_MIME and page is not None:
        return "section"
    if page is not None:
        return "page"
    if file_type == "image":
        return "picture_text"
    return "text"


def _passage_kind(
    match: MatchInfo, mime_type: str | None, file_type: str,
) -> str | None:
    """The kind of place ``match`` points at, or ``None`` when it points at none."""
    if match.match_type == "whisper" and match.channel == "vector":
        kind = "utterance"
    elif match.match_type == "transcript" and match.channel == "keyword":
        kind = "utterance"
    elif match.match_type == "clip" and match.channel == "vector":
        kind = "scene"
    elif match.match_type == "text_content" and match.chunk_index is not None:
        if file_type == "video":
            kind = "screen_text"
        else:
            kind = text_content_kind(mime_type, match.page, file_type)
    else:
        return None
    if kind in ("utterance", "scene") and match.timestamp_start is None:
        return None
    return kind


def _passage_place(kind: str, match: MatchInfo) -> tuple[float | int | None, ...]:
    if kind == "utterance":
        return (match.timestamp_start, match.timestamp_end)
    if kind == "scene":
        return (match.timestamp_start,)
    return (match.chunk_index,)


def _vector_weight(match: MatchInfo) -> float:
    search_config = settings.search
    if match.match_type in _CLIP_TYPES:
        return getattr(
            search_config,
            _TYPE_WEIGHTS.get(match.match_type, "type_weight_clip"),
            search_config.type_weight_clip,
        )
    return getattr(search_config, _TYPE_WEIGHTS.get(match.match_type, ""), 1.0)


def _keyword_excerpt(match: MatchInfo, terms: tuple[str, ...]) -> str:
    """The keyword match's stored text, windowed around the first occurrence."""
    own = match.text
    stored = match.full_text if match.full_text is not None else own
    lowered = tuple(term.lower() for term in terms)
    if any(term in own.lower() for term in lowered):
        return own
    positions = [
        position
        for position in (stored.lower().find(term) for term in lowered)
        if position >= 0
    ]
    if not positions:
        return own
    start = max(min(positions) - _EXCERPT_LEAD, 0)
    excerpt = stored[start : start + _EXCERPT_LENGTH]
    if start > 0:
        excerpt = "…" + excerpt
    if start + _EXCERPT_LENGTH < len(stored):
        excerpt = excerpt + "…"
    return excerpt


def _frame_url(
    result: SearchResult, kind: str, start: float | None,
) -> str | None:
    if kind not in ("utterance", "scene", "screen_text") or start is None:
        return None
    if result.file_type != "video" or result.mime_type == LOFT_MIME:
        return None
    return _FRAME_URL.format(
        file_id=result.file_id, second=math.floor(start),
    )


def _frame_segment(
    file_id: str, chunk_index: int,
) -> tuple[float, float, list[str]] | None:
    """A screen-text passage's segment and its chunk texts, in index order."""
    with get_search_db_read() as session:
        row = session.execute(
            sql_text(
                "SELECT start_time, end_time FROM video_frame_texts "
                "WHERE file_id = :f AND chunk_index = :c"
            ),
            {"f": file_id, "c": chunk_index},
        ).fetchone()
        if row is None:
            return None
        chunks = [
            chunk.chunk_text
            for chunk in session.execute(
                sql_text(
                    "SELECT text AS chunk_text FROM video_frame_texts "
                    "WHERE file_id = :f AND start_time = :s AND end_time = :e "
                    "ORDER BY chunk_index"
                ),
                {"f": file_id, "s": row.start_time, "e": row.end_time},
            ).fetchall()
        ]
    return (row.start_time, row.end_time, chunks)


FrameLines = list[tuple[str, list[float]]]


@dataclass(frozen=True)
class FrameLineSegment:
    """One stored ``video_frame_lines`` row, its payload already decoded."""

    lines: FrameLines | None
    width: int | None
    height: int | None


def _decode_frame_lines(lines_json: str) -> FrameLines | None:
    """A stored ``lines_json`` as lines, or ``None`` when it is of another shape.

    Raises ``ValueError`` when the payload is not JSON at all; a reader treats
    that as a file it cannot read, not as a file without lines.
    """
    stored = json.loads(lines_json)
    if not isinstance(stored, list):
        return None
    lines: FrameLines = []
    for line in stored:
        if not isinstance(line, dict):
            return None
        text, quad = line.get("text"), line.get("quad")
        if not isinstance(text, str) or not isinstance(quad, list):
            return None
        lines.append((text, quad))
    return lines


def _frame_quad_is_usable(quad: list[Any]) -> bool:
    """Whether ``quad`` is eight finite numbers, as a stored quad must be."""
    return len(quad) == 8 and all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in quad
    )


def _usable_frame_lines(
    lines: FrameLines | None,
    chunks: list[str],
    merged: str | None = None,
) -> FrameLines | None:
    """The lines when they still describe the segment's chunks, else ``None``.

    ``merged`` is find's extra condition: the text find merges from the same
    chunks must be the lines' joined text for its offsets to be the segment's.
    """
    if not lines:
        return None
    joined = "\n".join(text for text, _quad in lines)
    if ContentExtractor.chunk_text(joined) != list(chunks):
        return None
    if merged is not None and merged != joined:
        return None
    if any(not _frame_quad_is_usable(quad) for _text, quad in lines):
        return None
    return lines


class FrameLineReader:
    """A request's stored frame lines, read once per file it is asked about.

    A file whose rows cannot be read gets no lines for the rest of the request,
    and one warning naming it.
    """

    def __init__(self) -> None:
        self._files: dict[
            str, dict[tuple[float, float], FrameLineSegment] | None
        ] = {}

    def segments(
        self, file_id: str,
    ) -> dict[tuple[float, float], FrameLineSegment] | None:
        if file_id not in self._files:
            self._files[file_id] = self._read(file_id)
        return self._files[file_id]

    def _read(
        self, file_id: str,
    ) -> dict[tuple[float, float], FrameLineSegment] | None:
        try:
            with get_search_db_read() as session:
                rows = session.execute(
                    sql_text(
                        "SELECT start_time, end_time, lines_json, "
                        "frame_width, frame_height FROM video_frame_lines "
                        "WHERE file_id = :f"
                    ),
                    {"f": file_id},
                ).fetchall()
            return {
                (row.start_time, row.end_time): FrameLineSegment(
                    lines=_decode_frame_lines(row.lines_json),
                    width=row.frame_width,
                    height=row.frame_height,
                )
                for row in rows
            }
        except Exception as exc:
            logger.warning(
                "Frame line boxes unavailable for %s: %s",
                file_id, type(exc).__name__,
            )
            return None


def _first_occurrence(text: str, terms: tuple[str, ...]) -> tuple[int, int] | None:
    """The first of ``terms`` in ``text``: earliest start, then longest."""
    folded = _ascii_lower(text)
    best: tuple[int, int] | None = None
    for term in terms:
        needle = _ascii_lower(term)
        if not needle:
            continue
        at = folded.find(needle)
        if at < 0:
            continue
        if (
            best is None
            or at < best[0]
            or (at == best[0] and at + len(needle) > best[1])
        ):
            best = (at, at + len(needle))
    return best


def _hit_line(
    lines: FrameLines, occurrence: tuple[int, int],
) -> tuple[list[float], list[float]] | None:
    """The first line the occurrence overlaps, and the fractions it covers."""
    at, stop_at = occurrence
    start = 0
    for text, quad in lines:
        end = start + len(text)
        if text and start < stop_at and at < end:
            return (
                quad,
                [
                    round((max(at, start) - start) / len(text), 4),
                    round((min(stop_at, end) - start) / len(text), 4),
                ],
            )
        start = end + 1
    return None


def _passage_line(
    reader: FrameLineReader,
    file_id: str,
    start: float,
    end: float,
    chunks: list[str],
    terms: tuple[str, ...],
) -> tuple[list[float], list[float], str] | None:
    """A keyword passage's line box, covered fractions and large frame URL."""
    segments = reader.segments(file_id)
    if segments is None:
        return None
    stored = segments.get((start, end))
    if stored is None:
        return None
    lines = _usable_frame_lines(stored.lines, chunks)
    if lines is None:
        return None
    occurrence = _first_occurrence(
        "\n".join(text for text, _quad in lines), terms,
    )
    if occurrence is None:
        return None
    hit = _hit_line(lines, occurrence)
    if hit is None:
        return None
    quad, match = hit
    return (quad, match, _FRAME_LINE_URL.format(file_id=file_id, start=start))


def _finish_passage(
    kind: str,
    matches: list[MatchInfo],
    result: SearchResult,
    section_titles: dict[int, str],
    terms: tuple[str, ...],
    reader: FrameLineReader,
) -> SearchPassage | None:
    vector_matches = [m for m in matches if m.channel == "vector"]
    keyword_matches = [m for m in matches if m.channel == "keyword"]
    best_vector = max(vector_matches, key=lambda m: m.score, default=None)
    best_keyword = max(keyword_matches, key=lambda m: m.score, default=None)

    start = end = page = section = section_title = chunk_index = None
    chunks: list[str] = []
    if kind in ("utterance", "scene"):
        start = matches[0].timestamp_start
        end = matches[0].timestamp_end
    elif kind == "section":
        section = matches[0].page
        section_title = section_titles.get(section) if section is not None else None
        chunk_index = matches[0].chunk_index
    elif kind == "page":
        page = matches[0].page
        chunk_index = matches[0].chunk_index
    elif kind == "screen_text":
        chunk_index = matches[0].chunk_index
        segment = (
            _frame_segment(result.file_id, chunk_index)
            if chunk_index is not None
            else None
        )
        if segment is None:
            return None
        start, end, chunks = segment
    elif kind in ("picture_text", "text"):
        chunk_index = matches[0].chunk_index

    if kind == "utterance":
        chunk_index = next(
            (
                m.transcript_chunk_index
                for m in keyword_matches
                if m.transcript_chunk_index is not None
            ),
            None,
        )

    if kind == "scene":
        text = ""
    elif best_keyword is not None:
        text = _keyword_excerpt(best_keyword, terms)
    else:
        text = best_vector.text if best_vector is not None else ""

    alpha = settings.search.alpha
    best_vector_score = max(
        (_vector_weight(m) * m.score for m in vector_matches), default=0.0,
    )
    best_keyword_score = max((m.score for m in keyword_matches), default=0.0)
    score = round(
        alpha * best_vector_score + (1.0 - alpha) * best_keyword_score, 4,
    )

    line_box: list[float] | None = None
    line_match: list[float] | None = None
    line_frame_url: str | None = None
    if (
        kind == "screen_text"
        and keyword_matches
        and result.mime_type != LOFT_MIME
        and start is not None
        and end is not None
    ):
        hit = _passage_line(reader, result.file_id, start, end, chunks, terms)
        if hit is not None:
            line_box, line_match, line_frame_url = hit

    return SearchPassage(
        kind=kind,  # type: ignore[arg-type]
        start=start,
        end=end,
        page=page,
        section=section,
        section_title=section_title,
        chunk_index=chunk_index,
        text=text,
        score=score,
        keyword=bool(keyword_matches),
        highlight_terms=terms if keyword_matches else (),
        frame_url=_frame_url(result, kind, start),
        line_box=line_box,
        line_match=line_match,
        line_frame_url=line_frame_url,
    )


def _passage_order(passage: SearchPassage) -> tuple[float, float, int, int]:
    return (
        -passage.score,
        passage.start if passage.start is not None else -1.0,
        passage.page
        if passage.page is not None
        else (passage.section if passage.section is not None else -1),
        passage.chunk_index if passage.chunk_index is not None else -1,
    )


def _build_passages(
    result: SearchResult,
    matches: list[MatchInfo],
    terms: tuple[str, ...],
    reader: FrameLineReader,
) -> tuple[SearchPassage, ...]:
    """One passage per distinct (kind, place) among ``matches``, by score."""
    section_titles = dict(result.section_titles)
    grouped: dict[tuple[str, tuple[float | int | None, ...]], list[MatchInfo]] = {}
    for match in matches:
        kind = _passage_kind(match, result.mime_type, result.file_type)
        if kind is None:
            continue
        key = (kind, _passage_place(kind, match))
        grouped.setdefault(key, []).append(match)

    passages = [
        passage
        for passage in (
            _finish_passage(kind, group, result, section_titles, terms, reader)
            for (kind, _place), group in grouped.items()
        )
        if passage is not None
    ]
    return tuple(sorted(passages, key=_passage_order))


# ---------------------------------------------------------------------------
# Similar files search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimilarFileResult:
    """A file similar to a given source file."""

    file_id: str
    drive: str
    filename: str
    file_type: str
    mime_type: str
    score: float
    match_type: str  # e.g. "clip", "tfidf", "clip+tfidf"
    primary_score: float | None = None
    secondary_score: float | None = None
    shared_keywords: tuple[dict, ...] = ()


@dataclass(frozen=True)
class SimilarSearchResult:
    """Complete result of a similar files search."""

    results: list[SimilarFileResult]
    source_keywords: tuple[dict, ...] = ()


# In-memory LRU cache for similar-files results.
# Previously persisted to a `similar_cache` table on disk, but virtiofs
# fsync semantics on Docker Desktop for Mac caused corruption under the
# wholesale-invalidate + per-request-rewrite churn pattern. Since these
# results are pure derivations of indexed data and cheap to rebuild,
# memory-only is the right durability tier.
#: How far past the plain "source rows + answer + slack" budget the
#: neighbour fetch may widen. Both vector tables mix embedding types and
#: MATCH ranks across all of them, so the requested type can be a small
#: minority of what comes back — measured at 15% for tfidf_keywords.
_NEIGHBOUR_FETCH_FACTORS = (1, 4, 16)
#: Ceiling on a single KNN, so a pathological index cannot turn one
#: similar-files call into a table scan.
_NEIGHBOUR_FETCH_MAX = 4096

_SIMILAR_CACHE_MAX = 2048
_similar_cache: "OrderedDict[str, SimilarSearchResult]" = OrderedDict()
_similar_cache_lock = threading.Lock()


def _build_similar_cache_key(
    file_id: str, limit: int, drive: str | None,
) -> str:
    """Build a cache key for similar files results."""
    return f"{file_id}:{limit}:{drive or '_'}"


def _similar_cache_get(key: str) -> "SimilarSearchResult | None":
    with _similar_cache_lock:
        result = _similar_cache.get(key)
        if result is not None:
            _similar_cache.move_to_end(key)
        return result


def _similar_cache_set(key: str, result: "SimilarSearchResult") -> None:
    with _similar_cache_lock:
        _similar_cache[key] = result
        _similar_cache.move_to_end(key)
        while len(_similar_cache) > _SIMILAR_CACHE_MAX:
            _similar_cache.popitem(last=False)


def invalidate_similar_cache() -> int:
    """Drop all similar files cache entries.

    Called on index updates (scan-complete, files-deleted, etc.).
    Returns number of evicted entries.
    """
    with _similar_cache_lock:
        count = len(_similar_cache)
        _similar_cache.clear()
    logger.info("Invalidated %d similar cache entries", count)
    return count


# Keyword bags are stored by ``_index_tfidf_keywords`` as a space-joined
# string in ``Embedding.content_preview``, whose column is capped at this
# many characters. A bag that reaches the cap may have lost the tail of
# its final word, so that word is dropped rather than matched as if whole.
_KEYWORD_PREVIEW_MAX = 200

# How many shared words a single result carries. The UI shows the first
# few; the rest are there for callers that want the whole overlap.
_SHARED_KEYWORDS_MAX = 10


def _parse_keyword_preview(preview: str | None) -> list[str]:
    """Split a stored keyword bag back into words, TF-IDF order intact."""
    if not preview:
        return []
    words = preview.split()
    if len(preview) >= _KEYWORD_PREVIEW_MAX and words:
        words.pop()
    return words


def _load_keyword_bags(file_ids: list[str]) -> dict[str, list[str]]:
    """Read the TF-IDF keyword bag of each given file, in one query."""
    if not file_ids:
        return {}
    with get_search_db_read() as session:
        rows = (
            session.query(Embedding.file_id, Embedding.content_preview)
            .filter(
                Embedding.file_id.in_(file_ids),
                Embedding.embedding_type == "tfidf_keywords",
            )
            .all()
        )
    return {
        row.file_id: _parse_keyword_preview(row.content_preview)
        for row in rows
    }


def _shared_keyword_map(
    source_id: str,
    bags: dict[str, list[str]],
) -> dict[str, list[dict]]:
    """Words the source and each candidate both carry.

    The overlap is a property of the pair, not of the leg that found it,
    so a result reached by the visual leg alone still reports the words
    it shares — and reports none when it shares none.

    Order follows the source's own TF-IDF ranking, which is the order
    the bag was stored in. The per-word scores are not stored, so none
    are reported.
    """
    source_words = list(dict.fromkeys(bags.get(source_id, [])))
    if not source_words:
        return {}
    shared: dict[str, list[dict]] = {}
    for file_id, words in bags.items():
        if file_id == source_id or not words:
            continue
        candidate_words = set(words)
        overlap = [
            {"word": w} for w in source_words if w in candidate_words
        ][:_SHARED_KEYWORDS_MAX]
        if overlap:
            shared[file_id] = overlap
    return shared


def find_similar(
    file_id: str,
    limit: int = 6,
    drive: str | None = None,
) -> SimilarSearchResult:
    """Find files similar to the given file using its existing embeddings.

    Selects the primary embedding type based on the file's type:
    - image/video: CLIP embeddings
    - audio: Whisper (text) embeddings
    - document/text: text_content embeddings
    - other: metadata embeddings

    For video files, TF-IDF on transcript text is used as the secondary
    signal instead of whisper embeddings (which lose topic information
    when averaged).

    Args:
        file_id: The source file ID.
        limit: Maximum number of similar files to return.
        drive: Optional drive filter (restricts results to this drive).

    Each result also carries the keywords it shares with the source,
    read from the bags both files were indexed with.

    Returns:
        List of similar files sorted by similarity score.
    """
    # Check cache first
    cache_key = _build_similar_cache_key(file_id, limit, drive)
    cached = _similar_cache_get(cache_key)
    if cached is not None:
        return cached

    with get_search_db_read() as session:
        source = (
            session.query(IndexedFile)
            .filter(
                IndexedFile.file_id == file_id,
                IndexedFile.active.is_(True),
            )
            .first()
        )
        if source is None:
            return SimilarSearchResult(results=[])

        file_type = source.file_type

    # Determine which embedding types to use based on file type
    primary_type, secondary_type = _select_embedding_types(file_type)

    primary_results = _find_similar_by_embedding(
        file_id, primary_type, limit * 2, drive,
    )

    # For video files, also search by pre-computed TF-IDF keyword embeddings
    secondary_results: list[dict] = []
    if secondary_type and secondary_type != primary_type:
        secondary_results = _find_similar_by_embedding(
            file_id, secondary_type, limit * 2, drive,
        )
        merged = _merge_similar_results(
            primary_results, secondary_results, limit,
        )
    else:
        merged = primary_results[:limit]

    # The words a result shares with the source come from the keyword
    # bags stored at index time (content_preview of each file's
    # tfidf_keywords row), so answering costs one indexed lookup and no
    # Janome or IDF rebuild. Only transcribed files carry a bag; for
    # everything else this is empty and no words are reported.
    keyword_bags = _load_keyword_bags(
        [file_id] + [r["file_id"] for r in merged],
    )
    source_keywords = [{"word": w} for w in keyword_bags.get(file_id, [])]
    shared_by_id = _shared_keyword_map(file_id, keyword_bags)

    # Build lookup maps for score breakdown and keywords
    primary_by_id = {r["file_id"]: r["score"] for r in primary_results}
    secondary_by_id = {r["file_id"]: r for r in secondary_results}

    result = SimilarSearchResult(
        results=[
            SimilarFileResult(
                file_id=r["file_id"],
                drive=r["drive"],
                filename=r["filename"],
                file_type=r["file_type"],
                mime_type=r["mime_type"],
                score=r["score"],
                match_type=(
                    f"{primary_type}+{secondary_type}"
                    if r["file_id"] in primary_by_id and r["file_id"] in secondary_by_id
                    else primary_type if r["file_id"] in primary_by_id
                    else secondary_type or primary_type
                ),
                primary_score=primary_by_id.get(r["file_id"]),
                secondary_score=(
                    secondary_by_id[r["file_id"]]["score"]
                    if r["file_id"] in secondary_by_id
                    else None
                ),
                shared_keywords=tuple(shared_by_id.get(r["file_id"], ())),
            )
            for r in merged
        ],
        source_keywords=tuple(source_keywords),
    )

    _similar_cache_set(cache_key, result)
    return result


def _merge_similar_results(
    primary: list[dict],
    secondary: list[dict],
    limit: int,
) -> list[dict]:
    """Merge results from primary and secondary sources.

    Both signals are normalized to [0, 1] and combined with equal
    weight.  This treats visual similarity (CLIP) and topic similarity
    (TF-IDF) as equally valuable signals:

      both:           0.5 * norm_primary + 0.5 * norm_secondary
      primary only:   norm_primary * single_signal_weight
      secondary only: norm_secondary * single_signal_weight

    Args:
        primary: Results from primary source (e.g. CLIP).
        secondary: Results from secondary source (e.g. TF-IDF).
        limit: Maximum results to return.

    Returns:
        Merged and sorted list of results.
    """
    primary_by_id = {r["file_id"]: r for r in primary}
    secondary_by_id = {r["file_id"]: r for r in secondary}

    # Normalize primary scores to [0, 1]
    if primary:
        pri_scores = [r["score"] for r in primary]
        pri_max = max(pri_scores)
        pri_min = min(pri_scores)
        pri_range = pri_max - pri_min
    else:
        pri_range = 0.0
        pri_max = 0.0
        pri_min = 0.0

    # Normalize secondary scores to [0, 1]
    if secondary:
        sec_scores = [r["score"] for r in secondary]
        sec_max = max(sec_scores)
        sec_min = min(sec_scores)
        sec_range = sec_max - sec_min
    else:
        sec_range = 0.0
        sec_max = 0.0
        sec_min = 0.0

    # Weight for results that have only one signal (mild penalty)
    single_signal_weight = 0.7

    merged: list[dict] = []
    all_file_ids = set(primary_by_id) | set(secondary_by_id)

    for fid in all_file_ids:
        p = primary_by_id.get(fid)
        s = secondary_by_id.get(fid)

        norm_pri = (
            (p["score"] - pri_min) / pri_range
            if p and pri_range > 0
            else 1.0 if p else None
        )
        norm_sec = (
            (s["score"] - sec_min) / sec_range
            if s and sec_range > 0
            else 1.0 if s else None
        )

        if norm_pri is not None and norm_sec is not None:
            score = 0.5 * norm_pri + 0.5 * norm_sec
        elif norm_pri is not None:
            score = norm_pri * single_signal_weight
        else:
            score = norm_sec * single_signal_weight

        # Use whichever source dict has the file metadata
        base = p if p else s
        merged.append({**base, "score": score})

    merged.sort(key=lambda r: r["score"], reverse=True)
    return merged[:limit]


def _select_embedding_types(
    file_type: str,
) -> tuple[str, str | None]:
    """Select primary and fallback embedding types based on file type.

    No metadata fallback: filename-based embeddings produce false positives
    for files with non-descriptive names (e.g. "IMG_1234.jpg", UUIDs).

    Returns:
        Tuple of (primary_type, fallback_type). fallback_type may be None.
    """
    # Spec 2026-05-02-thumbnail-clip-default-shallow-search.md:
    # the "find similar files" action uses the 1-frame route for
    # both images and videos (visual similarity of the gestalt /
    # main subject), not scene CLIP — which would surface "videos
    # that contain a similar scene" rather than "videos about the
    # same subject".
    type_map: dict[str, tuple[str, str | None]] = {
        "image": ("clip_thumbnail", None),
        "video": ("clip_thumbnail", "tfidf_keywords"),
        # Audio gets the same lexical second opinion as video, and needs
        # it more: it has no visual route at all, and an averaged whisper
        # vector carries so little topic that unrelated speech matches at
        # ~0.90 — a music track's nearest neighbours were gameplay
        # commentary. TF-IDF keywords are what actually name a subject.
        "audio": ("whisper", "tfidf_keywords"),
        "document": ("text_content", None),
    }
    return type_map.get(file_type, ("metadata", None))


def _visible_neighbours(
    session,
    embedding_ids: list[str],
    embedding_type: str,
    source_file_id: str,
    drive: str | None,
) -> list[tuple[str, str]]:
    """``(embedding_id, file_id)`` of the neighbours that may be shown.

    Rows of another type, of the source, of inactive files and of other
    drives are dropped.
    """
    visible_rows = [
        (emb_id, file_id)
        for emb_id, file_id, etype in embeddings_by_id(
            session,
            embedding_ids,
            Embedding.id,
            Embedding.file_id,
            Embedding.embedding_type,
        )
        if etype == embedding_type and file_id != source_file_id
    ]
    wanted_files = {
        file_id
        for file_id, file_drive, active, file_type in files_by_id(
            session,
            {file_id for _, file_id in visible_rows},
            IndexedFile.file_id,
            IndexedFile.drive,
            IndexedFile.active,
            IndexedFile.file_type,
        )
        if active
        and (not drive or file_drive == drive)
        and (
            derived_partition(embedding_type, "video") != FRAME_TEXT
            or file_type != "video"
        )
    }
    return [row for row in visible_rows if row[1] in wanted_files]


def _find_similar_by_embedding(
    file_id: str,
    embedding_type: str,
    limit: int,
    drive: str | None,
) -> list[dict]:
    """Find similar files using a specific embedding type.

    Averages all embeddings of the given type for the source file,
    then queries the appropriate vector table for nearest neighbors.

    Args:
        file_id: Source file ID.
        embedding_type: The embedding type to use.
        limit: Max results.
        drive: Optional drive filter.

    Returns:
        List of dicts with file info and similarity score.
    """
    # Determine which vector table to query. ``clip`` and
    # ``clip_thumbnail`` share ``vec_clip`` (same dim/model); other
    # types live in ``vec_text``.
    vec_table = validate_vector_table(
        "vec_clip"
        if embedding_type in ("clip", "clip_thumbnail")
        else "vec_text"
    )

    moved = False
    engine = get_search_engine()
    if embedding_type == "clip":
        with engine.connect() as conn:
            moved = frames_moved(conn)

    # For whisper embeddings, skip if transcript is too short to be meaningful.
    # BGM-only files often produce a single spurious word ("you", "the", etc.)
    # whose embedding matches everything.
    if embedding_type == "whisper":
        with get_search_db_read() as session:
            from app.models import TranscriptChunk
            chunks = (
                session.query(TranscriptChunk)
                .filter(TranscriptChunk.file_id == file_id)
                .all()
            )
            total_text = " ".join(c.text for c in chunks).strip()
            if len(total_text) < 20:
                logger.debug(
                    "Skipping whisper similar for %s: transcript too short (%d chars)",
                    file_id, len(total_text),
                )
                return []

    # Get the source file's embedding IDs
    with get_search_db_read() as session:
        source_embeddings = (
            session.query(Embedding.id, Embedding.vector_table)
            .filter(
                Embedding.file_id == file_id,
                Embedding.embedding_type == embedding_type,
            )
            .all()
        )

    if not source_embeddings:
        return []

    embedding_ids = [e.id for e in source_embeddings]

    # Retrieve vectors and compute average
    vectors: list[np.ndarray] = []

    if moved:
        with engine.connect() as conn:
            stored = {
                **read_frame_vectors(
                    conn,
                    [
                        e.id for e in source_embeddings
                        if e.vector_table == FRAME_TABLE
                    ],
                ),
                **read_vectors(
                    conn, "vec_clip",
                    [
                        e.id for e in source_embeddings
                        if e.vector_table != FRAME_TABLE
                    ],
                ),
            }
        vectors = [
            np.frombuffer(blob, dtype=np.float32) for blob in stored.values()
        ]
    else:
        with engine.connect() as conn:
            for eid in embedding_ids:
                row = conn.execute(
                    sql_text(
                        f"SELECT vector FROM {vec_table} "
                        f"WHERE embedding_id = :eid"
                    ),
                    {"eid": eid},
                ).fetchone()
                if row and row[0]:
                    vec = np.frombuffer(row[0], dtype=np.float32)
                    vectors.append(vec)

    if not vectors:
        return []

    # Average and normalize
    avg_vector = np.mean(vectors, axis=0)
    norm = np.linalg.norm(avg_vector)
    if norm > 0:
        avg_vector = avg_vector / norm

    # Query for nearest neighbors.
    # Must fetch enough to look past the source file's own embeddings
    # (e.g. a video with 89 CLIP frames will occupy the top ~89 slots).
    #
    # The partition constraint keeps the scan inside the requested type,
    # but drive, activity and the source itself are still filtered after
    # the KNN, so the fetch is widened until enough files survive them.
    source_count = len(embedding_ids)
    base_limit = source_count + limit + 20
    distances: dict[str, float] = {}
    frame_scores: dict[str, float] | None = None
    found_ids: list[str] = []

    for factor in _NEIGHBOUR_FETCH_FACTORS:
        asked = min(base_limit * factor, _NEIGHBOUR_FETCH_MAX)
        if moved:
            with engine.connect() as conn:
                scored = frame_knn(conn, avg_vector, asked, None)
            if not scored:
                return []
            frame_scores = dict(scored)
            found_ids = list(frame_scores)
            reached_end = len(scored) < asked
        else:
            with engine.connect() as conn:
                rows = conn.execute(
                    sql_text(
                        f"SELECT embedding_id, distance "
                        f"FROM {vec_table} "
                        f"WHERE vector MATCH :vec AND k = :k "
                        f"AND embedding_type = :type "
                        f"ORDER BY distance"
                    ),
                    {"vec": avg_vector.tobytes(), "k": asked, "type": embedding_type},
                ).fetchall()

            if not rows:
                return []

            distances = {row[0]: row[1] for row in rows}
            found_ids = list(distances)
            reached_end = len(rows) < asked
        if asked >= _NEIGHBOUR_FETCH_MAX or reached_end:
            # The table has nothing further to give.
            break
        with get_search_db_read() as session:
            usable = {
                fid for _, fid in _visible_neighbours(
                    session, found_ids, embedding_type, file_id, drive,
                )
            }
        if len(usable) >= limit:
            break

    # Only neighbours the viewer can be shown reach the quality filters, so
    # another drive's files cannot move their gap, margin or spread.
    with get_search_db_read() as session:
        neighbours = _visible_neighbours(
            session, found_ids, embedding_type, file_id, drive,
        )

        file_best_score: dict[str, float] = {}
        for emb_id, neighbour_file_id in neighbours:
            if frame_scores is not None:
                score = frame_scores[emb_id]
            else:
                score = _l2_to_cosine_similarity(distances.get(emb_id, 2.0))
            if score > file_best_score.get(neighbour_file_id, 0.0):
                file_best_score[neighbour_file_id] = score

        if not file_best_score:
            return []

        # --- Quality filters ---

        # 1. Remove near-identical scores (score >= 0.999) — these are
        #    duplicate embeddings from empty/trivial content (e.g. BGM
        #    files where Whisper outputs the same single word)
        file_best_score = {
            fid: s for fid, s in file_best_score.items() if s < 0.999
        }

        if not file_best_score:
            return []

        # 2. Absolute minimum score: below this, similarity is not
        #    meaningful regardless of relative ranking
        min_similar_score = 0.70
        file_best_score = {
            fid: s for fid, s in file_best_score.items()
            if s >= min_similar_score
        }

        if not file_best_score:
            return []

        # 3. Score gap analysis: if many candidates all have flat scores,
        #    the embedding doesn't meaningfully distinguish files.
        #    Only apply when there are enough candidates to compute
        #    a meaningful gap (>= 5); with few candidates, the absolute
        #    min_score threshold is sufficient.
        #    Skip when top_score is very high — uniform-high scores then
        #    mean "everything is genuinely similar" (e.g. long-running
        #    anime series with many episodes), not a non-discriminating
        #    embedding.
        scores = list(file_best_score.values())
        top_score = max(scores)
        uniform_high_threshold = 0.85

        if len(scores) >= 5 and top_score < uniform_high_threshold:
            mean_score = sum(scores) / len(scores)
            gap = top_score - mean_score

            if gap < 0.01:
                logger.debug(
                    "Similar search gap too small (%.4f) for %s via %s, "
                    "discarding %d candidates",
                    gap, file_id, embedding_type, len(scores),
                )
                return []

        # 4. Margin cutoff: keep only results within margin of top score
        margin = 0.05
        file_best_score = {
            fid: s for fid, s in file_best_score.items()
            if s >= top_score - margin
        }

        if not file_best_score:
            return []

        # 5. Spread check: if many candidates remain and all are
        #    bunched within a narrow band, the embedding doesn't
        #    meaningfully distinguish them. Use coefficient of
        #    variation (std/mean) which captures spread relative
        #    to the score level. Same uniform-high carve-out as the
        #    gap check above.
        scores = list(file_best_score.values())
        if len(scores) >= 5 and top_score < uniform_high_threshold:
            s_mean = sum(scores) / len(scores)
            s_std = (sum((s - s_mean) ** 2 for s in scores) / len(scores)) ** 0.5
            cv = s_std / s_mean if s_mean > 0 else 0.0
            if cv < 0.01:
                logger.debug(
                    "Similar search CV too small (%.4f) for %s via %s, "
                    "discarding %d candidates",
                    cv, file_id, embedding_type, len(scores),
                )
                return []

        # Get file metadata for matched files
        query = session.query(IndexedFile).filter(
            IndexedFile.file_id.in_(list(file_best_score.keys())),
            IndexedFile.active.is_(True),
        )
        if drive:
            query = query.filter(IndexedFile.drive == drive)

        files = {f.file_id: f for f in query.all()}

    # Build results sorted by score
    results: list[dict] = []
    for fid, score in sorted(file_best_score.items(), key=lambda x: (-x[1], x[0])):
        f = files.get(fid)
        if f is None:
            continue
        results.append({
            "file_id": f.file_id,
            "drive": f.drive,
            "filename": f.filename,
            "file_type": f.file_type,
            "mime_type": f.mime_type,
            "score": score,
        })
        if len(results) >= limit:
            break

    return results


# ---------------------------------------------------------------------------
# Cosine-similarity-based scoring (alternative to RRF)
# ---------------------------------------------------------------------------

_TYPE_WEIGHTS: dict[str, str] = {
    "metadata": "type_weight_metadata",
    "transcript": "type_weight_transcript",
    "text_content": "type_weight_text_content",
    "clip": "type_weight_clip",
    # ``clip_thumbnail`` ranks at parity with text-class signals because
    # it represents a deliberately-chosen single frame (no per-file
    # bias from frame count). Spec
    # 2026-05-02-thumbnail-clip-default-shallow-search.md.
    "clip_thumbnail": "type_weight_clip_thumbnail",
}


def _combine_scores_cosine(
    text_matches: list[_VectorMatch],
    clip_matches: list[_VectorMatch],
    keyword_matches: list[_KeywordMatch],
    transcript_keyword_matches: list[_TranscriptKeywordMatch],
    text_content_keyword_matches: list[_TextContentKeywordMatch] | None = None,
    retrieval_keyword_matches: list[_RetrievalKeywordMatch] | None = None,
) -> dict[str, _FileScore]:
    """Combine search results using weighted cosine similarity scores.

    Each file's score is the weighted maximum similarity across all sources.
    Uses config weights (alpha for vector vs keyword balance, type_weight_*
    for per-source weighting).
    """
    search_config = settings.search

    # Collect match info and per-source best scores
    file_matches: dict[str, list[MatchInfo]] = {}
    file_match_types: dict[str, set[str]] = {}
    # source → file_id → best score
    file_source_best: dict[str, dict[str, float]] = {
        "text_vector": {},
        "clip_vector": {},
        "keyword": {},
        "transcript_keyword": {},
        "text_content_keyword": {},
        "retrieval_keywords": {},
    }

    for m in text_matches:
        file_match_types.setdefault(m.file_id, set()).add(m.embedding_type)
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type=m.embedding_type,
            text=m.content_preview,
            score=m.score,
            timestamp_start=m.timestamp_start,
            timestamp_end=m.timestamp_end,
            page=m.page,
            chunk_index=m.chunk_index,
            channel="vector",
        ))
        weight = getattr(search_config, _TYPE_WEIGHTS.get(m.embedding_type, ""), 1.0)
        weighted = m.score * weight
        src = file_source_best["text_vector"]
        src[m.file_id] = max(src.get(m.file_id, 0.0), weighted)

    for m in clip_matches:
        # ``embedding_type`` is now opaque ("clip" or "clip_thumbnail");
        # surface it as the match_type so the UI can label hits and
        # apply the correct ``type_weight_*`` knob.
        match_label = m.embedding_type or "clip"
        file_match_types.setdefault(m.file_id, set()).add(match_label)
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type=match_label,
            text=m.content_preview,
            score=m.score,
            timestamp_start=m.timestamp_start,
            timestamp_end=m.timestamp_end,
            page=m.page,
            chunk_index=m.chunk_index,
            channel="vector",
        ))
        weight = getattr(
            search_config,
            _TYPE_WEIGHTS.get(match_label, "type_weight_clip"),
            search_config.type_weight_clip,
        )
        weighted = m.score * weight
        src = file_source_best["clip_vector"]
        src[m.file_id] = max(src.get(m.file_id, 0.0), weighted)

    for m in keyword_matches:
        file_match_types.setdefault(m.file_id, set()).add("keyword")
        src = file_source_best["keyword"]
        src[m.file_id] = max(src.get(m.file_id, 0.0), m.score)

    for m in transcript_keyword_matches:
        file_match_types.setdefault(m.file_id, set()).add("transcript_keyword")
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type="transcript",
            text=m.text,
            score=m.score,
            timestamp_start=m.timestamp_start,
            timestamp_end=m.timestamp_end,
            transcript_chunk_index=m.chunk_index,
            channel="keyword",
            full_text=m.full_text,
        ))
        src = file_source_best["transcript_keyword"]
        src[m.file_id] = max(src.get(m.file_id, 0.0), m.score)

    for m in (text_content_keyword_matches or []):
        file_match_types.setdefault(m.file_id, set()).add("text_content_keyword")
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type="text_content",
            text=m.text,
            score=m.score,
            page=m.page,
            chunk_index=m.chunk_index,
            channel="keyword",
            full_text=m.full_text,
        ))
        src = file_source_best["text_content_keyword"]
        src[m.file_id] = max(src.get(m.file_id, 0.0), m.score)

    # SIRA retrieval-keywords hits: chip-only MatchInfo (no time_range
    # / page) so search_merge.ts treats it as a badge rather than a
    # jump target. The score participates in best_keyword max() so a
    # file the LLM expanded to a relevant query still surfaces.
    for m in (retrieval_keyword_matches or []):
        file_match_types.setdefault(m.file_id, set()).add("retrieval_keywords")
        file_matches.setdefault(m.file_id, []).append(MatchInfo(
            match_type="retrieval_keywords",
            text=m.matched_keyword,
            score=m.score,
            channel="keyword",
        ))
        src = file_source_best["retrieval_keywords"]
        src[m.file_id] = max(src.get(m.file_id, 0.0), m.score)

    # Combine: alpha * best_vector + (1 - alpha) * best_keyword
    alpha = search_config.alpha
    all_file_ids: set[str] = set()
    for src_scores in file_source_best.values():
        all_file_ids.update(src_scores.keys())

    file_scores: dict[str, _FileScore] = {}
    for fid in all_file_ids:
        best_vector = max(
            file_source_best["text_vector"].get(fid, 0.0),
            file_source_best["clip_vector"].get(fid, 0.0),
        )
        best_keyword = max(
            file_source_best["keyword"].get(fid, 0.0),
            file_source_best["transcript_keyword"].get(fid, 0.0),
            file_source_best["text_content_keyword"].get(fid, 0.0),
            file_source_best["retrieval_keywords"].get(fid, 0.0),
        )
        combined = alpha * best_vector + (1.0 - alpha) * best_keyword
        file_scores[fid] = _FileScore(
            file_id=fid,
            combined_score=combined,
            matches=file_matches.get(fid, []),
            match_types=file_match_types.get(fid, set()),
        )

    return file_scores


@dataclass(frozen=True)
class SourceCounts:
    """Hit counts from each retrieval system (post-filter)."""

    text_vector: int
    clip_vector: int
    keyword: int
    transcript_keyword: int
    text_content_keyword: int = 0


@dataclass(frozen=True)
class CompareResponse:
    """Side-by-side comparison of RRF and cosine scoring."""

    rrf: SearchResponse
    cosine: SearchResponse
    rrf_no_cutoff: SearchResponse
    cosine_no_cutoff: SearchResponse
    source_counts: SourceCounts


def execute_search_compare(
    query: str,
    limit: int | None = None,
    file_type: str | None = None,
    drive: str | None = None,
) -> CompareResponse:
    """Execute search with both RRF and cosine scoring, for comparison."""
    search_config = settings.search
    effective_limit = min(
        limit or search_config.default_limit,
        search_config.max_limit,
    )
    candidates = search_config.rrf_candidates

    text_vector = embed_query(query)
    clip_vector = _safe_clip_embed(query)

    text_matches = _vector_search_text(text_vector, candidates, drive=drive)
    clip_matches = (
        _vector_search_clip(clip_vector, candidates, drive=drive)
        if clip_vector is not None
        else []
    )
    keyword_matches = _keyword_search(query, candidates, drive=drive)
    transcript_kw_matches = _keyword_search_transcripts(query, candidates, drive=drive)
    text_content_kw_matches = _keyword_search_text_content(query, candidates, drive=drive)

    source_counts = SourceCounts(
        text_vector=len(text_matches),
        clip_vector=len(clip_matches),
        keyword=len(keyword_matches),
        transcript_keyword=len(transcript_kw_matches),
        text_content_keyword=len(text_content_kw_matches),
    )

    # RRF scoring
    rrf_scores = _combine_scores_rrf(
        text_matches=text_matches,
        clip_matches=clip_matches,
        keyword_matches=keyword_matches,
        transcript_keyword_matches=transcript_kw_matches,
        text_content_keyword_matches=text_content_kw_matches,
        k=search_config.rrf_k,
    )
    rrf_results = _build_results(rrf_scores, file_type, drive, effective_limit)
    rrf_results_no_cutoff = _build_results(
        rrf_scores, file_type, drive, effective_limit, skip_cutoff=True,
    )

    # Cosine scoring
    cosine_scores = _combine_scores_cosine(
        text_matches=text_matches,
        clip_matches=clip_matches,
        keyword_matches=keyword_matches,
        transcript_keyword_matches=transcript_kw_matches,
        text_content_keyword_matches=text_content_kw_matches,
    )
    cosine_results = _build_results(cosine_scores, file_type, drive, effective_limit)
    cosine_results_no_cutoff = _build_results(
        cosine_scores, file_type, drive, effective_limit, skip_cutoff=True,
    )

    with get_search_db_read() as session:
        indexed_count = session.query(IndexedFile).filter(
            IndexedFile.active.is_(True)
        ).count()

    def _make_response(results: list[SearchResult]) -> SearchResponse:
        return SearchResponse(
            results=tuple(results),
            total=len(results),
            indexed_files=indexed_count,
            service_version=settings.service_version,
        )

    return CompareResponse(
        rrf=_make_response(rrf_results),
        cosine=_make_response(cosine_results),
        rrf_no_cutoff=_make_response(rrf_results_no_cutoff),
        cosine_no_cutoff=_make_response(cosine_results_no_cutoff),
        source_counts=source_counts,
    )


# --- Required-keyword hard filter (Phase 2 of structured retriever) ------
#
# A small layer on top of the existing FTS5 trigram tables that enforces
# "the user's required proper nouns must appear in this file" before
# any vector / RRF ranking happens. The structured query transform
# (``app.rag.query_transform.transform_query_structured``) decides which
# terms are required and what their kana / case / diacritic variants
# are; this module just runs the resulting OR-of-aliases clauses across
# the existing FTS tables and intersects the per-term file_id sets.
#
# Spec: docs/superpowers/specs/2026-04-30-required-semantic-hybrid-retrieval.md


def _build_required_or_clause(term: "RequiredTerm") -> str:
    """Build the FTS5 boolean clause for a single required-term group.

    All non-empty aliases are deduplicated, stripped of double-quotes
    (which cannot appear inside a phrase token), and joined with ``OR``.
    A single alias returns the bare phrase; multiple aliases are
    wrapped in parentheses so an outer ``AND`` join (across multiple
    required groups) keeps the precedence unambiguous.

    Returns the empty string when the term contributes nothing usable
    after sanitisation. Callers must skip empty clauses rather than
    issuing them — FTS5 raises on an empty MATCH.
    """
    seen: set[str] = set()
    aliases: list[str] = []
    for alias in term.aliases:
        if not isinstance(alias, str):
            continue
        sanitized = alias.replace('"', "").strip()
        if not sanitized or sanitized in seen:
            continue
        seen.add(sanitized)
        aliases.append(sanitized)
    if not aliases:
        return ""
    if len(aliases) == 1:
        return f'"{aliases[0]}"'
    return "(" + " OR ".join(f'"{a}"' for a in aliases) + ")"


def _fts_lookup_required(or_clause: str) -> set[str]:
    """Return file_ids matching the OR clause in any required-filter FTS table.

    The hard filter unions hits across the dual FTS5 surface: the
    legacy trigram tables (strong on CJK substring matching, but
    shatter Latin/Cyrillic/Hangul tokens) and the word-tokenized
    parallel tables introduced in Phase 3 (``unicode61 remove_diacritics 2``,
    strong on word-boundary languages and case/diacritic folding).
    Any single hit in any of the six tables passes the required term —
    callers benefit from substring-recall for CJK and word-precision
    for Latin without having to dispatch by language at the call site.

    Active-only filtering is applied at the end so soft-deleted /
    missing files do not show up. An empty ``or_clause`` returns the
    empty set (callers must already skip empties, this is a defence-
    in-depth check).
    """
    if not or_clause:
        return set()

    engine = get_search_engine()
    file_ids: set[str] = set()
    with engine.connect() as conn:
        for table_name in (
            "fts_files",
            "fts_transcripts",
            "fts_text_content",
            "fts_files_word",
            "fts_transcripts_word",
            "fts_text_content_word",
        ):
            sql = (
                f"SELECT DISTINCT file_id FROM {table_name} "
                f"WHERE {table_name} MATCH :q"
            )
            try:
                rows = conn.execute(
                    sql_text(sql), {"q": or_clause}
                ).fetchall()
            except Exception as e:  # pragma: no cover - FTS syntax safety net
                logger.warning(
                    "Required-filter FTS lookup failed on %s: %s",
                    table_name, e,
                )
                continue
            file_ids.update(row[0] for row in rows if row[0])

    if not file_ids:
        return set()

    with get_search_db_read() as session:
        active_ids = {
            row.file_id
            for row in session.query(IndexedFile.file_id)
            .filter(
                IndexedFile.file_id.in_(list(file_ids)),
                IndexedFile.active.is_(True),
            )
            .all()
        }
    return active_ids


def _required_keyword_filter(
    required: "tuple[RequiredTerm, ...]",
) -> set[str] | None:
    """Compute the AND-intersection of per-required-term FTS lookups.

    Semantics:

    * Empty ``required`` → returns ``None``. Callers should leave the
      effective ``file_id_scope`` unchanged (no hard filter).
    * Non-empty ``required`` with all terms degenerating to empty FTS
      clauses → also returns ``None`` (treated identically to "no
      hard filter" so an LLM emitting nothing usable does not nuke
      the entire pipeline).
    * Non-empty ``required`` with at least one usable term → returns
      the intersection ``set[str]`` of file_ids matching every usable
      term. Empty set means the hard filter dropped everything; the
      caller may then trigger Tier 3 fallback (demote required to
      semantic) per the spec §3.5.

    Per-term semantics within a group is OR across aliases; per-group
    semantics across multiple required terms is AND. The function
    short-circuits as soon as the running intersection is empty so
    pathological queries do not waste FTS lookups.
    """
    if not required:
        return None

    survivors: set[str] | None = None
    used_any_clause = False

    for term in required:
        clause = _build_required_or_clause(term)
        if not clause:
            continue
        used_any_clause = True
        ids = _fts_lookup_required(clause)
        if survivors is None:
            survivors = ids
        else:
            survivors = survivors & ids
        if not survivors:
            # AND with empty intersection ⇒ empty for the rest of the
            # chain; bail out before issuing further FTS queries.
            return set()

    if not used_any_clause:
        return None
    return survivors
