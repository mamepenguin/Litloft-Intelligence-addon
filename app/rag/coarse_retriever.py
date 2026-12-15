"""Stage 1 coarse retrieval: per-file shortlist by metadata embedding.

Drives the hierarchical RAG pipeline's first stage. Embeds the user's
raw natural-language query (NOT the keyword-transformed form — file
summaries are already domain vocabulary, see spec §4.2) and pulls the
top-K closest files from the ``metadata`` embedding channel,
restricted to a single drive (drive == security boundary).

Phase 1 logs the result without acting on it; Phase 2 feeds the
returned ``file_ids`` into ``app.search.search()`` as a scope filter.
"""

import asyncio
import json
from dataclasses import dataclass

from sqlalchemy import text as sql_text

from app.database import get_search_db_read, get_search_engine
from app.embedding_lookup import embeddings_by_id, files_by_id
from app.models import Embedding, IndexedFile
from app.search import _l2_to_cosine_similarity, _scoped_vector_rows
from app.vec_partition import is_text_drive_keyed
from app.workers.embedder import embed_query


@dataclass(frozen=True)
class ShortlistResult:
    """Result of Stage 1 coarse retrieval.

    ``file_ids`` is ordered by descending coarse score; ``scores`` is
    parallel to it. ``top_score`` is the maximum — 0.0 when the
    shortlist is empty so callers can compare against
    ``coarse_score_threshold`` without special-casing emptiness.
    ``drive_file_count`` is the active-file count for the drive,
    used by the small-drive bypass. ``exact_match_file_ids`` holds the
    files added by the rare-keyword lookup; they carry no score and are
    not part of ``file_ids``.
    """

    file_ids: tuple[str, ...]
    scores: tuple[float, ...]
    top_score: float
    drive_file_count: int
    exact_match_file_ids: tuple[str, ...] = ()


async def coarse_retrieve(
    query: str,
    drive: str,
    *,
    top_k: int,
    file_id_constraint: "frozenset[str] | list[str] | None" = None,
) -> ShortlistResult:
    """Compute a Stage 1 shortlist for ``drive`` from a raw query.

    Args:
        query: User's natural-language question. Embedded as-is —
            keyword extraction would strip the contextual phrasing
            that makes the summary embedding match meaningful.
        drive: Target drive name. Coarse retrieval is drive-scoped to
            preserve the drive-as-security-boundary invariant.
        top_k: Maximum shortlist size.
        file_id_constraint: The corpus to rank within, when the request
            has one. The KNN runs inside it (``_scoped_vector_rows``)
            rather than projecting the drive's top rows onto it, so a
            narrow corpus is never crowded out by nearer files outside.

    Returns:
        A ``ShortlistResult`` with file_ids ordered by descending
        cosine similarity. Empty file_ids + ``top_score=0.0`` when no
        metadata embeddings exist for this drive.
    """
    # Embedding model load is sync + CPU-bound; keep the event loop
    # responsive for concurrent SSE streams.
    query_vector = await asyncio.to_thread(embed_query, query)
    vec_bytes = query_vector.tobytes()

    # The unkeyed KNN reads only the ``metadata`` partition but spans every
    # drive, so other drives' summaries can fill a ``LIMIT :top_k`` before the
    # drive filter runs. Over-fetch so the filter has a generous pool.
    over_fetch = max(top_k * 50, 500)
    scope = None if file_id_constraint is None else list(file_id_constraint)

    def _query() -> tuple[list, int]:
        engine = get_search_engine()
        if scope is None:
            with engine.connect() as conn:
                drive_filter = "  AND drive = :drive " if is_text_drive_keyed(conn) else ""
                # sqlite-vec rejects ``ORDER BY ... LIMIT`` on the outer SELECT
                # when JOINs sit between the MATCH and the LIMIT — the LIMIT
                # cannot be pushed into the vec0 KNN scan, and vec0 fails with
                # "A LIMIT or 'k = ?' constraint is required on vec0 knn
                # queries". Isolate the KNN scan in a CTE so the limit binds
                # directly to vec_text, then JOIN the post-filter on the
                # over-fetched id set.
                rows = conn.execute(
                    sql_text(
                        "WITH knn AS ("
                        "  SELECT embedding_id, distance "
                        "  FROM vec_text "
                        "  WHERE vector MATCH :vec AND k = :over_fetch "
                        "  AND embedding_type = 'metadata' "
                        + drive_filter +
                        "  ORDER BY distance"
                        ") "
                        "SELECT i.file_id, knn.distance "
                        "FROM knn "
                        "JOIN embeddings e ON e.id = knn.embedding_id "
                        "JOIN indexed_files i ON i.file_id = e.file_id "
                        "WHERE e.embedding_type = 'metadata' "
                        "  AND i.drive = :drive "
                        "  AND i.active = 1 "
                        "ORDER BY knn.distance"
                    ),
                    {"vec": vec_bytes, "drive": drive, "over_fetch": over_fetch},
                ).fetchall()
        else:
            scoped = _scoped_vector_rows(
                engine,
                table="vec_text",
                vec_bytes=vec_bytes,
                limit=top_k,
                scope=scope,
                allowed_types=("metadata",),
                knn_sql=(
                    "SELECT embedding_id, distance "
                    "FROM vec_text "
                    "WHERE vector MATCH :vec "
                    "AND embedding_type = 'metadata' "
                    "ORDER BY distance "
                    "LIMIT :limit"
                ),
            )
            if not scoped:
                rows = []
            else:
                with engine.connect() as conn:
                    found = embeddings_by_id(
                        conn,
                        (eid for eid, _ in scoped),
                        Embedding.id,
                        Embedding.file_id,
                    )
                    visible_files = {
                        file_id
                        for file_id, file_drive, active in files_by_id(
                            conn,
                            {file_id for _, file_id in found},
                            IndexedFile.file_id,
                            IndexedFile.drive,
                            IndexedFile.active,
                        )
                        if file_drive == drive and active
                    }
                file_by_embedding = {
                    eid: file_id for eid, file_id in found if file_id in visible_files
                }
                rows = [
                    (file_by_embedding[eid], distance)
                    for eid, distance in scoped
                    if eid in file_by_embedding
                ]

        with get_search_db_read() as session:
            if scope is None:
                count_row = session.execute(
                    sql_text(
                        "SELECT COUNT(*) FROM indexed_files "
                        "WHERE drive = :drive AND active = 1"
                    ),
                    {"drive": drive},
                ).fetchone()
            else:
                count_row = session.execute(
                    sql_text(
                        "SELECT COUNT(*) FROM indexed_files "
                        "WHERE file_id IN (SELECT value FROM json_each(:scope)) "
                        "AND drive = :drive AND active = 1"
                    ),
                    {"scope": json.dumps(scope), "drive": drive},
                ).fetchone()
            drive_file_count = int(count_row[0]) if count_row else 0
        return rows, drive_file_count

    rows, drive_file_count = await asyncio.to_thread(_query)

    if not rows:
        return ShortlistResult(
            file_ids=(),
            scores=(),
            top_score=0.0,
            drive_file_count=drive_file_count,
        )

    # Dedupe per file_id keeping the smallest distance (best score).
    # The MATCH-against-metadata path normally gives one row per file
    # already, but the JOIN doesn't enforce that — defensive dedup.
    best_by_file: dict[str, float] = {}
    for fid, distance in rows:
        if fid not in best_by_file or distance < best_by_file[fid]:
            best_by_file[fid] = distance

    sorted_pairs = sorted(best_by_file.items(), key=lambda kv: kv[1])
    # Trim the over-fetched, post-filtered candidate pool down to the
    # caller-requested top_k. The over-fetch above is a defence against
    # sqlite-vec's global neighborhood selection — once the WHERE has
    # restricted us to target-drive metadata rows, the contractual
    # shortlist size is still ``top_k``.
    sorted_pairs = sorted_pairs[:top_k]
    file_ids = tuple(fid for fid, _ in sorted_pairs)
    scores = tuple(_l2_to_cosine_similarity(d) for _, d in sorted_pairs)
    top_score = scores[0] if scores else 0.0

    return ShortlistResult(
        file_ids=file_ids,
        scores=scores,
        top_score=top_score,
        drive_file_count=drive_file_count,
    )
