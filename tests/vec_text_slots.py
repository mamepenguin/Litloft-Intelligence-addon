"""Slots of the ``vec_text`` vec0 table, read from its shadow tables, and seeding that
puts the table at an exact number of dead slots (SPEC-ADDON-211).

sqlite-vec 0.1.6 gives every partition value chunks of its own, so one row in a
partition of its own allocates a whole chunk: that is how a test reaches 100,000 dead
slots with a few thousand rows instead of deleting 100,000.
"""

from __future__ import annotations

from sqlalchemy import text

from tests.frame_text_split_db import DOC, VIDEO, Row, add_rows, put_orphan
from tests.vec_partition_db import random_vector

PAD_PREFIX = "pad"


def chunk_size(index) -> int:
    with index.engine.connect() as conn:
        sizes = {r[0] for r in conn.execute(text("SELECT size FROM vec_text_chunks"))}
    assert len(sizes) == 1, sizes
    return sizes.pop()


def allocated(index) -> int:
    with index.engine.connect() as conn:
        return int(conn.execute(
            text("SELECT COALESCE(SUM(size), 0) FROM vec_text_chunks")
        ).scalar())


def live(index) -> int:
    with index.engine.connect() as conn:
        return int(conn.execute(text("SELECT COUNT(*) FROM vec_text_rowids")).scalar())


def dead(index) -> int:
    return allocated(index) - live(index)


def dead_by_partition(index) -> dict[str, int]:
    with index.engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT c.partition00, SUM(c.size), "
            "  (SELECT COUNT(*) FROM vec_text_rowids r WHERE r.chunk_id IN "
            "     (SELECT chunk_id FROM vec_text_chunks c2 "
            "      WHERE c2.partition00 IS c.partition00)) "
            "FROM vec_text_chunks c GROUP BY c.partition00"
        )).fetchall()
    return {r[0]: int(r[1]) - int(r[2]) for r in rows}


def layout(index) -> dict[str, list[tuple]]:
    """Every slot: the chunks with their sizes and partitions, and each row's place."""
    with index.engine.connect() as conn:
        return {
            "chunks": sorted(tuple(r) for r in conn.execute(text(
                "SELECT chunk_id, size, partition00 FROM vec_text_chunks"
            ))),
            "rowids": sorted(tuple(r) for r in conn.execute(text(
                "SELECT rowid, id, chunk_id, chunk_offset FROM vec_text_rowids"
            ))),
        }


def seed_real_rows(index, n: int = 20) -> dict[str, tuple[str, bytes]]:
    """Rows with an ``embeddings`` row: a document's text and a video's frame text,
    one of the latter in the ``text_content`` partition as an older build wrote it.

    Returns ``embedding_id -> (derived partition, vector bytes)``.
    """
    dim = index.dim("vec_text")
    rows = []
    for i in range(n):
        if i % 2 == 0:
            rows.append(Row("doc1", DOC, f"txt_doc1_{i}", "text_content",
                            random_vector(dim, 100 + i), partition="text_content",
                            chunk_index=i))
        else:
            rows.append(Row("vid1", VIDEO, f"txt_vid1_{i}_00000000", "text_content",
                            random_vector(dim, 100 + i), partition="frame_text",
                            chunk_index=i, start=float(i), end=float(i) + 1.0))
    rows.append(Row("vid1", VIDEO, "txt_vid1_misplaced", "text_content",
                    random_vector(dim, 99), partition="text_content", chunk_index=n,
                    start=float(n), end=float(n) + 1.0))
    add_rows(index, rows)
    return {
        r.emb_id: ("frame_text" if r.mime == VIDEO else "text_content", r.vector.tobytes())
        for r in rows
    }


def pad_to_dead(index, target: int, *, seed: int = 7000) -> list[str]:
    """Orphan rows (no ``embeddings`` row) in partitions of their own until ``vec_text``
    has exactly ``target`` dead slots. Returns the orphan ids."""
    dim = index.dim("vec_text")
    orphans: list[str] = []
    n = 0
    while dead(index) < target:
        emb = f"orphan_{n:05d}"
        index.put_vector(
            "vec_text", emb, random_vector(dim, seed + n),
            partition=f"{PAD_PREFIX}{n:03d}", drive="family",
        )
        orphans.append(emb)
        n += 1
    size = chunk_size(index)
    excess = dead(index) - target
    params = []
    for i in range(excess):
        pad = f"{PAD_PREFIX}{i // (size - 1):03d}"
        emb = f"orphan_fill_{i:06d}"
        params.append({
            "i": emb, "t": pad, "d": "family",
            "v": random_vector(dim, seed + 50_000 + i).tobytes(),
        })
        orphans.append(emb)
    if params:
        with index.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO vec_text(embedding_id, embedding_type, drive, vector) "
                    "VALUES (:i, :t, :d, :v)"
                ),
                params,
            )
    assert dead(index) == target, (dead(index), target)
    return orphans
