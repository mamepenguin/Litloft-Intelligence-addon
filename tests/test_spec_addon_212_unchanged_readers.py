"""SPEC-ADDON-212 item 5, I8 and I10: the ``vec_text`` readers outside the three
drive-scoped KNNs return the same rows and distances in the keyed state as in the
unkeyed state, and the previous build's insert and KNN work on a keyed table.

Each reader runs on the keyed table ``init_search_db`` created, then on the same rows
with the key removed. The rows span three drives, NULL row drives and stale row
drives, with more rows of each kind than any depth asked for, so a reader that
started constraining by drive would differ.
"""

from __future__ import annotations

import dataclasses

import pytest
from sqlalchemy import text

import app.database as database
from app import search as search_mod
from app.config import SearchConfig
from app.models import TranscriptChunk
from tests.frame_text_split_db import set_split
from tests.search_endpoint_db import search_index  # noqa: F401
from tests.text_drive_db import (
    FILE_DRIVE,
    HOME,
    NULL,
    OTHER,
    THIRD,
    VIDEO,
    Texts,
    is_keyed,
    unkey,
)
from tests.vec_partition_db import at_distance, random_vector, unit

PERMISSIVE = dict(score_gap_threshold=0.0, min_score_text=-1.0, score_cutoff_margin=10.0)


def _use_search_config(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**kwargs)),
    )


def _doc_id(file_id: str, chunk: int) -> str:
    """The id shape the document writer gives a chunk's row."""
    return f"txt_{file_id}_{chunk}_aaaaaaaa"


@pytest.fixture()
def seeded(search_index, monkeypatch):  # noqa: F811
    """``vec_text`` as ``init_search_db`` created it, holding documents, metadata and a
    transcript of three drives; a fifth of each drive's rows carry a NULL row drive,
    and some rows a stale row drive."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    set_split(search_index)
    t = Texts(search_index)
    dim = t.dim
    t.row("src", "text_content", unit(dim, 0), emb_id="e_src", chunk_index=0)
    n = 0
    for drive in (HOME, OTHER, THIRD):
        for i in range(40):
            n += 1
            row_drive = NULL if i % 5 == 0 else FILE_DRIVE
            doc = f"{drive}_doc{i // 4}"
            t.row(doc, "text_content", at_distance(dim, 0.2 + 0.01 * (n % 50), n),
                  drive=drive, emb_id=_doc_id(doc, i % 4), chunk_index=i % 4,
                  row_drive=row_drive)
            t.row(f"{drive}_vid{i // 4}", "metadata",
                  at_distance(dim, 0.15 + 0.01 * (n % 50), 400 + n), mime=VIDEO, drive=drive,
                  row_drive=row_drive)
    t.row("stale_doc", "text_content", at_distance(dim, 0.21, 900), row_drive=OTHER,
          emb_id=_doc_id("stale_doc", 0), chunk_index=0)
    for i, row_drive in enumerate((FILE_DRIVE, NULL, OTHER)):
        t.row("askdoc", "text_content", at_distance(dim, 0.05 + 0.01 * i, 1500 + i),
              emb_id=_doc_id("askdoc", i), chunk_index=i, row_drive=row_drive)
    with database.get_search_db() as s:
        s.add_all([
            TranscriptChunk(
                file_id="tvid", chunk_index=i, text=f"utterance {i}",
                timestamp_start=10.0 * i, timestamp_end=10.0 * i + 5.0,
            )
            for i in range(3)
        ])
    for i, row_drive in enumerate((FILE_DRIVE, NULL, OTHER)):
        t.row("tvid", "whisper", at_distance(dim, 0.40 + 0.05 * i, 2000 + i), mime=VIDEO,
              emb_id=f"wh_tvid_{i}_aaaaaaaa", start=10.0 * i, end=10.0 * i + 5.0,
              preview=f"utterance {i}", row_drive=row_drive)
    t.commit()
    return search_index


def _both_states(index, read):
    assert is_keyed(index), index.create_sql("vec_text")
    keyed = read()
    unkey(index)
    unkeyed = read()
    return keyed, unkeyed


def _matches(ms):
    return sorted((m.embedding_id, round(m.score, 6)) for m in ms)


def test_spec_addon_212_i10_the_scoped_text_path_is_the_same_in_both_states(seeded):
    constraint = [f"{HOME}_doc0", f"{HOME}_doc1", f"{OTHER}_vid1", "stale_doc", "tvid"]

    def read():
        return _matches(search_mod._vector_search_text(
            unit(seeded.dim("vec_text"), 0), 20, mode="precision",
            file_id_constraint=constraint,
        ))

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed


def test_spec_addon_212_i10_similar_files_are_the_same_in_both_states(seeded):
    def read():
        return [
            (r["file_id"], round(r["score"], 6))
            for r in search_mod._find_similar_by_embedding("src", "text_content", 6, HOME)
        ]

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed


def test_spec_addon_212_i10_asks_per_file_document_read_is_the_same_in_both_states(seeded):
    from app.rag.context import _fetch_document_chunks_by_vector

    dim = seeded.dim("vec_text")

    def read():
        return {
            file_id: sorted(_fetch_document_chunks_by_vector(file_id, unit(dim, 0), 3))
            for file_id in ("askdoc", f"{HOME}_doc0", f"{OTHER}_doc2", "stale_doc")
        }

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed["askdoc"] == [0, 1, 2]
    assert keyed == unkeyed


def test_spec_addon_212_i10_asks_per_file_transcript_read_is_the_same_in_both_states(seeded):
    from app.rag.context import _fetch_transcript_chunks_by_vector

    dim = seeded.dim("vec_text")

    def read():
        return sorted(
            (round(s, 3), round(e, 3))
            for _, s, e in _fetch_transcript_chunks_by_vector("tvid", unit(dim, 0), 3)
        )

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed


def test_spec_addon_212_i10_reads_by_id_are_the_same_in_both_states(seeded):
    from app.vec_partition import read_vectors

    stored = [e for e, _, _ in seeded.embeddings()]
    wanted = stored + ["missing"]

    def read():
        with seeded.engine.connect() as conn:
            return {
                k: bytes(v) for k, v in dict(read_vectors(conn, "vec_text", wanted)).items()
            }

    keyed, unkeyed = _both_states(seeded, read)

    assert len(keyed) == len(stored)
    assert keyed == unkeyed


# ---------------------------------------------------------------------------
# I8: the previous build against a keyed vec_text
# ---------------------------------------------------------------------------


def _knn(index, vector, k, etype) -> list[tuple[str, float]]:
    sql = "SELECT embedding_id, distance FROM vec_text WHERE vector MATCH :v AND k = :k"
    params = {"v": vector.tobytes(), "k": k}
    if etype is not None:
        sql += " AND embedding_type = :t"
        params["t"] = etype
    with index.engine.connect() as conn:
        return sorted(
            ((r[0], round(float(r[1]), 6)) for r in conn.execute(
                text(sql + " ORDER BY distance"), params,
            )),
            key=lambda r: (r[1], r[0]),
        )


def test_spec_addon_212_i8_an_older_builds_insert_succeeds_and_its_type_knn_matches_the_unkeyed_table(
    search_index,  # noqa: F811
):
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    t = Texts(search_index)
    for i in range(40):
        drive = (HOME, OTHER, THIRD)[i % 3]
        t.row(f"v{i}", "whisper", random_vector(t.dim, i), mime=VIDEO, drive=drive)
        t.row(f"d{i}", "text_content", random_vector(t.dim, 2000 + i), drive=drive)
    t.commit()
    dim = search_index.dim("vec_text")
    search_index.add_file("old", drive=HOME)
    for n in range(5):
        search_index.add_embedding(f"old{n}", "old", "whisper", "vec_text")
        search_index.put_vector("vec_text", f"old{n}", random_vector(dim, 500 + n),
                                partition="whisper")
    probe = random_vector(dim, 4242)

    keyed = _knn(search_index, probe, 12, "whisper")
    keyed_any = _knn(search_index, probe, 12, None)
    unkey(search_index)
    unkeyed = _knn(search_index, probe, 12, "whisper")
    unkeyed_any = _knn(search_index, probe, 12, None)

    assert len(keyed) == 12
    assert keyed == unkeyed
    assert len(keyed_any) == 12
    assert keyed_any == unkeyed_any
