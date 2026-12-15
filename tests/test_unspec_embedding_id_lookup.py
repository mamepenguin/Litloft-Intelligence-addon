"""UNSPEC fix-embedding-id-lookup: a post-KNN embedding lookup probes the primary key.

Every path here runs the real function that turns vector ids into rows, on a
search DB built by ``init_search_db`` and never analysed (no ``sqlite_stat1``).
The statements those paths run are captured from the engine and each one that
reads ``embeddings`` with an id list is planned again: the id list must be
answered from ``sqlite_autoindex_embeddings_1 (id=?)``. With 500 ids on the
unfixed code the same paths walk an index on ``file_id``, ``active`` or
``vector_table`` instead.

Expectations below repeat what the existing per-feature tests hold for the
same rows: ``test_search_scene_segments_endpoint.py`` for segments,
``test_search_knn_partition.py`` for the CLIP channels,
``test_spec_addon_203_text_channel.py`` for the scoped text channel,
``test_search_scenes_endpoint.py`` for scene search,
``test_auto_tags.py`` for tag neighbours and ``test_ask_scope_retrieval.py``
for coarse retrieval.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest
from sqlalchemy import event, text

import app.database as database
from app import scene_segments, search as search_mod
from app.config import SearchConfig
from app.models import Embedding, IndexedFile
from app.rag import coarse_retriever as cr_mod
from app.workers import tag_knn
from tests.vec_partition_db import at_distance, search_index, unit  # noqa: F401
from tests.clip_frame_db import set_unmoved

HOME = "home"
OTHER = "elsewhere"

#: ``id IN (...)`` on ``embeddings`` itself, whether bare, aliased or over json_each.
_ID_LIST = re.compile(
    r"(?<![\w.])(?:(?:embeddings|e)\.)?id\s+IN\s*(?:\(|:)", re.IGNORECASE,
)
_EMBEDDINGS_ACCESS = re.compile(r"^(?:SEARCH|SCAN) (?:embeddings|e)\b")
_PRIMARY_KEY = "sqlite_autoindex_embeddings_1 (id=?)"

_MIME = {
    "video": "video/mp4",
    "document": "text/plain",
    "image": "image/jpeg",
    "audio": "audio/mpeg",
}


def _distance(score: float) -> float:
    return float(np.sqrt(2.0 * (1.0 - score)))


def _use_search_config(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        search_mod,
        "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**kwargs)),
    )


class World:
    """Files, embeddings and vec rows, written together like the indexer does."""

    def __init__(self, index):
        self.index = index
        set_unmoved(index)
        self.clip_dim = index.dim("vec_clip")
        self.text_dim = index.dim("vec_text")
        self._files: dict[str, dict] = {}
        self._rows: list[dict] = []

    def file(self, file_id, *, drive=HOME, active=True, file_type="video"):
        self._files[file_id] = {
            "drive": drive, "active": active, "file_type": file_type,
        }

    def row(self, emb_id, file_id, etype, table, score, timestamp=None):
        dim = self.clip_dim if table == "vec_clip" else self.text_dim
        axis = len(self._rows) + 1
        self._rows.append({
            "id": emb_id, "file_id": file_id, "etype": etype, "table": table,
            "vector": at_distance(dim, _distance(score), axis), "timestamp": timestamp,
        })

    def commit(self) -> None:
        with database.get_search_db() as session:
            session.add_all([
                IndexedFile(
                    file_id=file_id, drive=spec["drive"], filename=f"{file_id}.bin",
                    file_path=f"/drives/{spec['drive']}/{file_id}.bin",
                    file_type=spec["file_type"],
                    mime_type=_MIME[spec["file_type"]], file_size=1,
                    active=spec["active"],
                )
                for file_id, spec in self._files.items()
            ])
            session.add_all([
                Embedding(
                    id=row["id"], file_id=row["file_id"],
                    embedding_type=row["etype"], vector_table=row["table"],
                    timestamp_start=row["timestamp"], content_preview="x",
                )
                for row in self._rows
            ])
        with self.index.engine.begin() as conn:
            clip_rows = [row for row in self._rows if row["table"] == "vec_clip"]
            text_rows = [row for row in self._rows if row["table"] != "vec_clip"]
            if clip_rows:
                conn.execute(
                    text(
                        "INSERT INTO vec_clip(embedding_id, embedding_type, drive, vector) "
                        "VALUES (:i, :t, :d, :v)"
                    ),
                    [
                        {
                            "i": row["id"], "t": row["etype"],
                            "d": self._files[row["file_id"]]["drive"],
                            "v": row["vector"].astype(np.float32).tobytes(),
                        }
                        for row in clip_rows
                    ],
                )
            for table in {row["table"] for row in text_rows}:
                has_drive = "drive" in {
                    r[1] for r in conn.execute(text(f"PRAGMA table_info({table})"))
                }
                if has_drive:
                    conn.execute(
                        text(
                            f"INSERT INTO {table}"
                            "(embedding_id, embedding_type, drive, vector) "
                            "VALUES (:i, :t, :d, :v)"
                        ),
                        [
                            {
                                "i": row["id"], "t": row["etype"],
                                "d": self._files[row["file_id"]]["drive"],
                                "v": row["vector"].astype(np.float32).tobytes(),
                            }
                            for row in text_rows if row["table"] == table
                        ],
                    )
                    continue
                conn.execute(
                    text(
                        f"INSERT INTO {table}(embedding_id, embedding_type, vector) "
                        "VALUES (:i, :t, :v)"
                    ),
                    [
                        {
                            "i": row["id"], "t": row["etype"],
                            "v": row["vector"].astype(np.float32).tobytes(),
                        }
                        for row in text_rows if row["table"] == table
                    ],
                )
        self._files.clear()
        self._rows.clear()


class Reads:
    """Every statement the search engine ran, with the parameters it bound."""

    def __init__(self):
        self.entries: list[tuple[str, object]] = []

    def before(self, _conn, _cursor, statement, parameters, _context, _many):
        self.entries.append((statement, parameters))


@pytest.fixture()
def reads(search_index):  # noqa: F811
    log = Reads()
    event.listen(search_index.engine, "before_cursor_execute", log.before)
    try:
        yield log
    finally:
        event.remove(search_index.engine, "before_cursor_execute", log.before)


def _embedding_id_reads(entries):
    return [
        (statement, parameters)
        for statement, parameters in entries
        if statement.lstrip().upper().startswith("SELECT")
        and "embeddings" in statement.lower()
        and _ID_LIST.search(statement)
    ]


def _assert_primary_key_reads(index, reads) -> None:
    entries = list(reads.entries)
    id_reads = _embedding_id_reads(entries)
    assert id_reads, "no embeddings id-list lookup ran on this path"

    with index.engine.connect() as conn:
        assert conn.exec_driver_sql(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = 'sqlite_stat1'"
        ).scalar() == 0, "the plan must be the one an unanalysed search.db picks"

        for statement, parameters in id_reads:
            plan = [
                row[3]
                for row in conn.exec_driver_sql(
                    "EXPLAIN QUERY PLAN " + statement, parameters
                )
            ]
            access = [line for line in plan if _EMBEDDINGS_ACCESS.match(line)]
            assert access, f"embeddings was not read here: {plan} for {statement}"
            for line in access:
                assert _PRIMARY_KEY in line or "PRIMARY KEY" in line, (
                    f"{statement}\nreads embeddings by another index: {plan}"
                )


def test_scene_segment_seeds_read_embeddings_by_primary_key(
    search_index, reads,  # noqa: F811
):
    world = World(search_index)
    for i in range(20):
        world.file(f"v{i:02d}")
        for j in range(6):
            world.row(
                f"c{i:02d}{j}", f"v{i:02d}", "clip", "vec_clip",
                0.99 - (i * 6 + j) * 0.001, timestamp=float(j * 10),
            )
    world.commit()

    body = scene_segments.find_segments(
        unit(world.clip_dim, 0), "cat", HOME, limit=20, frames=120,
    )

    assert [(s.file_id, s.start) for s in body.segments] == [
        ("v00", 0.0), ("v01", 0.0),
    ]
    _assert_primary_key_reads(search_index, reads)


def test_clip_channel_reads_thumbnails_by_primary_key(
    search_index, reads, monkeypatch,  # noqa: F811
):
    _use_search_config(
        monkeypatch, min_score_clip_thumbnail=-1.0, min_score_clip=-1.0,
        score_cutoff_margin=0.05,
    )
    world = World(search_index)
    for i in range(200):
        world.file(f"t{i:03d}")
        world.row(f"th{i:03d}", f"t{i:03d}", "clip_thumbnail", "vec_clip",
                  0.90 - i * 0.001)
    for i in range(40):
        world.file(f"o{i:02d}", drive=OTHER)
        world.row(f"oth{i:02d}", f"o{i:02d}", "clip_thumbnail", "vec_clip",
                  0.10 - i * 0.001)
    for i in range(10):
        world.file(f"gone{i}", active=False)
        world.row(f"g{i:02d}", f"gone{i}", "clip_thumbnail", "vec_clip",
                  0.05 - i * 0.001)
    world.commit()

    matches = search_mod._vector_search_clip(
        unit(world.clip_dim, 0), 50, drive=HOME,
    )

    assert [m.file_id for m in matches] == [f"t{i:03d}" for i in range(50)]
    _assert_primary_key_reads(search_index, reads)


def test_clip_channel_reads_scenes_by_primary_key(
    search_index, reads, monkeypatch,  # noqa: F811
):
    _use_search_config(
        monkeypatch, min_score_clip_thumbnail=-1.0, min_score_clip=-1.0,
        score_cutoff_margin=0.05,
    )
    world = World(search_index)
    for i in range(120):
        file_id = f"v{i // 6:02d}"
        world.file(file_id)
        world.row(f"sc{i:03d}", file_id, "clip", "vec_clip",
                  0.95 - i * 0.001, timestamp=float(i % 6 * 10))
    for i in range(40):
        world.file(f"t{i:02d}")
        world.row(f"th{i:02d}", f"t{i:02d}", "clip_thumbnail", "vec_clip",
                  0.50 - i * 0.001)
    world.commit()

    matches = search_mod._vector_search_clip(
        unit(world.clip_dim, 0), 50, include_scene_clip=True, drive=HOME,
    )

    assert len(matches) == 50
    assert {m.embedding_type for m in matches} == {"clip"}
    _assert_primary_key_reads(search_index, reads)


def test_scoped_text_search_reads_embeddings_by_primary_key(
    search_index, reads, monkeypatch,  # noqa: F811
):
    _use_search_config(
        monkeypatch, min_score_text=-1.0, score_cutoff_margin=0.1,
    )
    monkeypatch.setattr(search_mod, "_SCOPE_EXACT_ROWS", 10)
    world = World(search_index)
    scope = []
    for i in range(40):
        world.file(f"d{i:02d}", file_type="document")
        scope.append(f"d{i:02d}")
        for j in range(5):
            world.row(
                f"tx{i:02d}{j}", f"d{i:02d}", "text_content", "vec_text",
                0.90 - (i * 5 + j) * 0.001,
            )
    world.commit()

    matches = search_mod._vector_search_text(
        unit(world.text_dim, 0), 50, file_id_constraint=scope,
    )

    assert [m.file_id for m in matches] == [f"d{i // 5:02d}" for i in range(50)]
    _assert_primary_key_reads(search_index, reads)


def test_scoped_text_search_drops_rows_outside_the_scope_however_near(
    search_index, monkeypatch,  # noqa: F811
):
    """The widened KNN window holds nearer rows outside the scope; only the
    scope filter keeps them out of the answer."""
    _use_search_config(
        monkeypatch, min_score_text=-1.0, score_cutoff_margin=0.1,
    )
    monkeypatch.setattr(search_mod, "_SCOPE_EXACT_ROWS", 10)
    world = World(search_index)
    for i in range(40):
        world.file(f"out{i:02d}", file_type="document")
        for j in range(5):
            world.row(
                f"x{i:02d}{j}", f"out{i:02d}", "text_content", "vec_text",
                0.99 - (i * 5 + j) * 0.0001,
            )
    scope = []
    for i in range(8):
        world.file(f"d{i:02d}", file_type="document")
        scope.append(f"d{i:02d}")
        for j in range(5):
            world.row(
                f"tx{i:02d}{j}", f"d{i:02d}", "text_content", "vec_text",
                0.50 - (i * 5 + j) * 0.001,
            )
    world.commit()

    matches = search_mod._vector_search_text(
        unit(world.text_dim, 0), 50, file_id_constraint=scope,
    )

    assert [m.file_id for m in matches] == [f"d{i // 5:02d}" for i in range(40)]


def test_document_search_reads_embeddings_by_primary_key(
    search_index, reads, monkeypatch,  # noqa: F811
):
    _use_search_config(
        monkeypatch, min_score_text=-1.0, score_cutoff_margin=0.1,
    )
    world = World(search_index)
    for i in range(40):
        world.file(f"d{i:02d}", file_type="document")
        for j in range(5):
            world.row(
                f"tx{i:02d}{j}", f"d{i:02d}", "text_content", "vec_text",
                0.90 - (i * 5 + j) * 0.001,
            )
    world.file("pic", file_type="image")
    world.row("picv", "pic", "text_content", "vec_text", 0.99)
    world.commit()

    documents = search_mod.search_documents(
        unit(world.text_dim, 0), HOME, limit=10,
    )

    assert [m.file_id for m in documents] == [f"d{i:02d}" for i in range(10)]
    _assert_primary_key_reads(search_index, reads)


def test_visible_neighbours_reads_embeddings_by_primary_key(
    search_index, reads,  # noqa: F811
):
    world = World(search_index)
    ids = []
    for i in range(20):
        world.file(f"v{i:02d}")
        for j in range(6):
            emb_id = f"c{i:02d}{j}"
            ids.append(emb_id)
            world.row(emb_id, f"v{i:02d}", "clip", "vec_clip", 0.9 - len(ids) * 1e-4)
    world.file("theirs", drive=OTHER)
    world.row("elsewhere", "theirs", "clip", "vec_clip", 0.5)
    world.commit()

    with database.get_search_db_read() as session:
        pairs = search_mod._visible_neighbours(
            session, ids, "clip", "v00", HOME,
        )

    assert len(pairs) == 114
    assert all(file_id != "v00" for _, file_id in pairs)
    _assert_primary_key_reads(search_index, reads)


def test_similar_files_with_equal_scores_are_ordered_by_file_id(search_index):  # noqa: F811
    """Equal scores must not be ordered by the order a lookup reads rows in."""
    dim = search_index.dim("vec_clip")
    rows = [("src", HOME, True, "e_src", "clip_thumbnail", "vec_clip", unit(dim, 0))]
    tied = ["zz", "0b", "aa", "0X"]
    rows += [
        (name, HOME, True, f"e_t{9 - sorted(tied).index(name)}", "clip_thumbnail", "vec_clip",
         at_distance(dim, 0.30, i))
        for i, name in enumerate(tied)
    ]
    rows += [
        (f"c{i}", HOME, True, f"e_c{i}", "clip_thumbnail", "vec_clip",
         at_distance(dim, 0.34 + 0.02 * i, 10 + i))
        for i in range(6)
    ]
    search_index.add_many(rows)

    results = search_mod._find_similar_by_embedding("src", "clip_thumbnail", 10, HOME)

    assert [r["file_id"] for r in results[:4]] == sorted(tied)


def test_tag_neighbours_read_embeddings_by_primary_key(
    search_index, reads,  # noqa: F811
):
    world = World(search_index)
    ids = []
    for i in range(20):
        world.file(f"v{i:02d}")
        for j in range(6):
            emb_id = f"c{i:02d}{j}"
            ids.append(emb_id)
            world.row(emb_id, f"v{i:02d}", "clip", "vec_clip", 0.9 - len(ids) * 1e-4)
    world.file("theirs", drive=OTHER)
    world.row("elsewhere", "theirs", "clip", "vec_clip", 0.5)
    world.file("trashed", active=False)
    world.row("gone", "trashed", "clip", "vec_clip", 0.95)
    world.commit()

    mapping = tag_knn._in_drive_file_ids(ids + ["elsewhere", "gone"], "v00", HOME)

    assert len(mapping) == 114
    assert all(file_id != "v00" for file_id in mapping.values())
    assert "elsewhere" not in mapping and "gone" not in mapping
    _assert_primary_key_reads(search_index, reads)


async def test_coarse_retrieval_scope_reads_embeddings_by_primary_key(
    search_index, reads, monkeypatch,  # noqa: F811
):
    monkeypatch.setattr(search_mod, "_SCOPE_EXACT_ROWS", 10)
    monkeypatch.setattr(
        cr_mod, "embed_query", lambda _query: unit(search_index.dim("vec_text"), 0),
    )
    world = World(search_index)
    scope = []
    for i in range(40):
        world.file(f"m{i:02d}", file_type="document")
        scope.append(f"m{i:02d}")
        for j in range(5):
            world.row(
                f"mt{i:02d}{j}", f"m{i:02d}", "metadata", "vec_text",
                0.90 - (i * 5 + j) * 0.001,
            )
    world.commit()

    result = await cr_mod.coarse_retrieve(
        "budget", HOME, top_k=20, file_id_constraint=scope,
    )

    assert result.file_ids == ("m00", "m01", "m02", "m03")
    _assert_primary_key_reads(search_index, reads)


async def test_coarse_retrieval_scope_drops_other_drives_and_inactive_files(
    search_index, monkeypatch,  # noqa: F811
):
    """A scope is a file list, not a visibility grant: a nearer candidate of
    another drive or of an inactive file still belongs to nobody here."""
    monkeypatch.setattr(search_mod, "_SCOPE_EXACT_ROWS", 10)
    monkeypatch.setattr(
        cr_mod, "embed_query", lambda _query: unit(search_index.dim("vec_text"), 0),
    )
    world = World(search_index)
    world.file("o00", drive=OTHER, file_type="document")
    for j in range(4):
        world.row(f"ot{j}", "o00", "metadata", "vec_text", 0.99 - j * 0.0001)
    world.file("gone0", active=False, file_type="document")
    for j in range(4):
        world.row(f"gt{j}", "gone0", "metadata", "vec_text", 0.98 - j * 0.0001)
    for i in range(4):
        world.file(f"m{i:02d}", file_type="document")
        for j in range(5):
            world.row(
                f"mt{i:02d}{j}", f"m{i:02d}", "metadata", "vec_text",
                0.50 - (i * 5 + j) * 0.001,
            )
    world.commit()
    scope = ["o00", "gone0", "m00", "m01", "m02", "m03"]

    result = await cr_mod.coarse_retrieve(
        "budget", HOME, top_k=20, file_id_constraint=scope,
    )

    assert result.file_ids[0] == "m00"
    assert not {"o00", "gone0"} & set(result.file_ids)


def test_partition_repair_reads_embeddings_by_primary_key(
    search_index, reads,  # noqa: F811
):
    from app.vec_partition import repair_unkeyed_rows

    world = World(search_index)
    for i in range(60):
        world.file(f"r{i:02d}", file_type="document")
        world.row(f"x{i:02d}", f"r{i:02d}", "text_content", "vec_text", 0.9)
    world.commit()

    with search_index.engine.begin() as conn:
        conn.execute(text("DELETE FROM vec_text"))
        conn.execute(
            text("INSERT INTO vec_text(embedding_id, vector) VALUES (:i, :v)"),
            [
                {"i": f"x{i:02d}", "v": unit(world.text_dim, 0).tobytes()}
                for i in range(60)
            ],
        )

    assert repair_unkeyed_rows(search_index.engine) == {"rekeyed": 60, "dropped": 0}
    _assert_primary_key_reads(search_index, reads)
