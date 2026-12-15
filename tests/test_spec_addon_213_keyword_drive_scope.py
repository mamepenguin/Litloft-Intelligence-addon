"""SPEC-ADDON-213: a keyword channel given a drive keeps the best ``limit`` rows of
that drive's active files, so another drive's, an inactive file's or an orphan's
better-ranked rows no longer crowd them out.

Bodies are 20 words with ``k`` of them the query term, so a larger ``k`` ranks
better and rows with different ``k`` never tie. The expected order and scores are
read from the FTS table itself (``rank`` of a plain ``MATCH``), filtered by the
seeded drives in Python.
"""

from __future__ import annotations

import dataclasses
import logging
import re

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import app.database as database
from app import search as search_mod
from app.config import SearchConfig
from tests.search_endpoint_db import (  # noqa: F401
    Seed,
    api,
    patch_everywhere,
    search_index,
    statements,
)
from tests.vec_partition_db import unit

HOME = "family"
OTHER = "elsewhere"
TERM = "budget"
WORDS = 20
RRF_CANDIDATES = 50

PERMISSIVE = dict(score_gap_threshold=0.0, min_score_text=-1.0, score_cutoff_margin=10.0)

CHANNELS = {
    "fts_files": "_keyword_search",
    "fts_transcripts": "_keyword_search_transcripts",
    "fts_text_content": "_keyword_search_text_content",
    "fts_retrieval_keywords": "_keyword_search_retrieval_keywords",
}
CHUNKED = ("fts_transcripts", "fts_text_content")
FTS_TABLES = list(CHANNELS)
CROWDERS = ["other_drive", "inactive", "orphan"]


def _body(k: int) -> str:
    return " ".join([TERM] * k + ["filler"] * (WORDS - k))


class World:
    """Seeds one channel's FTS table and remembers each file's drive and state."""

    def __init__(self, index, table: str):
        self.index = index
        self.table = table
        self.seed = Seed(index)
        self.files: dict[str, tuple[str, bool] | None] = {}

    def file(self, file_id: str, *, drive: str = HOME, active: bool = True,
             mime: str = "text/plain") -> None:
        self.seed.file(file_id, drive=drive, active=active, mime=mime)
        self.files[file_id] = (drive, active)

    def orphan(self, file_id: str) -> None:
        self.files[file_id] = None

    def row(self, file_id: str, k: int, chunk: int = 0) -> None:
        body = _body(k)
        if self.table == "fts_files":
            self.seed.file_metadata(file_id, body, "")
        elif self.table == "fts_transcripts":
            self.seed.transcript(file_id, chunk, body, times=(float(chunk), chunk + 1.0))
        elif self.table == "fts_text_content":
            self.seed.text_chunk(file_id, chunk, body)
        else:
            self.index.sql(
                "INSERT INTO fts_retrieval_keywords(file_id, keywords) VALUES (:f, :k)",
                f=file_id, k=body,
            )

    def crowd(self, kind: str, n: int, *, k: int = WORDS, prefix: str = "") -> list[str]:
        ids = []
        for i in range(n):
            fid = f"{prefix}{kind}{i}"
            if kind == "other_drive":
                self.file(fid, drive=OTHER)
            elif kind == "inactive":
                self.file(fid, drive=HOME, active=False)
            else:
                self.orphan(fid)
            self.row(fid, k)
            ids.append(fid)
        return ids

    def in_drive(self, key, drive: str = HOME) -> bool:
        fid = key[0] if isinstance(key, tuple) else key
        return self.files.get(fid) == (drive, True)

    def ranked(self) -> list[tuple]:
        """(key, relevance) of every matching row, best first."""
        chunk = ", chunk_index" if self.table in CHUNKED else ""
        with database._search_engine.connect() as conn:
            got = conn.execute(text(
                f"SELECT file_id{chunk}, rank FROM {self.table} "
                f"WHERE {self.table} MATCH :q ORDER BY rank"
            ), {"q": search_mod._build_fts_query(TERM)}).fetchall()
        if self.table in CHUNKED:
            return [((r[0], int(r[1])), -r[2]) for r in got]
        return [(r[0], -r[1]) for r in got]


def _call(table: str, limit: int, **kwargs):
    return getattr(search_mod, CHANNELS[table])(TERM, limit, **kwargs)


def _key(table: str, match):
    if table in CHUNKED:
        return (match.file_id, match.chunk_index)
    return match.file_id


def _keys(table: str, matches) -> list:
    return [_key(table, m) for m in matches]


def _expected(world: World, limit: int, drive: str | None = HOME,
              allowed: set[str] | None = None) -> list[tuple]:
    rows = [
        (key, rel) for key, rel in world.ranked()
        if (drive is None or world.in_drive(key, drive))
        and (allowed is None or (key[0] if isinstance(key, tuple) else key) in allowed)
    ][:limit]
    if not rows:
        return []
    best = max(rel for _, rel in rows)
    return [(key, min(1.0, rel / best)) for key, rel in rows]


@pytest.fixture()
def world(search_index, request):  # noqa: F811
    return World(search_index, request.param)


channels = pytest.mark.parametrize("world", FTS_TABLES, indirect=True)


# ---------------------------------------------------------------------------
# I1: only the drive's active files
# ---------------------------------------------------------------------------


@channels
def test_spec_addon_213_i1_drive_scoped_call_returns_only_the_drives_active_files(world):
    for i in range(3):
        world.file(f"own{i}")
        world.row(f"own{i}", 1 + i)
    for kind in CROWDERS:
        world.crowd(kind, 3)

    matches = _call(world.table, RRF_CANDIDATES, drive=HOME)

    assert sorted({m.file_id for m in matches}) == ["own0", "own1", "own2"]


# ---------------------------------------------------------------------------
# I2: exactly ``limit`` when the drive holds enough rows, else all of them
# ---------------------------------------------------------------------------


@channels
@pytest.mark.parametrize("crowder", CROWDERS)
def test_spec_addon_213_i2_drive_with_enough_rows_fills_the_limit_behind_a_crowd(
    world, crowder,
):
    for i in range(RRF_CANDIDATES + 5):
        world.file(f"own{i}")
        world.row(f"own{i}", 1)
    world.crowd(crowder, RRF_CANDIDATES + 10)

    matches = _call(world.table, RRF_CANDIDATES, drive=HOME)

    assert len(matches) == RRF_CANDIDATES
    assert all(world.in_drive(m.file_id) for m in matches)


@channels
@pytest.mark.parametrize("crowder", CROWDERS)
def test_spec_addon_213_i2_drive_with_fewer_rows_returns_every_one_behind_a_crowd(
    world, crowder,
):
    for i in range(3):
        world.file(f"own{i}")
        world.row(f"own{i}", 1)
    world.crowd(crowder, RRF_CANDIDATES + 10)

    matches = _call(world.table, RRF_CANDIDATES, drive=HOME)

    assert sorted(m.file_id for m in matches) == ["own0", "own1", "own2"]


@pytest.mark.parametrize("world", CHUNKED, indirect=True)
def test_spec_addon_213_i2_the_limit_counts_rows_not_files(world):
    world.file("own")
    for chunk in range(8):
        world.row("own", 1, chunk=chunk)
    world.crowd("other_drive", 10)

    matches = _call(world.table, 5, drive=HOME)

    assert len(matches) == 5
    assert {m.file_id for m in matches} == {"own"}


@channels
@pytest.mark.parametrize("drive", [HOME, "nowhere"], ids=["no-own-match", "unknown-drive"])
def test_spec_addon_213_i2_drive_without_matches_returns_nothing(world, drive):
    world.file("own")
    world.row("own", 0)
    for kind in CROWDERS:
        world.crowd(kind, 3)

    assert _call(world.table, RRF_CANDIDATES, drive=drive) == []


@channels
def test_spec_addon_213_i2_limit_zero_returns_nothing(world):
    world.file("own")
    world.row("own", 1)

    assert _call(world.table, 0, drive=HOME) == []


# ---------------------------------------------------------------------------
# I3 / I3b: the drive's first ``limit`` rows by rank, normalised to the best of them
# ---------------------------------------------------------------------------


@channels
@pytest.mark.parametrize("limit", [1, 5, 8, RRF_CANDIDATES])
def test_spec_addon_213_i3_returns_the_drives_best_rows_in_rank_order_with_scores_against_its_best(
    world, limit,
):
    for i in range(8):
        world.file(f"own{i}")
        world.row(f"own{i}", 1 + i)
    for kind in CROWDERS:
        world.crowd(kind, 4)

    matches = _call(world.table, limit, drive=HOME)

    expected = _expected(world, limit)
    assert _keys(world.table, matches) == [key for key, _ in expected]
    assert [m.score for m in matches] == pytest.approx([s for _, s in expected])
    assert matches[0].score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# I4: without a drive the channel is unscoped, as today
# ---------------------------------------------------------------------------


@channels
def test_spec_addon_213_i4_drive_none_ranks_every_row_and_drops_inactive_files_after(world):
    for i in range(4):
        world.file(f"own{i}")
        world.row(f"own{i}", 1 + i)
    world.crowd("other_drive", 1, k=WORDS)
    world.crowd("inactive", 1, k=WORDS - 1)
    world.crowd("orphan", 1, k=WORDS - 2)
    limit = 5

    matches = _call(world.table, limit, drive=None)

    top = world.ranked()[:limit]
    best = top[0][1]
    expected = [
        (key, min(1.0, rel / best)) for key, rel in top
        if (world.files.get(key[0] if isinstance(key, tuple) else key) or (None, False))[1]
    ]
    assert _keys(world.table, matches) == [key for key, _ in expected]
    assert [m.score for m in matches] == pytest.approx([s for _, s in expected])
    assert matches[0].file_id == "other_drive0"


# ---------------------------------------------------------------------------
# I5: search() passes its drive to every keyword channel
# ---------------------------------------------------------------------------


@pytest.fixture()
def embedded(search_index, monkeypatch):  # noqa: F811
    patch_everywhere(
        monkeypatch, "embed_query", lambda *_a, **_k: unit(search_index.dim("vec_text"), 0),
    )
    patch_everywhere(
        monkeypatch, "embed_text_clip",
        lambda *_a, **_k: unit(search_index.dim("vec_clip"), 0),
    )


@pytest.fixture()
def permissive(monkeypatch):
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**PERMISSIVE)),
    )


def _result_ids(response) -> list[str]:
    return [r.file_id if not isinstance(r, dict) else r["file_id"] for r in response.results]


@channels
@pytest.mark.parametrize("mode", ["precision", "recall"])
def test_spec_addon_213_i5_search_finds_the_drives_keyword_match_behind_another_drives_crowd(
    world, embedded, permissive, mode,
):
    world.file("own")
    world.row("own", 1)
    assert "own" in _result_ids(search_mod.search(TERM, drive=HOME, mode=mode))

    world.crowd("other_drive", RRF_CANDIDATES + 10)

    assert "own" in _result_ids(search_mod.search(TERM, drive=HOME, mode=mode))


def test_spec_addon_213_i5_search_compare_counts_only_the_drives_keyword_matches(
    api, search_index, embedded, permissive,  # noqa: F811
):
    tables = {
        "fts_files": "keyword",
        "fts_transcripts": "transcript_keyword",
        "fts_text_content": "text_content_keyword",
    }
    worlds = {table: World(search_index, table) for table in tables}
    for table, w in worlds.items():
        for i in range(3):
            w.file(f"{table}_own{i}")
            w.row(f"{table}_own{i}", 1)

    def counts():
        response = api("/search/compare", {"q": TERM}, drive=HOME)
        assert response.status_code == 200, response.text
        source = response.json()["source_counts"]
        return {name: source[name] for name in tables.values()}

    alone = counts()
    assert alone == {name: 3 for name in tables.values()}

    for table, w in worlds.items():
        w.crowd("other_drive", RRF_CANDIDATES + 10, prefix=f"{table}_")

    assert counts() == alone


# ---------------------------------------------------------------------------
# I6: drive and file_id_constraint together
# ---------------------------------------------------------------------------


@channels
def test_spec_addon_213_i6_drive_and_constraint_return_every_row_satisfying_both(world):
    for i in range(6):
        world.file(f"own{i}")
        world.row(f"own{i}", 1 + i)
    crowd = [fid for kind in CROWDERS for fid in world.crowd(kind, 10)]
    allowed = {"own1", "own3", "own4"}

    matches = _call(
        world.table, 5, drive=HOME, file_id_constraint=sorted(allowed) + crowd,
    )

    expected = _expected(world, 5, allowed=allowed)
    assert sorted(m.file_id for m in matches) == sorted(allowed)
    assert _keys(world.table, matches) == [key for key, _ in expected]
    assert [m.score for m in matches] == pytest.approx([s for _, s in expected])


# ---------------------------------------------------------------------------
# I7: searching writes nothing
# ---------------------------------------------------------------------------


def _snapshot() -> dict[str, list]:
    with database._search_engine.connect() as conn:
        return {
            table: sorted(map(tuple, conn.execute(text(f"SELECT * FROM {table}")).fetchall()))
            for table in [*FTS_TABLES, "indexed_files"]
        }


@channels
def test_spec_addon_213_i7_a_drive_scoped_call_writes_nothing(world, statements):  # noqa: F811
    world.file("own")
    world.row("own", 1)
    for kind in CROWDERS:
        world.crowd(kind, 3)
    before = _snapshot()
    statements.reset()

    for _ in range(3):
        _call(world.table, RRF_CANDIDATES, drive=HOME)
        _call(world.table, RRF_CANDIDATES, drive=HOME, file_id_constraint=["own"])

    assert statements.writes() == []
    assert _snapshot() == before


# ---------------------------------------------------------------------------
# Item 2: failure cases
# ---------------------------------------------------------------------------


@channels
def test_spec_addon_213_item_2_a_moved_file_follows_its_indexed_files_row(world):
    world.file("mover", drive=OTHER)
    world.row("mover", 1)
    fts_before = _snapshot()[world.table]

    assert _call(world.table, RRF_CANDIDATES, drive=HOME) == []
    assert [m.file_id for m in _call(world.table, RRF_CANDIDATES, drive=OTHER)] == ["mover"]

    world.index.sql("UPDATE indexed_files SET drive = :d WHERE file_id = 'mover'", d=HOME)

    assert [m.file_id for m in _call(world.table, RRF_CANDIDATES, drive=HOME)] == ["mover"]
    assert _call(world.table, RRF_CANDIDATES, drive=OTHER) == []
    assert _snapshot()[world.table] == fts_before


@channels
def test_spec_addon_213_item_2_an_orphan_takes_no_place_and_sets_no_score(world):
    world.file("own")
    world.row("own", 1)
    world.crowd("orphan", 1)

    matches = _call(world.table, 1, drive=HOME)

    assert [(m.file_id, m.score) for m in matches] == [("own", pytest.approx(1.0))]


UNSEEN_TERM = "quokkasauce"


@pytest.mark.parametrize("scoped", [False, True], ids=["no-drive", "drive"])
def test_spec_addon_213_item_2_retrieval_keywords_failure_returns_nothing_and_warns(
    search_index, caplog, scoped,  # noqa: F811
):
    search_index.sql("DROP TABLE fts_retrieval_keywords")
    kwargs = {"drive": HOME} if scoped else {}

    with caplog.at_level(logging.WARNING):
        got = search_mod._keyword_search_retrieval_keywords(UNSEEN_TERM, 10, **kwargs)

    assert got == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        re.search(r"retrieval[_ ]keywords", r.getMessage())
        for r in warnings
    ), [r.getMessage() for r in warnings]
    assert UNSEEN_TERM not in caplog.text


@pytest.mark.parametrize(
    "table", ["fts_files", "fts_transcripts", "fts_text_content"],
)
def test_spec_addon_213_item_2_other_channels_let_a_failing_drive_scoped_query_raise(
    search_index, table,  # noqa: F811
):
    search_index.sql(f"DROP TABLE {table}")

    with pytest.raises(OperationalError):
        _call(table, 10, drive=HOME)


# ---------------------------------------------------------------------------
# Revised SPEC-ADDON-203 I1: a frame-text row is among the drive's text-content matches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", ["fts_text_content"], indirect=True)
def test_spec_addon_213_revised_203_i1_a_drives_frame_text_row_is_matched_behind_a_crowd(
    world,
):
    world.file("clip", mime="video/mp4")
    world.row("clip", 1)
    world.crowd("other_drive", RRF_CANDIDATES + 10)

    matches = _call(world.table, RRF_CANDIDATES, drive=HOME)

    assert [m.file_id for m in matches] == ["clip"]
