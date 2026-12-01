"""SPEC-ADDON-200: a Pickup sweep's memory is bounded by one block of candidates.

Three invariants are held here, each against the spec rather than the code:

- I1: the peak memory a sweep needs does not grow with the number of
  candidate rows in the drive's channel.
- I2: the feed stored for every stale viewer is the feed a one-matrix
  computation produces, file for file and order for order.
- I3: no vector is read for a candidate whose file is not a live video of
  the drive.

The feed oracle is built in the test from the full candidate matrix and
scored with ``score_lanes``, because the spec defines today's feed by that
same scorer. The memory test uses ``tracemalloc``; NumPy tracks its buffers
on its own tracemalloc domain, so the matrix copies are counted.
"""

from __future__ import annotations

import gc
import math
import re
import sys
import tracemalloc
from dataclasses import dataclass
from datetime import timedelta
from unittest.mock import MagicMock

import numpy as np
import pytest

for _mod in ("PIL", "PIL.Image", "open_clip", "torch", "sentence_transformers"):
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

from sqlalchemy import event, text  # noqa: E402

from app.models import PickupItem  # noqa: E402
from app.pickup import feed as feed_mod  # noqa: E402
from app.pickup import freshness as freshness_mod  # noqa: E402
from app.pickup import profile as profile_mod  # noqa: E402
from app.pickup import retrieval  # noqa: E402
from app.workers import pickup as worker_mod  # noqa: E402
from tests.pickup_accuracy_rig import (  # noqa: E402
    CoreDB,
    SearchDB,
    utcnow,
    wire,
)

#: The production text width; the I1 margin is computed from it.
DIM = 256

#: The largest block a sweep may hold.
BLOCK = 4096


# ---------------------------------------------------------------------------
# Vectors and database population
# ---------------------------------------------------------------------------


def _at(degrees: float) -> np.ndarray:
    """A unit vector in the (axis 0, axis 1) plane at ``degrees``."""
    radians = math.radians(degrees)
    v = np.zeros(DIM, dtype=np.float32)
    v[0] = math.cos(radians)
    v[1] = math.sin(radians)
    return v


@dataclass(frozen=True)
class _Row:
    file_id: str
    cluster_id: str
    channel: str
    score: float


def _chunks(best_degrees: float, count: int) -> list[np.ndarray]:
    """One chunk on the subject and the rest far below the feed floor."""
    far = _at(120.0)
    return [_at(best_degrees)] + [far] * (count - 1)


def _channels_watched(core: CoreDB, search: SearchDB, file_id: str, degrees: float,
                      *, viewer: str, age_days: float, drive: str = "a") -> None:
    """Register one watched video with a lane in both vector channels."""
    core.add_file(file_id, drive=drive,
                  created_at=utcnow() - timedelta(days=age_days + 300))
    core.watch(file_id, viewer=viewer,
               played_at=utcnow() - timedelta(days=age_days))
    core.segments(file_id, [5.0] * 10, viewer=viewer)
    search.index(file_id, [_at(degrees)] * 2, drive=drive,
                 channel="text_content")
    search.index(file_id, [_at(degrees)], drive=drive,
                 channel="clip_thumbnail")


def _count(search: SearchDB, channel: str) -> int:
    table = retrieval.vector_table_for(channel)
    return int(search.query(f"SELECT COUNT(*) FROM {table}")[0][0])


def _stored_rows(search: SearchDB, viewer: str, drive: str = "a") -> list[_Row]:
    session = search.sessions()
    try:
        rows = (
            session.query(PickupItem)
            .filter_by(drive_id=drive, viewer_id=viewer)
            .order_by(PickupItem.rank)
            .all()
        )
        return [
            _Row(r.file_id, r.cluster_id, r.channel, r.score)
            for r in rows
        ]
    finally:
        session.close()


# ---------------------------------------------------------------------------
# I1: the peak does not grow with the drive's row count
# ---------------------------------------------------------------------------


def _memory_drive(root, *, files: int, chunks_per_file: int):
    """A drive whose text channel holds ``files * chunks_per_file`` rows."""
    root.mkdir(parents=True, exist_ok=True)
    core = CoreDB(root / "litloft.db")
    search = SearchDB(root / "search.db")
    for i in range(3):
        _channels_watched(core, search, f"h{i}", 0.0, viewer="v1",
                          age_days=1 + i)
    for i in range(files):
        file_id = f"c{i:05d}"
        core.add_file(file_id, created_at=utcnow() - timedelta(days=1 + i % 60))
        search.index(
            file_id,
            _chunks(-30.0 + i % 61, chunks_per_file),
            channel="text_content",
        )
    return core, search


async def _sweep_peak(monkeypatch, core: CoreDB, search: SearchDB) -> int:
    """Run one real sweep and return the tracemalloc peak, in bytes."""
    wire(monkeypatch, core, search)
    worker = worker_mod.PickupWorker()
    gc.collect()
    tracemalloc.start()
    try:
        await worker._compute_for_drive("a")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rows = _stored_rows(search, "v1")
    assert rows, "the sweep stored no feed, so it read nothing worth measuring"
    return peak


async def test_spec_addon_200_i1_sweep_memory_does_not_grow_with_the_drive(
    monkeypatch, tmp_path,
):
    """SPEC-ADDON-200 I1: 32,000 more rows may not add a whole-matrix peak."""
    small = _memory_drive(tmp_path / "small", files=500, chunks_per_file=16)
    large = _memory_drive(tmp_path / "large", files=500, chunks_per_file=80)

    small_rows = _count(small[1], "text_content")
    large_rows = _count(large[1], "text_content")
    assert small_rows == 3 * 2 + 500 * 16
    assert large_rows == 3 * 2 + 500 * 80
    # Both drives need more than one block, or "bounded" and "whole" agree.
    assert small_rows > BLOCK
    assert large_rows > BLOCK

    small_peak = await _sweep_peak(monkeypatch, *small)
    large_peak = await _sweep_peak(monkeypatch, *large)

    extra = large_rows - small_rows
    whole_matrix = extra * DIM * np.dtype(np.float32).itemsize
    assert whole_matrix > 8 * 1024 * 1024, (
        "the fixture is too small for the margin to mean anything"
    )

    margin = 8 * 1024 * 1024
    assert large_peak - small_peak < margin, (
        f"SPEC-ADDON-200 I1: {large_rows} rows peaked at "
        f"{large_peak / 1e6:.1f} MB against {small_peak / 1e6:.1f} MB for "
        f"{small_rows}. The {extra} extra rows are {whole_matrix / 1e6:.1f} MB "
        "as one float32 matrix, so the sweep is holding more than a block."
    )


# ---------------------------------------------------------------------------
# I2: the stored feed is the one-matrix feed
# ---------------------------------------------------------------------------


def _feed_drive(root):
    """Two viewers, both channels, non-video rows, freshness and exclusions."""
    root.mkdir(parents=True, exist_ok=True)
    core = CoreDB(root / "litloft.db")
    search = SearchDB(root / "search.db")
    now = utcnow()

    for viewer, degrees, prefix in (("v1", 10.0, "h1"), ("v2", 80.0, "h2")):
        for i in range(5):
            _channels_watched(core, search, f"{prefix}_{i}", degrees,
                              viewer=viewer, age_days=1 + i)

    # A watched candidate in each viewer's lane: qualifying, so only the
    # exclusion can keep it out of that viewer's feed.
    for file_id, viewer, degrees in (
        ("seen1", "v1", 20.0), ("seen2", "v2", 70.0),
    ):
        core.add_file(file_id, created_at=now - timedelta(days=30))
        core.watch(file_id, viewer=viewer,
                   played_at=now - timedelta(days=2))
        core.segments(file_id, [5.0] * 10, viewer=viewer)
        search.index(file_id, _chunks(degrees, 70), channel="text_content")
        search.index(file_id, [_at(degrees)], channel="clip_thumbnail")

    # More than 4,096 candidate rows: 60 live videos x 70 chunks, with
    # half the neighbourhood on each viewer's side and ages spread over
    # half a year.
    for i in range(60):
        file_id = f"c{i:03d}"
        degrees = i * 1.5 if i < 30 else 55.0 + (i - 30) * 1.5
        core.add_file(
            file_id,
            created_at=now - timedelta(hours=1 + i % 24, days=i * 3),
        )
        search.index(file_id, _chunks(degrees, 70), channel="text_content")
        search.index(file_id, [_at(degrees)], channel="clip_thumbnail")

    for i in range(3):
        core.add_file(f"doc{i}", kind="document",
                      created_at=now - timedelta(days=20))
        search.index(f"doc{i}", [_at(10.0)] * 2, kind="document",
                     channel="text_content")
        core.add_file(f"img{i}", kind="image",
                      created_at=now - timedelta(days=20))
        search.index(f"img{i}", [_at(10.0)], kind="image",
                     channel="clip_thumbnail")

    for file_id, flags in (("gone0", {"deleted": True}),
                           ("miss0", {"missing": True})):
        core.add_file(file_id, created_at=now - timedelta(days=20), **flags)
        search.index(file_id, [_at(10.0)] * 2, channel="text_content")
        search.index(file_id, [_at(10.0)], channel="clip_thumbnail")
    return core, search


def _full_candidates(search: SearchDB, drive: str, channel: str,
                     live_ids: set[str]) -> retrieval.CandidateSet:
    """The whole matrix, already cut to the drive's live videos.

    Built in the test rather than read through ``load_candidates`` so the
    oracle does not depend on the code under test reading blocks.
    """
    table = retrieval.vector_table_for(channel)
    statement = text(
        f"SELECT e.id, e.file_id, v.vector FROM embeddings e "
        f"JOIN indexed_files i ON i.file_id = e.file_id "
        f"JOIN {table} v ON v.embedding_id = e.id "
        f"WHERE e.embedding_type = :channel AND i.drive = :drive "
        f"  AND i.active = 1"
    )
    with search.engine.connect() as conn:
        rows = conn.execute(
            statement, {"channel": channel, "drive": drive},
        ).fetchall()

    file_ids: list[str] = []
    vectors: list[np.ndarray] = []
    for _embedding_id, file_id, blob in rows:
        if file_id not in live_ids or not blob:
            continue
        vector = np.frombuffer(blob, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            continue
        file_ids.append(file_id)
        vectors.append(vector / norm)
    if not vectors:
        return retrieval.CandidateSet(
            channel=channel, drive=drive, file_ids=(),
            matrix=np.zeros((0, 0), dtype=np.float32),
        )
    return retrieval.CandidateSet(
        channel=channel, drive=drive, file_ids=tuple(file_ids),
        matrix=np.stack(vectors).astype(np.float32, copy=False),
    )


def _by_channel(lanes):
    grouped: dict[str, list] = {}
    for lane in lanes:
        grouped.setdefault(lane.channel, []).append(lane)
    return grouped


def _oracle_feed(search: SearchDB, drive: str, viewer: str, now):
    """The feed the one-matrix computation produces for one viewer."""
    history = profile_mod.profile_history(drive, viewer)
    lanes = profile_mod.build_lanes(history, key=f"{drive}\x1f{viewer}")
    videos = profile_mod.live_videos(drive)
    fresh = {
        file_id: freshness_mod.freshness(created_at, now)
        for file_id, created_at in videos.items()
    }
    watched = profile_mod.watched_file_ids(drive, viewer)
    live_ids = set(videos)

    scored: dict[str, list[tuple[str, float, float]]] = {}
    for channel, channel_lanes in _by_channel(lanes).items():
        candidates = _full_candidates(search, drive, channel, live_ids)
        if len(candidates) == 0:
            continue
        results = retrieval.score_lanes(
            candidates,
            [lane.centroid for lane in channel_lanes],
            channel=channel,
            exclude_file_ids=watched,
            limit=worker_mod._CANDIDATES_PER_LANE,
            freshness=fresh,
        )
        for lane, hits in zip(channel_lanes, results, strict=True):
            scored[lane.cluster_id] = list(hits)

    return feed_mod.interleave(lanes, scored, depth=worker_mod._FEED_DEPTH)


def _best_similarity(search: SearchDB, drive: str, viewer: str,
                     file_id: str) -> float:
    """The file's best chunk against the first lane that holds it."""
    history = profile_mod.profile_history(drive, viewer)
    lanes = profile_mod.build_lanes(history, key=f"{drive}\x1f{viewer}")
    videos = profile_mod.live_videos(drive)
    for lane in lanes:
        candidates = _full_candidates(search, drive, lane.channel, set(videos))
        rows = candidates.matrix[
            [i for i, f in enumerate(candidates.file_ids) if f == file_id]
        ]
        if len(rows):
            return float(np.max(rows @ lane.centroid))
    raise AssertionError(f"{file_id} has no row to score")


async def test_spec_addon_200_i2_the_stored_feed_is_the_one_matrix_feed(
    monkeypatch, tmp_path,
):
    """SPEC-ADDON-200 I2: files, order, lane and score match the one-matrix feed."""
    core, search = _feed_drive(tmp_path / "feed")
    wire(monkeypatch, core, search)
    now = utcnow()
    monkeypatch.setattr(freshness_mod, "reference_now", lambda: now)

    assert _count(search, "text_content") > BLOCK

    similarity = _best_similarity(search, "a", "v1", "seen1")
    assert retrieval._FEED_MIN_SCORE <= similarity < retrieval._NEAR_IDENTICAL_SCORE

    await worker_mod.PickupWorker()._compute_for_drive("a")

    feeds = {}
    for viewer in ("v1", "v2"):
        stored = _stored_rows(search, viewer)
        expected = _oracle_feed(search, "a", viewer, now)
        assert stored, viewer
        assert [r.file_id for r in stored] == [i.file_id for i in expected], viewer
        assert [(r.cluster_id, r.channel) for r in stored] == \
               [(i.cluster_id, i.channel) for i in expected], viewer
        assert [r.score for r in stored] == pytest.approx(
            [i.score for i in expected], abs=1e-6,
        ), viewer
        feeds[viewer] = [r.file_id for r in stored]

    assert feeds["v1"] != feeds["v2"]
    assert "seen1" not in feeds["v1"]
    assert "seen2" not in feeds["v2"]
    for hidden in ("doc0", "img0", "gone0", "miss0"):
        assert hidden not in feeds["v1"]
        assert hidden not in feeds["v2"]


# ---------------------------------------------------------------------------
# I3: no vector is read for a file that is not a live video
# ---------------------------------------------------------------------------


def _bait_drive(root):
    """A drive whose channel holds non-video and dead-video vector rows."""
    root.mkdir(parents=True, exist_ok=True)
    core = CoreDB(root / "litloft.db")
    search = SearchDB(root / "search.db")
    now = utcnow()

    for i in range(5):
        _channels_watched(core, search, f"h{i}", 10.0, viewer="v1",
                          age_days=1 + i)

    core.add_file("c0", created_at=now - timedelta(days=10))
    search.index("c0", [_at(20.0)] * 2, channel="text_content")
    search.index("c0", [_at(20.0)], channel="clip_thumbnail")

    core.add_file("doc_bait", kind="document",
                  created_at=now - timedelta(days=20))
    search.index("doc_bait", [_at(10.0)] * 2, kind="document",
                 channel="text_content")
    core.add_file("img_bait", kind="image",
                  created_at=now - timedelta(days=20))
    search.index("img_bait", [_at(10.0)], kind="image",
                 channel="clip_thumbnail")

    for file_id, flags in (("gone0", {"deleted": True}),
                           ("miss0", {"missing": True})):
        core.add_file(file_id, created_at=now - timedelta(days=20), **flags)
        search.index(file_id, [_at(10.0)] * 2, channel="text_content")
        search.index(file_id, [_at(10.0)], channel="clip_thumbnail")

    return core, search


def _reads_vector_table(statement: str) -> bool:
    lowered = statement.lower()
    return "select" in lowered and re.search(
        r"\bvec_(?:text|clip)\b", lowered,
    ) is not None


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [item for v in value.values() for item in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [item for v in value for item in _strings(v)]
    return []


async def test_spec_addon_200_i3_no_vector_is_read_for_a_non_video(
    monkeypatch, tmp_path,
):
    """SPEC-ADDON-200 I3: documents, images, deleted and missing videos stay unread."""
    core, search = _bait_drive(tmp_path / "bait")
    wire(monkeypatch, core, search)

    recorded: list[tuple[str, object]] = []

    def record(_conn, _cursor, statement, parameters, _context, _many):
        recorded.append((statement, parameters))

    event.listen(search.engine, "before_cursor_execute", record)
    try:
        await worker_mod.PickupWorker()._compute_for_drive("a")
    finally:
        event.remove(search.engine, "before_cursor_execute", record)

    forbidden_files = {"doc_bait", "img_bait", "gone0", "miss0"}
    forbidden_ids = {
        embedding_id
        for embedding_id, file_id in search.query(
            "SELECT id, file_id FROM embeddings"
        )
        if file_id in forbidden_files
    }
    assert forbidden_ids, "the bait rows have no embedding ids"

    vector_statements = [
        (statement, parameters)
        for statement, parameters in recorded
        if _reads_vector_table(statement)
    ]
    read_ids = {
        value
        for _statement, parameters in vector_statements
        for value in _strings(parameters)
    }

    # Control: the live video's vector was read, so an empty read set does
    # not let the leak assertion pass for the wrong reason.
    live_c0 = {
        embedding_id
        for embedding_id, file_id in search.query(
            "SELECT id, file_id FROM embeddings"
        )
        if file_id == "c0"
    }
    assert live_c0 & read_ids, (
        "the sweep never read the live video's vector, so nothing was tested"
    )

    leaked = read_ids & forbidden_ids
    assert not leaked, (
        f"SPEC-ADDON-200 I3: vectors were read for non-live-video rows: "
        f"{sorted(leaked)}"
    )
