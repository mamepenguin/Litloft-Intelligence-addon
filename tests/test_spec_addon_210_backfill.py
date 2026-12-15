"""SPEC-ADDON-210, backfill: videos built before the change get window vectors from
their stored text. Item 1 (backfill), §2, §3, I5, I6, I11.

The search DB is the one ``init_search_db`` builds, with real vec0 tables.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time

import pytest
from sqlalchemy import text

import app.database as database
from app.models import Embedding, IndexedFile
from tests import frame_text_backfill_api as api
from tests.frame_window_model import ID, Embedder, Segment, parse_id, vector_for, windows
from tests.search_endpoint_db import patch_everywhere
from tests.vec_partition_db import search_index  # noqa: F401 - the fixture

PREFIX = "frame text vector backfill"
SEGMENTS = {
    "vidA": [
        Segment(0, 0.0, 5.0, "CHAT\nhello A"),
        Segment(1, 5.0, 10.0, "CHAT\nworld A"),
        Segment(2, 80.0, 85.0, "CHAT\nlater A"),
    ],
    "vidB": [
        Segment(0, 0.0, 3.0, "MENU\nopen B"),
        Segment(1, 3.0, 6.0, "MENU\nclose B"),
    ],
    "vidC": [
        Segment(0, 2.0, 4.0, "TITLE\nfirst C"),
        Segment(1, 70.0, 75.0, "TITLE\nsecond C"),
    ],
}


class Engine:
    """``_get_engine`` of the frame reader: counts how often anything asks for it."""

    def __init__(self):
        self.asked = 0

    def __call__(self):
        self.asked += 1
        raise RuntimeError("no OCR engine in the backfill")


@pytest.fixture()
def world(search_index, monkeypatch):  # noqa: F811
    with contextlib.suppress(ModuleNotFoundError):
        api.module()
    import app.workers.embedder  # noqa: F401
    import app.workers.frame_ocr as frame_ocr

    embedder = Embedder(search_index.dim("vec_text"))
    patch_everywhere(monkeypatch, "embed_passages", embedder)
    engine = Engine()
    monkeypatch.setattr(frame_ocr, "_get_engine", engine)
    api.ensure_index_manager(monkeypatch)
    return World(search_index, embedder, engine)


class World:
    def __init__(self, index, embedder: Embedder, engine: Engine):
        self.index = index
        self.embedder = embedder
        self.engine = engine
        self.dim = index.dim("vec_text")

    def video(
        self, file_id: str, segments: list[Segment] | None = None, *, active: bool = True,
        indexed: bool = True, rule: int | None = None, frame_ocr_rule: int | None = 3,
        old: bool = True,
    ) -> None:
        segments = SEGMENTS.get(file_id, []) if segments is None else segments
        with database.get_search_db() as s:
            s.add(IndexedFile(
                file_id=file_id, drive="family", filename=f"{file_id}.mp4",
                file_path=f"/drives/family/{file_id}.mp4", file_type="video",
                mime_type="video/mp4", file_size=1, active=active,
                frame_ocr_read=True, frame_ocr_indexed=indexed,
                frame_ocr_rule=frame_ocr_rule,
            ))
            if old:
                s.add_all([
                    Embedding(
                        id=f"txt_{file_id}_{seg.chunk}", file_id=file_id,
                        embedding_type="text_content", vector_table="vec_text",
                        content_preview=seg.text[:200], chunk_index=seg.chunk,
                        timestamp_start=seg.start, timestamp_end=seg.end,
                    )
                    for seg in segments
                ])
        for seg in segments:
            self.index.sql(
                "INSERT INTO video_frame_texts(file_id, chunk_index, start_time, end_time, text) "
                "VALUES (:f, :c, :s, :e, :t)",
                f=file_id, c=seg.chunk, s=seg.start, e=seg.end, t=seg.text,
            )
            for table in ("fts_text_content", "fts_text_content_word"):
                self.index.sql(
                    f"INSERT INTO {table}(file_id, chunk_index, page, text) "
                    "VALUES (:f, :c, NULL, :t)",
                    f=file_id, c=str(seg.chunk), t=seg.text,
                )
            if old:
                self.index.put_vector(
                    "vec_text", f"txt_{file_id}_{seg.chunk}",
                    vector_for("old " + seg.text, self.dim), partition="frame_text",
                    drive="family",
                )
        if rule is not None:
            self.set_rule(file_id, rule)

    def document(self, file_id: str) -> None:
        with database.get_search_db() as s:
            s.add(IndexedFile(
                file_id=file_id, drive="family", filename=f"{file_id}.md",
                file_path=f"/drives/family/{file_id}.md", file_type="document",
                mime_type="text/markdown", file_size=1, active=True,
            ))
            s.add(Embedding(
                id=f"txt_{file_id}_0", file_id=file_id, embedding_type="text_content",
                vector_table="vec_text", content_preview="doc", chunk_index=0,
            ))
        self.index.put_vector(
            "vec_text", f"txt_{file_id}_0", vector_for("doc", self.dim),
            partition="text_content", drive="family",
        )

    def set_rule(self, file_id: str, rule: int | None) -> None:
        self.index.sql(
            "UPDATE indexed_files SET frame_text_vector_rule = :r WHERE file_id = :f",
            r=rule, f=file_id,
        )

    def rule(self, file_id: str):
        with self.index.engine.connect() as conn:
            return conn.execute(
                text("SELECT frame_text_vector_rule FROM indexed_files WHERE file_id = :f"),
                {"f": file_id},
            ).scalar()

    def state(self, file_id: str) -> dict:
        """Everything of one file the backfill may or may not write."""
        with self.index.engine.connect() as conn:
            emb = sorted(tuple(r) for r in conn.execute(text(
                "SELECT id, chunk_index, timestamp_start, timestamp_end, content_preview, "
                "page, vector_table FROM embeddings WHERE file_id = :f"
            ), {"f": file_id}))
            flags = tuple(conn.execute(text(
                "SELECT frame_ocr_read, frame_ocr_indexed, frame_ocr_rule, active "
                "FROM indexed_files WHERE file_id = :f"
            ), {"f": file_id}).fetchone())
            fts = {
                table: sorted(tuple(r) for r in conn.execute(text(
                    f"SELECT chunk_index, page, text FROM {table} WHERE file_id = :f"
                ), {"f": file_id}))
                for table in ("fts_text_content", "fts_text_content_word")
            }
            frames = sorted(tuple(r) for r in conn.execute(text(
                "SELECT chunk_index, start_time, end_time, text FROM video_frame_texts "
                "WHERE file_id = :f"
            ), {"f": file_id}))
        keyed = self.index.keyed("vec_text")
        vec = {i: keyed[i] for i in keyed if i.startswith(f"txt_{file_id}_")}
        return {"embeddings": emb, "vec": vec, "flags": flags, "fts": fts, "frames": frames}

    def assert_windows(self, file_id: str, before: dict) -> None:
        expected = windows(SEGMENTS[file_id])
        after = self.state(file_id)
        rows = sorted(after["embeddings"], key=lambda r: parse_id(r[0])[2])
        assert all(ID.match(r[0]) for r in rows), rows
        assert [(r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows] == [
            (w.chunk, w.start, w.end, w.text[:200], None, "vec_text") for w in expected
        ]
        for ordinal, (row, w) in enumerate(zip(rows, expected)):
            assert parse_id(row[0]) == (file_id, w.chunk, ordinal)
        assert after["vec"] == {
            row[0]: ("frame_text", vector_for(w.text, self.dim).tobytes())
            for row, w in zip(rows, expected)
        }
        assert after["flags"] == before["flags"]
        assert after["fts"] == before["fts"]
        assert after["frames"] == before["frames"]
        assert self.rule(file_id) == 2

    def candidates(self) -> list[str]:
        with self.index.engine.connect() as conn:
            return [r[0] for r in conn.execute(text(
                "SELECT file_id FROM indexed_files f WHERE frame_ocr_indexed "
                "AND (frame_text_vector_rule IS NULL OR frame_text_vector_rule < 2) "
                "AND EXISTS (SELECT 1 FROM video_frame_texts t WHERE t.file_id = f.file_id) "
                "ORDER BY file_id"
            ))]


async def _until(predicate, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


async def _run_pass() -> None:
    await asyncio.wait_for(api.run_loop(), timeout=60)


def _lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(PREFIX)]


@contextlib.contextmanager
def _paused():
    api.pause_queue()
    try:
        yield
    finally:
        api.resume_queue()


# ---------------------------------------------------------------------------
# Item 1 (backfill), I5, I6: one pass over the candidates
# ---------------------------------------------------------------------------


async def test_spec_addon_210_i5_the_backfill_rewrites_each_candidate_from_its_stored_text_and_nothing_else(
    world, caplog,
):
    world.video("vidA")
    world.video("vidB", active=False)
    world.video("vidC", rule=1)
    world.video("done", SEGMENTS["vidA"], rule=2)
    world.video("unbuilt", SEGMENTS["vidB"], indexed=False)
    world.video("blank", [], old=False)
    world.document("doc1")
    before = {
        f: world.state(f) for f in ("vidA", "vidB", "vidC", "done", "unbuilt", "blank", "doc1")
    }
    assert world.candidates() == ["vidA", "vidB", "vidC"]

    caplog.set_level(logging.DEBUG)
    await _run_pass()

    world.assert_windows("vidA", before["vidA"])
    world.assert_windows("vidB", before["vidB"])
    world.assert_windows("vidC", before["vidC"])
    for other in ("done", "unbuilt", "blank", "doc1"):
        assert world.state(other) == before[other], other
    assert world.rule("blank") is None
    assert sorted(world.embedder.texts) == sorted(
        w.text for f in ("vidA", "vidB", "vidC") for w in windows(SEGMENTS[f])
    )
    assert world.engine.asked == 0
    assert _lines(caplog) == [
        f"{PREFIX}: start files=3",
        f"{PREFIX}: done files=3 failed=0",
    ]
    assert world.candidates() == []


async def test_spec_addon_210_i6_a_pass_with_no_candidate_logs_nothing_and_the_loop_ends(
    world, caplog,
):
    world.video("done", SEGMENTS["vidA"], rule=2)
    before = world.state("done")

    caplog.set_level(logging.DEBUG)
    await _run_pass()

    assert world.state("done") == before
    assert world.embedder.calls == []
    assert _lines(caplog) == []


async def test_spec_addon_210_i5_the_backfill_does_nothing_on_the_eval_snapshot(
    world, monkeypatch, caplog,
):
    world.video("vidA")
    before = world.state("vidA")
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(world.index.path))

    caplog.set_level(logging.DEBUG)
    await _run_pass()

    assert world.state("vidA") == before
    assert world.rule("vidA") is None
    assert _lines(caplog) == []

    monkeypatch.delenv("INTELLIGENCE_SEARCH_DB_PATH")
    await _run_pass()

    world.assert_windows("vidA", before)


# ---------------------------------------------------------------------------
# §2, I6: a failure leaves the file and the next start retries it
# ---------------------------------------------------------------------------


async def test_spec_addon_210_i6_an_embedding_failure_leaves_the_file_and_the_next_start_retries_it(
    world, caplog,
):
    world.video("vidA")
    world.video("vidB")
    before = {f: world.state(f) for f in ("vidA", "vidB")}

    def refuse_a(texts):
        if any(" A" in t for t in texts):
            raise RuntimeError("embedder down")

    world.embedder.on_call = refuse_a
    caplog.set_level(logging.DEBUG)
    await _run_pass()

    assert world.state("vidA") == before["vidA"]
    assert world.rule("vidA") is None
    world.assert_windows("vidB", before["vidB"])
    lines = _lines(caplog)
    assert f"{PREFIX}: failed for vidA: RuntimeError" in lines, lines
    assert lines[-1].startswith(f"{PREFIX}: done files=") and lines[-1].endswith(" failed=1"), lines

    world.embedder.on_call = None
    caplog.clear()
    await _run_pass()

    world.assert_windows("vidA", before["vidA"])
    assert _lines(caplog) == [f"{PREFIX}: start files=1", f"{PREFIX}: done files=1 failed=0"]


async def test_spec_addon_210_i6_a_write_failure_rolls_back_the_file_and_the_next_start_retries_it(
    world, caplog,
):
    world.video("vidA")
    world.video("vidB")
    before = {f: world.state(f) for f in ("vidA", "vidB")}
    world.index.sql(
        "CREATE TRIGGER refuse_vid_a BEFORE INSERT ON embeddings "
        "WHEN NEW.file_id = 'vidA' BEGIN SELECT RAISE(ABORT, 'disk full'); END"
    )

    caplog.set_level(logging.DEBUG)
    await _run_pass()

    assert world.state("vidA") == before["vidA"]
    assert world.rule("vidA") is None
    world.assert_windows("vidB", before["vidB"])
    assert any(m.startswith(f"{PREFIX}: failed for vidA: ") for m in _lines(caplog)), _lines(caplog)

    world.index.sql("DROP TRIGGER refuse_vid_a")
    await _run_pass()

    world.assert_windows("vidA", before["vidA"])


async def test_spec_addon_210_i5_a_file_a_build_reached_first_is_not_written(world):
    """While the backfill encodes vidA, a build gives it rule 2: the backfill's
    transaction finds it is no longer a candidate."""
    world.video("vidA")
    world.video("vidB")
    before = {f: world.state(f) for f in ("vidA", "vidB")}

    def build_got_there_first(texts):
        if any(" A" in t for t in texts):
            world.set_rule("vidA", 2)

    world.embedder.on_call = build_got_there_first
    await _run_pass()

    assert world.state("vidA") == before["vidA"]
    assert world.rule("vidA") == 2
    world.assert_windows("vidB", before["vidB"])



async def test_spec_addon_210_i13_a_candidate_a_build_reached_first_is_counted_in_neither(
    world, caplog,
):
    world.video("vidA")
    world.video("vidB")

    def build_got_there_first(texts):
        if any(" A" in t for t in texts):
            world.set_rule("vidA", 2)

    world.embedder.on_call = build_got_there_first
    caplog.set_level(logging.DEBUG)
    await _run_pass()

    assert _lines(caplog)[-1] == f"{PREFIX}: done files=1 failed=0", _lines(caplog)


async def test_spec_addon_210_i6_collecting_candidates_that_raises_is_logged_and_the_next_start_retries(
    world, caplog,
):
    world.video("vidA")
    before = world.state("vidA")
    world.index.sql("ALTER TABLE video_frame_texts RENAME TO video_frame_texts_away")

    caplog.set_level(logging.DEBUG)
    await _run_pass()

    failed = [
        r for r in caplog.records
        if r.getMessage().startswith(f"{PREFIX}: failed")
        and not r.getMessage().startswith(f"{PREFIX}: failed for")
    ]
    assert len(failed) == 1, _lines(caplog)
    assert failed[0].exc_info is not None or "video_frame_texts" in failed[0].getMessage()
    assert world.rule("vidA") is None

    world.index.sql("ALTER TABLE video_frame_texts_away RENAME TO video_frame_texts")
    await _run_pass()

    world.assert_windows("vidA", before)


# ---------------------------------------------------------------------------
# I5, I11: the paused queue and the stop event
# ---------------------------------------------------------------------------


async def test_spec_addon_210_i5_a_paused_queue_holds_the_backfill_until_it_resumes(world):
    world.video("vidA")
    before = world.state("vidA")

    with _paused():
        task = asyncio.create_task(api.run_loop())
        await asyncio.sleep(1.5)
        assert world.embedder.calls == []
        assert world.state("vidA") == before
        assert not task.done()
        api.resume_queue()
        assert await _until(lambda: world.rule("vidA") == 2)
        await asyncio.wait_for(task, timeout=30)

    world.assert_windows("vidA", before)


async def test_spec_addon_210_i11_the_loop_is_cancelled_while_the_queue_is_paused(world):
    world.video("vidA")
    before = world.state("vidA")

    with _paused():
        task = asyncio.create_task(api.run_loop())
        await asyncio.sleep(0.5)
        assert not task.done()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert task.done()

    await asyncio.sleep(1.5)
    assert world.embedder.calls == []
    assert world.state("vidA") == before
    assert world.rule("vidA") is None


async def test_spec_addon_210_i11_no_write_begins_after_the_stop_even_when_an_encode_was_running(
    world,
):
    world.video("vidA")
    world.video("vidB")
    before = {f: world.state(f) for f in ("vidA", "vidB")}
    entered = threading.Event()
    release = threading.Event()

    def hold(texts):
        entered.set()
        release.wait(timeout=30)

    world.embedder.on_call = hold
    task = asyncio.create_task(api.run_loop())
    try:
        assert await asyncio.to_thread(entered.wait, 30)
        task.cancel()
        await asyncio.sleep(0.3)
    finally:
        release.set()
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=30)
    await asyncio.sleep(1.5)

    assert len(world.embedder.calls) == 1
    for f in ("vidA", "vidB"):
        assert world.state(f) == before[f], f
        assert world.rule(f) is None


# ---------------------------------------------------------------------------
# Item 1 (backfill) step 6, I11: the lifespan starts it and its shutdown stops it
# ---------------------------------------------------------------------------


@pytest.fixture()
def lifespan(world, monkeypatch):
    from app import main

    monkeypatch.setattr(main, "init_litloft_db", lambda: None)
    return main


async def test_spec_addon_210_item_1_the_lifespan_runs_the_backfill(world, lifespan):
    world.video("vidA")
    before = world.state("vidA")

    async with lifespan.lifespan(lifespan.app):
        assert await _until(lambda: world.rule("vidA") == 2)

    world.assert_windows("vidA", before)


async def test_spec_addon_210_i11_the_lifespan_shutdown_stops_the_backfill_before_its_next_write(
    world, lifespan,
):
    world.video("vidA")
    world.video("vidB")
    before = {f: world.state(f) for f in ("vidA", "vidB")}
    entered = threading.Event()
    release = threading.Event()

    def hold(texts):
        entered.set()
        release.wait(timeout=30)

    world.embedder.on_call = hold
    context = lifespan.lifespan(lifespan.app)
    await context.__aenter__()
    shutdown = None
    try:
        reached = await asyncio.to_thread(entered.wait, 30)
        shutdown = asyncio.create_task(context.__aexit__(None, None, None))
        await asyncio.sleep(0.5)
    finally:
        release.set()
        if shutdown is None:
            await context.__aexit__(None, None, None)
    await asyncio.wait_for(shutdown, timeout=60)
    assert reached
    await asyncio.sleep(1.5)

    assert len(world.embedder.calls) == 1
    for f in ("vidA", "vidB"):
        assert world.state(f) == before[f], f
