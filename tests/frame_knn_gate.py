"""Threads, a statement gate and an oracle for the SPEC-ADDON-208 tests.

``FrameGate`` is a ``before_cursor_execute`` listener that counts the frame-table
KNN statements of an engine (statements naming ``vec_clip_frame`` with ``MATCH``),
holds a chosen one until released and makes a chosen one raise. Holding the
runner's statement there lets a second call arrive while the run is in progress
for certain; ``arrive`` then waits until some thread is blocked in a wait inside
the addon's code, the call has queried, or it has returned, so no test sleeps for
a guessed interval.

``expected_knn`` is the frame KNN as the spec's item 6 defines it, computed in
numpy from the vectors the test wrote.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
from sqlalchemy import create_engine, event, text

import app
from tests.clip_frame_db import f16, frame_score, int8_distance, q8

FRAME_TABLE = "vec_clip_frame"
TIMEOUT = 10.0
HOLD_TIMEOUT = 30.0
INJECTED = "database is locked (injected)"
WRITE_VERBS = ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER")
APP_DIR = os.path.dirname(os.path.abspath(app.__file__)) + os.sep

#: Threads a test itself is holding; they are not callers that arrived.
HELD: set[int] = set()


def hold_here(released: threading.Event) -> None:
    ident = threading.get_ident()
    HELD.add(ident)
    try:
        assert released.wait(HOLD_TIMEOUT), "a held call was never released"
    finally:
        HELD.discard(ident)


def is_frame_knn(statement: str) -> bool:
    return FRAME_TABLE in statement and "MATCH" in statement.upper()


class FrameGate:
    def __init__(self, engine):
        self.engine = engine
        self._lock = threading.Lock()
        self.count = 0
        self.statements: list[str] = []
        self._entered: dict[int, threading.Event] = {}
        self._release: dict[int, threading.Event] = {}
        self._fail: set[int] = set()
        self._inside = 0
        event.listen(engine, "before_cursor_execute", self._before)

    def hold(self, n: int) -> None:
        self._entered[n] = threading.Event()
        self._release[n] = threading.Event()

    def fail(self, n: int) -> None:
        self._fail.add(n)

    def entered(self, n: int) -> None:
        assert self._entered[n].wait(TIMEOUT), f"frame KNN statement {n} never ran"

    def release(self, n: int) -> None:
        self._release[n].set()

    def reset_log(self) -> None:
        with self._lock:
            self.statements.clear()

    def writes(self) -> list[str]:
        with self._lock:
            return [s for s in self.statements if s.lstrip().upper().startswith(WRITE_VERBS)]

    def close(self) -> None:
        for released in self._release.values():
            released.set()
        # Removing a listener while another thread is inside SQLAlchemy's loop over
        # the listeners raises "deque mutated during iteration" in that thread.
        wait_until(lambda: self._inside == 0, "a statement stayed inside the gate")
        event.remove(self.engine, "before_cursor_execute", self._before)

    def _before(self, _conn, _cursor, statement, _params, _context, _many):
        with self._lock:
            self.statements.append(statement)
            if not is_frame_knn(statement):
                return
            self.count += 1
            n = self.count
            self._inside += 1
        try:
            if n in self._entered:
                self._entered[n].set()
                hold_here(self._release[n])
            if n in self._fail:
                raise sqlite3.OperationalError(INJECTED)
        finally:
            with self._lock:
                self._inside -= 1


class Call(threading.Thread):
    """``fn()`` on its own thread, keeping its result or its exception."""

    def __init__(self, fn):
        super().__init__(daemon=True)
        self._fn = fn
        self.result = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.result = self._fn()
        except BaseException as exc:  # noqa: BLE001
            self.error = exc

    def outcome(self):
        self.join(TIMEOUT)
        assert not self.is_alive(), "the call never returned"
        if self.error is not None:
            raise self.error
        return self.result


def _parked_in_app() -> set[int]:
    """Threads blocked in a ``threading`` wait called from the addon's code.

    Walking out from the wait, a ``concurrent.futures`` frame met before any addon
    frame is a wait for a future, which is other work, not the shared run."""
    found = set()
    for ident, frame in sys._current_frames().items():
        if ident in HELD:
            continue
        if not (frame.f_code.co_filename.endswith("threading.py")
                and frame.f_code.co_name == "wait"):
            continue
        f = frame
        while f is not None:
            name = f.f_code.co_filename
            if f"concurrent{os.sep}futures" in name:
                break
            if name.startswith(APP_DIR):
                found.add(ident)
                break
            f = f.f_back
    return found


def arrive(call: Call, *counters) -> None:
    """Start ``call`` and return once a thread that was not parked before is blocked
    in a wait inside the addon, a counter (a zero-argument callable) has moved, or
    the call has returned."""
    before = [c() for c in counters]
    parked_before = _parked_in_app()
    call.start()
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if not call.is_alive():
            return
        if any(c() != b for c, b in zip(counters, before, strict=True)):
            return
        if _parked_in_app() - parked_before:
            return
        time.sleep(0.002)
    raise AssertionError("the call neither waited, queried nor returned")


def wait_until(predicate, message: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.002)
    raise AssertionError(message)


# -- the oracle -------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    emb_id: str
    vector: np.ndarray
    has_half: bool = True


def expected_knn(rows: list[Row], query, k: int) -> list[tuple[str, float]]:
    """The first ``k`` rows by int8 distance, rows without ``vector16`` dropped, the
    rest scored from ``vector16`` and sorted by ``(-score, embedding_id)``."""
    ranked = sorted(rows, key=lambda r: int8_distance(query, r.vector))
    if len(ranked) > k:
        assert int8_distance(query, ranked[k - 1].vector) != int8_distance(
            query, ranked[k].vector
        ), "the layout ties on int8 distance at the k-th place"
    kept = [(r.emb_id, frame_score(query, r.vector)) for r in ranked[:k] if r.has_half]
    return sorted(kept, key=lambda p: (-p[1], p[0]))


def assert_rows(got, want) -> None:
    assert got is not None
    assert [e for e, _ in got] == [e for e, _ in want]
    for (emb, score), (_, expected) in zip(got, want, strict=True):
        assert abs(score - expected) <= 1e-5, (emb, score, expected)


# -- a second database --------------------------------------------------------------


def frame_database(path, dim: int, rows_by_drive: dict[str, list[Row]]):
    """An engine on its own SQLite file holding only a frame table, seeded."""
    vec_path = os.environ.get("SQLITE_VEC_PATH", "/usr/local/lib/sqlite-vec/vec0")
    engine = create_engine(f"sqlite:///{path}")

    @event.listens_for(engine, "connect")
    def _load_vec(dbapi_conn, _record):
        dbapi_conn.enable_load_extension(True)
        dbapi_conn.load_extension(vec_path)
        dbapi_conn.enable_load_extension(False)

    with engine.begin() as conn:
        conn.execute(text(
            f"CREATE VIRTUAL TABLE {FRAME_TABLE} USING vec0(embedding_id TEXT PRIMARY KEY, "
            f"drive TEXT PARTITION KEY, vector int8[{dim}] distance_metric=l2, "
            "+vector16 BLOB)"
        ))
        for drive, rows in rows_by_drive.items():
            for r in rows:
                insert_frame(conn, drive, r)
    return engine


def insert_frame(conn, drive: str | None, row: Row) -> None:
    conn.execute(
        text(
            f"INSERT INTO {FRAME_TABLE}(embedding_id, drive, vector, vector16) "
            "VALUES (:i, :d, vec_int8(:q), :h)"
        ),
        {"i": row.emb_id, "d": drive, "q": q8(row.vector).tobytes(),
         "h": f16(row.vector) if row.has_half else None},
    )
