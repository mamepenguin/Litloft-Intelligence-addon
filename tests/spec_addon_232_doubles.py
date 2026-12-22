"""Spies and lock helpers for the SPEC-ADDON-232 tests.

``gc.collect`` and ``app.utils.memory.malloc_trim`` are replaced inside one test only, through
``monkeypatch``. Each spy records the state that the test's ``probe`` reads at the moment it is
called, so a test can say "when the collector ran, the reference was already gone and the lock
was already free".
"""

from __future__ import annotations

import gc
import threading
from contextlib import contextmanager
from typing import Any, Callable

import pytest

import app.utils.memory as memory


class Trace:
    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self.probe: Callable[[], Any] = lambda: None
        self.gc_error: BaseException | None = None
        self.trim_error: BaseException | None = None

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.events]

    def seen(self, name: str) -> list[Any]:
        return [probe for event, probe in self.events if event == name]


@pytest.fixture()
def trace(monkeypatch) -> Trace:
    """``gc.collect`` (which still collects) and ``memory.malloc_trim`` (which does nothing) as spies."""
    t = Trace()
    real_collect = gc.collect

    def collect(*args, **kwargs):
        t.events.append(("gc", t.probe()))
        if t.gc_error is not None:
            raise t.gc_error
        return real_collect(*args, **kwargs)

    def trim():
        t.events.append(("trim", t.probe()))
        if t.trim_error is not None:
            raise t.trim_error

    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(memory, "malloc_trim", trim)
    return t


@pytest.fixture()
def release_stub(monkeypatch) -> Trace:
    """``memory.release_freed_memory`` replaced by a recorder, resolved by the call sites at call time."""
    t = Trace()

    def release():
        t.events.append(("release", t.probe()))

    monkeypatch.setattr(memory, "release_freed_memory", release, raising=False)
    return t


def lock_is_free(lock) -> bool:
    """Whether another thread can take ``lock`` right now, which is what "released" means."""
    got: list[bool] = []

    def attempt() -> None:
        ok = lock.acquire(blocking=False)
        got.append(ok)
        if ok:
            lock.release()

    worker = threading.Thread(target=attempt)
    worker.start()
    worker.join(5)
    return got == [True]


@contextmanager
def held_elsewhere(lock):
    """``lock`` held by a second thread for the length of the block."""
    taken, done = threading.Event(), threading.Event()

    def hold() -> None:
        with lock:
            taken.set()
            done.wait(10)

    worker = threading.Thread(target=hold)
    worker.start()
    assert taken.wait(5), "the helper thread never took the lock"
    try:
        yield
    finally:
        done.set()
        worker.join(5)
