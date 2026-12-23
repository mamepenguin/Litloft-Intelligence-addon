"""SPEC-ADDON-234: the 150 second window budget includes the wait for the request lock.

SPEC-ID: SPEC-ADDON-234

I12: the calls of one write session share a budget of 150 seconds (waiting for the
request lock, at most 10 seconds a call, plus the requests, each with the deadline
of 120 seconds or the budget left, whichever is shorter); once the budget is spent
every further call returns ``None`` at once.
"""

from __future__ import annotations

import logging
import threading
import time

import pytest

from tests.align_helper_doubles import (  # noqa: F401
    Call,
    aligner_module,
    env,
    group_members,
    is_reaped,
    reopen_aligner,
    wait_for,
    write_media,
)

LOGGED = logging.INFO


def _media(env, name="a.mp4", seconds=12.5, **kw) -> str:
    return write_media(env.media_dir / name, seconds=seconds, **kw)


def _load(env, path=None, languages=()):
    path = path or _media(env)
    aligner = aligner_module()
    aligner.acquire_job()
    return path, aligner.load_waveform(path, languages)


def test_spec_addon_234_I12_a_request_lock_wait_inside_the_window_budget_ends_by_150_seconds(env):
    env.start_aligner()
    path, handle = _load(env, languages=("en",))
    aligner = aligner_module()
    env.directive(ops={"align": {"gate": True}})
    started_at = env.clock()
    first_done = threading.Event()
    proceed = threading.Event()
    results: list = []

    def session():
        with aligner.window_budget():
            results.append(aligner.align_segment(handle, 0.0, 3.0, "one", "en"))
            first_done.set()
            assert proceed.wait(10), "the test did not let the session continue"
            results.append(aligner.align_segment(handle, 0.0, 3.0, "two", "en"))

    session_thread = Call(session)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    env.clock.advance(119)
    env.go(env.requests("align")[0]["n"])
    assert first_done.wait(10), "the first call did not answer at 119 s"
    assert len(results) == 1 and results[0] is not None

    def blocker():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "other utterance", "en")

    held = Call(blocker)
    assert wait_for(lambda: len(env.requests("align")) == 2, 10)
    proceed.set()
    time.sleep(0.4)
    assert not session_thread.done, "the second call waits for the request lock"

    env.clock.advance(9)
    env.go(env.requests("align")[1]["n"])
    assert wait_for(lambda: len(env.requests("align")) == 3, 10), "the second request was not sent"
    assert held.finished(10) and held.result[0] == "aligned"
    pid = env.last_pid()

    env.clock.advance(21)
    time.sleep(0.3)
    assert not session_thread.done, "the second request still has its last second"
    for _ in range(8):
        if session_thread.done:
            break
        env.clock.advance(0.25)
        time.sleep(0.2)

    assert session_thread.finished(5), "the second request outlived the window budget"
    assert env.clock() - started_at <= 151.0, "the lock wait was not deducted from the budget"
    assert results[0] is not None and results[1] is None
    assert len(env.requests("align")) == 3, "after the timeout no further request is sent"
    assert wait_for(lambda: is_reaped(pid), 10)
    assert group_members(env.starts()[0]["pgid"]) == []
    assert env.records(LOGGED, "aligner gone") or env.records(LOGGED, "timed out")


def test_spec_addon_234_I12_a_lock_wait_that_exhausts_the_budget_returns_none_without_a_request(env):
    manager = env.start_aligner()
    path, handle = _load(env)
    aligner = aligner_module()
    env.directive(ops={"load": {"gate": True}})
    other = _media(env, "b.mp4")

    def blocker():
        with aligner.job_scope():
            return aligner.load_waveform(other)

    held = Call(blocker)
    assert wait_for(lambda: len(env.requests("load")) == 2, 10)
    blocker_load = env.requests("load")[1]

    real_align = manager.align
    entered = threading.Event()

    def align_after_delay(**kwargs):
        env.clock.advance(2)
        entered.set()
        return real_align(**kwargs)

    env.monkeypatch.setattr(manager, "align", align_after_delay)

    def second():
        with aligner.window_budget():
            env.clock.advance(140)
            return aligner.align_segment(handle, 0.0, 3.0, "two", "en")

    second_thread = Call(second)
    assert entered.wait(10), "the second call never reached the manager"
    env.clock.advance(9)
    time.sleep(0.2)
    assert not second_thread.done, "the second call is still waiting for the request lock"

    released_at = time.monotonic()
    env.go(blocker_load["n"])
    assert second_thread.finished(5), "the call did not return after the lock was released"
    assert second_thread.result is None
    assert time.monotonic() - released_at < 2.0
    assert held.finished(10) and held.result is not None
    assert env.requests("align") == [], "a call with no budget left must send no request"
    assert len(env.requests("load")) == 2
    assert env.records(LOGGED, "aligner busy")
