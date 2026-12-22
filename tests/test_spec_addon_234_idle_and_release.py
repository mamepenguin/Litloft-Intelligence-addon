"""SPEC-ADDON-234 items 10 and 11 and I11, I16: the job count, ``release``, the 60 second linger and
the idle task, over a fake helper script and an injected clock.

SPEC-ID: SPEC-ADDON-234
SPEC-ID: SPEC-ADDON-232

Also the revision of SPEC-ADDON-232 I8: ``aligner.release_job`` holds nothing in the server to free
and runs neither ``gc.collect`` nor ``malloc_trim`` (the helper does, on ``release``).
"""

from __future__ import annotations

import asyncio
import collections
import gc
import os
import signal
import sys
import threading
import time
import types

import pytest

from tests.ocr_fixtures import pillow_real  # noqa: F401
from tests.align_helper_doubles import (  # noqa: F401
    Call,
    advance_in_steps,
    aligner_module,
    env,
    is_reaped,
    is_running,
    reopen_aligner,
    state_of,
    timed,
    wait_for,
    write_media,
)


def _media(env, name="a.mp4", seconds=12.5) -> str:
    return write_media(env.media_dir / name, seconds=seconds)


def _job_with_a_loaded_file(env):
    """Run one job that loads a file and ends; returns the handle."""
    aligner = aligner_module()
    with aligner.job_scope():
        return aligner.load_waveform(_media(env))


def _stopped(env, pid) -> bool:
    return wait_for(lambda: is_reaped(pid), 10)


# --- release (item 10, I11, I19) ---------------------------------------------------------------------------


def test_spec_addon_234_item10_when_the_count_falls_to_zero_a_release_is_written_to_the_idle_helper(env):
    env.start_aligner()

    _job_with_a_loaded_file(env)

    assert wait_for(lambda: len(env.releases()) == 1, 10)
    timeline = env.timeline()
    assert timeline.index(("request", "load")) < timeline.index(("release", None))
    assert env.releases()[0]["keys"] == ["op"], "release has no id and no reply"
    assert is_running(env.last_pid()), "release keeps the helper alive"


def test_spec_addon_234_item10_no_release_while_another_job_still_holds_the_aligner(env):
    env.start_aligner()
    aligner = aligner_module()

    with aligner.job_scope():
        with aligner.job_scope():
            aligner.load_waveform(_media(env))
        time.sleep(0.4)
        assert env.releases() == [], "the inner job ended but the outer still holds the aligner"

    assert wait_for(lambda: len(env.releases()) == 1, 10)


def test_spec_addon_234_item10_a_job_that_never_used_a_helper_starts_and_releases_nothing(env):
    env.start_aligner()
    env.record_popen()
    aligner = aligner_module()

    with aligner.job_scope():
        pass

    assert env.popen_calls == [] and env.starts() == [] and env.events() == []


def test_spec_addon_234_item10_a_follow_up_item_that_never_aligns_enters_and_leaves_the_scope_without_a_helper(env):
    env.start_aligner()
    aligner = aligner_module()

    for _ in range(3):
        with aligner.job_scope():
            pass

    assert env.starts() == [] and env.requests() == []


def test_spec_addon_234_item10_a_busy_helper_gets_no_release_and_leaves_with_the_idle_stop_instead(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    aligner.acquire_job()
    aligner.load_waveform(path)
    env.directive(ops={"align": {"gate": True}})
    in_flight = Call(lambda: aligner.align_span(path, 0.0, 3.0, "hello", "en"))
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    pid = env.last_pid()

    started = time.monotonic()
    aligner.release_job()
    assert time.monotonic() - started < 0.1, "release_job waited for the request in flight"
    env.go(env.requests("align")[0]["n"])
    assert in_flight.finished(10)
    time.sleep(0.4)

    assert env.releases() == [], "a release was written to a busy helper"
    env.clock.advance(61)
    aligner.check_idle_unload()
    assert wait_for(lambda: env.events("stop") != [], 10)
    assert _stopped(env, pid)


def test_spec_addon_234_I11_a_release_never_reaches_a_helper_after_a_later_jobs_load_has_completed(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    for round_ in range(25):
        aligner.acquire_job()
        ender = threading.Thread(target=aligner.release_job)
        ender.start()
        aligner.acquire_job()
        handle = aligner.load_waveform(path)
        ender.join(10)
        assert handle is not None
        assert aligner.is_loaded(handle) is True, f"round {round_}: the later job's file was released from under it"
        assert wait_for(lambda: env.timeline().count(("reply", "loaded")) == round_ + 1, 10)
        timeline = env.timeline()
        last_load_reply = max(i for i, item in enumerate(timeline) if item == ("reply", "loaded"))
        assert ("release", None) not in timeline[last_load_reply:], f"round {round_}: a release followed the load"
        aligner.release_job()
        assert wait_for(lambda: ("release", None) in env.timeline()[last_load_reply:], 10)


# --- the linger (item 11, I11) --------------------------------------------------------------------------------


def test_spec_addon_234_I11_the_helper_stays_for_sixty_seconds_after_the_last_job_and_leaves_after_that(env):
    env.start_aligner()
    _job_with_a_loaded_file(env)
    pid = env.last_pid()
    aligner = aligner_module()

    env.clock.advance(59)
    aligner.check_idle_unload()
    time.sleep(0.4)
    assert is_running(pid), "stopped 59 seconds after the last job"

    env.clock.advance(2)
    aligner.check_idle_unload()

    assert _stopped(env, pid)
    assert len(env.events("stop")) == 1


def test_spec_addon_234_I11_a_job_that_is_held_keeps_the_helper_however_long_it_takes(env):
    env.start_aligner()
    aligner = aligner_module()
    aligner.acquire_job()
    aligner.load_waveform(_media(env))
    pid = env.last_pid()

    env.clock.advance(10_000)
    aligner.check_idle_unload()
    time.sleep(0.4)

    assert is_running(pid) and env.events("stop") == []


def test_spec_addon_234_I11_the_linger_is_counted_from_the_end_of_the_last_request_when_that_is_later_than_the_last_job(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    _job_with_a_loaded_file(env)
    pid = env.last_pid()
    env.clock.advance(50)
    outcome, _units = aligner.align_span(path, 0.0, 3.0, "hello", "en")
    assert outcome == "aligned"

    env.clock.advance(50)
    aligner.check_idle_unload()
    time.sleep(0.4)
    assert is_running(pid), "only 50 seconds since the last request"

    env.clock.advance(11)
    aligner.check_idle_unload()

    assert _stopped(env, pid)


def test_spec_addon_234_I11_a_request_in_flight_is_never_stopped_by_the_idle_check(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    env.directive(ops={"align": {"gate": True}})
    in_flight = Call(lambda: aligner.align_span(path, 0.0, 3.0, "hello", "en"))
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    pid = env.last_pid()

    env.clock.advance(100)
    _none, elapsed = timed(aligner.check_idle_unload)
    time.sleep(0.4)

    assert elapsed < 0.1
    assert is_running(pid) and env.events("stop") == []
    env.go(env.requests("align")[0]["n"])
    assert in_flight.finished(10) and in_flight.result[0] == "aligned"


def test_spec_addon_234_I11_after_the_helper_has_left_the_next_call_starts_a_new_one_and_succeeds(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    _job_with_a_loaded_file(env)
    first = env.last_pid()
    env.clock.advance(61)
    aligner.check_idle_unload()
    assert _stopped(env, first)
    assert wait_for(lambda: state_of(aligner._manager) == "absent", 10)

    with aligner.job_scope():
        result = aligner.align_span(path, 0.0, 3.0, "hello", "en")

    assert result[0] == "aligned"
    assert len(env.starts()) == 2 and env.last_pid() != first


# --- 100 millisecond bounds (I11, I19) ----------------------------------------------------------------------------


def _bring_to(env, aligner, state):
    """Put the manager into ``state`` and return a cleanup that lets it end."""
    path = _media(env)
    if state == "busy":
        env.directive(ops={"align": {"gate": True}})
        Call(lambda: aligner.align_span(path, 0.0, 3.0, "hello", "en"))
        assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    elif state == "hang":
        env.directive(ops={"align": {"hang": True}})
        Call(lambda: aligner.align_span(path, 0.0, 3.0, "hello", "en"))
        assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    elif state == "starting":
        env.directive(start_sleep=3)
        Call(lambda: aligner.load_waveform(path))
        assert wait_for(lambda: state_of(aligner._manager) == "starting", 10)
    elif state == "stopping":
        with aligner.job_scope():
            aligner.load_waveform(path)
        env.directive(stop_delay=3)
        env.clock.advance(61)
        aligner.check_idle_unload()
        assert wait_for(lambda: state_of(aligner._manager) == "stopping", 10)
    elif state == "idle":
        with aligner.job_scope():
            aligner.load_waveform(path)
    return path


@pytest.mark.parametrize("state", ["idle", "busy", "hang", "starting", "stopping"])
def test_spec_addon_234_I11_check_idle_unload_acquire_job_and_release_job_return_within_100_ms_in_every_state(env, state):
    manager = env.start_aligner()
    aligner = aligner_module()
    _bring_to(env, aligner, state)
    assert state_of(manager) == ("busy" if state == "hang" else state)

    _r, idle_check = timed(aligner.check_idle_unload)
    _r, acquire = timed(aligner.acquire_job)
    _r, release = timed(aligner.release_job)

    assert max(idle_check, acquire, release) < 0.1, (idle_check, acquire, release)


# --- release_all, the test hook ----------------------------------------------------------------------------------


def test_spec_addon_234_item7_release_all_zeroes_the_job_count_and_frees_nothing_in_the_server(env):
    env.start_aligner()
    aligner = aligner_module()
    aligner.acquire_job()
    aligner.acquire_job()
    aligner.load_waveform(_media(env))
    pid = env.last_pid()

    aligner.release_all()
    env.clock.advance(61)
    aligner.check_idle_unload()

    assert _stopped(env, pid), "the count was not zeroed, so the helper was kept"
    assert env.releases() == [], "release_all sends nothing"


def test_spec_addon_234_item10_an_unpaired_release_job_does_not_drive_the_count_below_zero(env):
    env.start_aligner()
    aligner = aligner_module()
    aligner.release_job()
    aligner.release_job()

    aligner.acquire_job()
    aligner.load_waveform(_media(env))
    env.clock.advance(10_000)
    aligner.check_idle_unload()
    time.sleep(0.4)

    assert is_running(env.last_pid()), "one acquire must hold the aligner after two unpaired releases"


# --- the indexer's idle task (item 11) --------------------------------------------------------------------------


async def test_spec_addon_234_item11_the_indexers_idle_task_calls_check_idle_unload_on_every_tick(env, monkeypatch):
    from app import indexer

    env.start_aligner()
    _job_with_a_loaded_file(env)
    pid = env.last_pid()
    env.clock.advance(61)
    for name in (
        "check_whisper_idle_unload",
        "check_blip_idle_unload",
        "check_clip_concepts_idle_unload",
        "check_haas_idle_unload",
        "check_ocr_idle_unload",
        "check_clip_image_idle_unload",
    ):
        monkeypatch.setattr(indexer, name, lambda: None)
    ticks = {"n": 0}

    async def sleep(_seconds):
        ticks["n"] += 1
        if ticks["n"] > 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(indexer.asyncio, "sleep", sleep)
    manager = indexer.IndexManager.__new__(indexer.IndexManager)

    await manager._idle_unload_worker()

    assert ticks["n"] == 2
    assert await asyncio.to_thread(wait_for, lambda: is_reaped(pid), 10), "the idle task did not stop the helper"


# --- I16: nothing to free in the server -------------------------------------------------------------------------


def test_spec_addon_232_revises_I8_release_job_runs_no_gc_collect_and_no_malloc_trim_in_the_server(env, monkeypatch):
    env.start_aligner()
    callers: list[str] = []
    real_collect = gc.collect

    def collect(*a, **k):
        callers.append(sys._getframe(1).f_code.co_filename)
        return real_collect(*a, **k)

    def trim(*a, **k):
        callers.append(sys._getframe(1).f_code.co_filename)
        return False

    monkeypatch.setattr(gc, "collect", collect)
    import app.utils.memory as memory

    monkeypatch.setattr(memory, "malloc_trim", trim)

    _job_with_a_loaded_file(env)
    assert wait_for(lambda: len(env.releases()) == 1, 10), "the job did free something: in the helper"

    assert [c for c in callers if "aligner" in c or "/helpers/" in c] == []


_OPAQUE = (types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType, type)


def _heavy_things(*roots) -> list[str]:
    """Samples or model objects reachable from ``roots``: numpy/torch/whisperx objects, big byte
    strings, long lists of floats."""
    seen: set[int] = set()
    stack = list(roots)
    found: list[str] = []
    budget = 200_000
    while stack and budget:
        budget -= 1
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, _OPAQUE):
            continue
        seen.add(id(obj))
        root = type(obj).__module__.split(".")[0]
        if root in {"numpy", "torch", "whisperx", "transformers", "array"}:
            found.append(f"{type(obj).__module__}.{type(obj).__name__}")
        if isinstance(obj, (bytes, bytearray)) and len(obj) > 100_000:
            found.append(f"bytes[{len(obj)}]")
        if isinstance(obj, (list, tuple)) and len(obj) > 1000 and all(isinstance(x, float) for x in obj[:50]):
            found.append(f"floats[{len(obj)}]")
        if isinstance(obj, dict):
            stack.extend(obj.keys())
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset, collections.deque)):
            stack.extend(obj)
        elif hasattr(obj, "__dict__"):
            stack.append(vars(obj))
    return found


def test_spec_addon_234_I16_after_the_last_jobs_exit_the_aligner_and_its_manager_hold_no_model_and_no_samples(env):
    import numpy as np

    # the detector itself finds a numpy array and a long float list and passes small plain values
    assert _heavy_things({"w": np.zeros(10)}) != []
    assert _heavy_things({"w": [0.5] * 5000}) != []
    assert _heavy_things({"w": [1, 2, 3], "t": ("a", 1.0)}) == []
    manager = env.start_aligner()
    aligner = aligner_module()
    _job_with_a_loaded_file(env)
    assert wait_for(lambda: len(env.releases()) == 1, 10)

    held = _heavy_things(
        {k: v for k, v in vars(aligner).items() if not k.startswith("__")},
        {k: v for k, v in vars(manager).items()},
    )

    assert held == []


# --- I16: the two helpers share nothing -------------------------------------------------------------------------


def _mutable_things(obj) -> dict[int, str]:
    out = {}
    scopes = [vars(obj)] + [vars(klass) for klass in type(obj).__mro__ if klass is not object]
    for scope in scopes:
        for name, value in scope.items():
            if name.startswith("__") or isinstance(value, (int, float, str, bytes, type(None), tuple, frozenset, bool, _OPAQUE, property)):
                continue
            out[id(value)] = name
    return out


@pytest.fixture()
def blip_manager(tmp_path, env):
    from app.helpers.manager import HelperManager
    from tests.blip_helper_doubles import FAKE_HELPER, FakeClock

    state = tmp_path / "blip-state"
    state.mkdir()
    clock = FakeClock()
    manager = HelperManager(command=[sys.executable, str(FAKE_HELPER), "--state-dir", str(state)], clock=clock)
    manager.test_state_dir = state
    yield manager
    clock.advance(10**6)
    manager.shutdown()


def test_spec_addon_234_I16_the_blip_helper_and_the_alignment_helper_share_no_state_object(env, blip_manager):
    aligner_manager = env.start_aligner()

    shared = set(_mutable_things(aligner_manager)) & set(_mutable_things(blip_manager))

    assert aligner_manager is not blip_manager
    assert shared == set(), [_mutable_things(aligner_manager)[i] for i in shared]


def test_spec_addon_234_I16_the_alignment_helpers_backoff_leaves_the_blip_helper_untouched(env, blip_manager, pillow_real):  # noqa: F811
    from tests.blip_helper_doubles import make_image

    aligner = aligner_module()
    env.start_aligner()
    env.directive(die_before_loading=3)
    path = _media(env)
    for _ in range(3):
        with aligner.job_scope():
            aligner.align_span(path, 0.0, 3.0, "hello", "en")
    with aligner.job_scope():
        assert aligner.align_span(path, 0.0, 3.0, "hello", "en") == ("unavailable", None)

    assert state_of(blip_manager) == "absent"
    assert blip_manager.caption(make_image(), max_tokens=50, num_beams=1)
    assert state_of(blip_manager) == "idle"


def test_spec_addon_234_I16_the_blip_helpers_backoff_leaves_the_alignment_helper_untouched(env, blip_manager, pillow_real):  # noqa: F811
    import json

    from tests.blip_helper_doubles import make_image

    aligner = aligner_module()
    manager = env.start_aligner()
    (blip_manager.test_state_dir / "directive.json").write_text(json.dumps({"die_before_loading": 3}))
    for _ in range(3):
        assert blip_manager.caption(make_image(), max_tokens=50, num_beams=1) is None
    assert blip_manager.caption(make_image(), max_tokens=50, num_beams=1) is None

    assert state_of(manager) == "absent"
    with aligner.job_scope():
        assert aligner.align_span(_media(env), 0.0, 3.0, "hello", "en")[0] == "aligned"
    assert state_of(manager) == "idle"
