"""SPEC-ADDON-229 contract item 10 and invariants I8 (the server ends) and I13: the lifespan
stops the manager in a thread, before the CLIP workers' own stop is awaited, with 8 seconds
before the group is killed; after the lifespan began shutting down no helper starts and a caption is
``None``; a helper leaves when the server process ends, cleanly or killed, even while busy."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.blip_helper_doubles import (
    ADDON_ROOT,
    env,  # noqa: F401
    group_members,
    is_reaped,
    is_running,
    make_image,
    pillow_real,  # noqa: F401
    state_of,
    wait_for,
)
from tests.onnx_encoder_doubles import served, world  # noqa: F401
from tests.vec_partition_db import search_index  # noqa: F401

DRIVER = Path(__file__).resolve().parent / "blip_server_driver.py"


# --- the lifespan -----------------------------------------------------------------------------------------------------------


async def _warm_in_lifespan(env, helper_directive: dict):  # noqa: F811
    env.directive(**helper_directive)
    env.settings(blip_idle_unload=300)
    result = await asyncio.to_thread(env.caption, make_image(seed=1))
    assert result is not None
    return env.last_pid()


async def test_spec_addon_229_item10_the_lifespan_stops_the_manager_before_it_awaits_the_index_managers_stop(env, served):  # noqa: F811
    from app import dependencies

    manager = env.start_blip(clock=None)
    seen: dict = {}

    async with served.running():
        pid = await _warm_in_lifespan(env, {"grandchild": True})
        index_manager = dependencies._index_manager
        real_stop = index_manager.stop

        async def spying_stop(*a, **kw):
            seen["helper_running"] = is_running(pid)
            seen["state"] = state_of(manager)
            return await real_stop(*a, **kw)

        env.monkeypatch.setattr(index_manager, "stop", spying_stop)

    assert seen, "the index manager was never stopped"
    assert seen["helper_running"] is False, "the helper still ran when the CLIP workers' stop was awaited"
    assert seen["state"] in ("closed", "absent")
    assert is_reaped(pid)
    assert group_members(env.starts()[0]["pgid"]) == []


async def test_spec_addon_229_item10_the_idle_helper_gets_its_grace_and_leaves_on_the_stop_message(env, served):  # noqa: F811
    env.start_blip(clock=None)
    async with served.running():
        pid = await _warm_in_lifespan(env, {"stop_delay": 1.5})

    assert is_reaped(pid)
    assert (env.state / f"graceful-{pid}").exists(), "an idle helper must be given the stop message and time to leave"


async def test_spec_addon_229_i13_after_the_lifespan_began_shutting_down_no_helper_starts_and_a_caption_is_none(env, served):  # noqa: F811
    manager = env.start_blip(clock=None)
    ctx = served.running()
    await ctx.__aenter__()
    pid = await _warm_in_lifespan(env, {"stop_delay": 3.0})
    starts_before = len(env.starts())
    shutdown = asyncio.create_task(ctx.__aexit__(None, None, None))
    try:
        assert await served.until(lambda: env.events("stop") != [], 15), "the helper never saw the stop message"

        started = time.monotonic()
        result = await asyncio.to_thread(env.caption, make_image(seed=2))
        elapsed = time.monotonic() - started

        assert result is None
        assert elapsed < 1.0, "a caption during shutdown must answer at once"
        assert len(env.starts()) == starts_before, "a helper was started while the server was shutting down"
    finally:
        await shutdown

    assert state_of(manager) == "closed"
    assert is_reaped(pid)
    assert await asyncio.to_thread(env.caption, make_image(seed=3)) is None
    assert len(env.starts()) == starts_before


async def test_spec_addon_229_i13_a_busy_helper_is_aborted_within_eight_seconds_and_the_event_loop_is_not_held(env, served):  # noqa: F811
    env.start_blip(clock=None)
    gaps: list[float] = []
    stop_beating = asyncio.Event()

    async def heartbeat():
        last = time.monotonic()
        while not stop_beating.is_set():
            await asyncio.sleep(0.02)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    async with served.running():
        env.settings(blip_idle_unload=300)
        env.directive(hang=True, grandchild=True)
        call = env.caption_in_thread(make_image(seed=1))
        assert await served.until(lambda: env.events("request") != [], 15)
        pid = env.last_pid()
        beat = asyncio.create_task(heartbeat())
        left_at = time.monotonic()

    elapsed = time.monotonic() - left_at
    stop_beating.set()
    await beat

    assert elapsed < 10.5, f"the lifespan took {elapsed:.1f}s to end with a busy helper"
    assert call.finished(5), "the request in flight was not aborted"
    assert call.result is None
    assert is_reaped(pid), "the busy helper was not killed and reaped"
    assert group_members(env.starts()[0]["pgid"]) == []
    assert max(gaps) < 1.0, f"the event loop was held for {max(gaps):.1f}s while the manager stopped"


async def test_spec_addon_229_revises_222_i7b_no_blip_helper_is_running_ten_seconds_after_a_clean_shutdown(env, served):  # noqa: F811
    """SPEC-ADDON-222 I7b as revised by SPEC-ADDON-229."""
    env.start_blip(clock=None)
    async with served.running():
        await _warm_in_lifespan(env, {"grandchild": True})
        assert [p for p in env.pids() if is_running(p)], "a helper is running before the shutdown"

    assert await served.until(lambda: not [p for p in env.pids() if is_running(p)], 10)
    assert all(is_reaped(p) for p in env.pids())


def test_spec_addon_229_revises_222_i7_the_helper_machinery_writes_nothing_under_onnx_1(env):  # noqa: F811
    """SPEC-ADDON-222 I7 as revised: the helper writes nothing under ``onnx/1/`` (a first download
    may write the Hugging Face cache, which the real helper does and R-5 measures)."""
    from app.workers import blip

    onnx = env.cache / "onnx" / "1"
    onnx.mkdir(parents=True)
    (onnx / "model.onnx").write_bytes(b"artifact")
    (onnx / "model.status.json").write_text("{}")

    def tree():
        return {str(p.relative_to(env.cache)): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(env.cache.rglob("*"))}

    before = tree()
    manager = env.start_blip()
    assert env.caption(make_image()) is not None
    env.clock.advance(1000)
    blip.check_idle_unload()
    assert wait_for(lambda: is_reaped(env.last_pid()), 10)
    assert env.caption(make_image(seed=2)) is not None
    manager.shutdown()

    assert tree() == before


# --- the server process ends -------------------------------------------------------------------------------------------------


def _run_driver(env, state: str, how: str):  # noqa: F811
    proc = subprocess.Popen(
        [sys.executable, str(DRIVER), "--cache-dir", str(env.cache), "--state", state, "--exit", how],
        cwd=ADDON_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        line = proc.stdout.readline()
    except Exception:  # noqa: BLE001
        line = ""
    if line.strip() != "READY":
        proc.kill()
        pytest.fail(f"the driver did not get ready: {line!r} {proc.stderr.read()[-3000:]}")
    helper_pids = [e["pid"] for e in env.backend_events("load")]
    assert len(helper_pids) == 1, "the driver must have exactly one helper"
    return proc, helper_pids[0]


@pytest.mark.parametrize("state", ["busy", "idle"])
@pytest.mark.parametrize("how", ["kill", "clean"])
def test_spec_addon_229_i8_the_helper_has_exited_within_ten_seconds_of_the_end_of_the_server(env, state, how):  # noqa: F811
    proc, helper = _run_driver(env, state, how)
    try:
        assert is_running(helper)
        proc.stdin.write("go\n")
        proc.stdin.flush()
        assert proc.wait(60) is not None, "the server stand-in did not end"
        ended = time.monotonic()

        assert wait_for(lambda: not is_running(helper), 10), (
            f"the helper was still running 10 s after the server ended ({how}, {state})"
        )
        assert time.monotonic() - ended < 10.5
    finally:
        for pid in (helper, proc.pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
