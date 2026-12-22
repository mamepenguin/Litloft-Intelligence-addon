"""Round-2 review fixes for the BLIP caption helper (SPEC-ADDON-229; SPEC-ADDON-228 where it
applies).

Covers the helper's exit on a model-load failure with the input thread blocked on standard
input, and the shutdown of a helper that is serving a request when its reply arrives.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

import pytest

from tests.blip_helper_doubles import (
    ADDON_ROOT,
    env,  # noqa: F401
    is_reaped,
    make_image,
    pillow_real,  # noqa: F401
    state_of,
    wait_for,
)


def _run_load_failure(env, message: str) -> None:  # noqa: F811
    child_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    proc = subprocess.Popen(
        env.entry_command(),
        cwd=ADDON_ROOT,
        env=child_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        start_new_session=True,
    )
    try:
        proc.wait(20)
        stderr = proc.stderr.read().decode("utf-8", errors="replace")
        returncode = proc.returncode
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(5)
    lines = [line for line in stderr.splitlines() if line.strip()]
    assert returncode == 1, f"exit status was {returncode}; stderr tail: {lines[-5:]}"
    assert lines, "the load failure wrote nothing to stderr"
    assert lines[-1] == f"RuntimeError: {message}", f"last stderr line was {lines[-1]!r}"


def test_spec_addon_229_a_load_failure_exits_with_status_one_and_the_exception_as_the_last_stderr_line(env):  # noqa: F811
    message = "the weights are corrupt (round 2)"
    env.backend(load_raise=message)

    failures: list[str] = []
    attempts = 10
    for attempt in range(attempts):
        try:
            _run_load_failure(env, message)
        except AssertionError as exc:
            failures.append(f"attempt {attempt + 1}: {exc}")

    assert failures == [], (
        f"{len(failures)} of {attempts} load-failure starts failed; first failure: {failures[0]}"
    )


def test_spec_addon_229_a_busy_shutdown_stops_the_helper_as_soon_as_the_in_flight_reply_arrives(env):  # noqa: F811
    manager = env.start_blip()
    env.directive(sleep=1.0)
    image = make_image(seed=1)
    call = env.caption_in_thread(image)
    assert wait_for(lambda: env.events("request") != [], 10)
    pid = env.last_pid()

    finished = threading.Event()
    started = time.monotonic()

    def run_shutdown() -> None:
        manager.shutdown()
        finished.set()

    thread = threading.Thread(target=run_shutdown, daemon=True)
    thread.start()
    try:
        assert wait_for(lambda: env.events("reply") != [], 5), "the in-flight reply never arrived"
        stopped_in_time = wait_for(lambda: env.events("stop") != [], 2.0)
        if not stopped_in_time:
            env.clock.advance(9)
        assert finished.wait(10), "shutdown did not return"
        elapsed = time.monotonic() - started
    finally:
        thread.join(5)

    assert call.finished(5)
    assert call.result is None
    assert state_of(manager) == "closed"
    assert stopped_in_time, "shutdown did not send the stop message after the in-flight reply arrived"
    assert env.events("stop")[0]["pid"] == pid
    assert wait_for(lambda: is_reaped(pid), 10)
    assert (env.state / f"graceful-{pid}").exists(), "the helper was killed instead of stopping"
    assert elapsed < 4.0, f"shutdown took {elapsed:.2f}s, not well before the 8 s grace"


def test_spec_addon_229_a_busy_shutdown_waits_out_the_grace_when_no_reply_arrives(env):  # noqa: F811
    manager = env.start_blip()
    env.directive(hang=True)
    call = env.caption_in_thread(make_image(seed=2))
    assert wait_for(lambda: env.events("request") != [], 10)
    pid = env.last_pid()

    finished = threading.Event()

    def run_shutdown() -> None:
        manager.shutdown()
        finished.set()

    thread = threading.Thread(target=run_shutdown, daemon=True)
    thread.start()
    try:
        time.sleep(0.3)
        env.clock.advance(7)
        assert not finished.wait(0.5), "shutdown returned before the 8 s grace without a reply"
        assert env.events("stop") == [], "shutdown sent stop before the grace expired"
        env.clock.advance(2)
        assert finished.wait(10), "shutdown did not kill the helper after the grace"
    finally:
        thread.join(5)

    assert call.finished(5)
    assert call.result is None
    assert state_of(manager) == "closed"
    assert is_reaped(pid)
    assert not (env.state / f"graceful-{pid}").exists()
