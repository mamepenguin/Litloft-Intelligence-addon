"""SPEC-ADDON-234 helper contract items 3, 4, 5a and I6 to I9, I17, I21: how the alignment helper
is started and ended, which environment it gets, how a reply is matched, the deadlines, the
back-off, and what "a start is complete" means. SPEC-ADDON-229's contract applied to this helper's
own manager. Real subprocesses of ``tests/align_fake_helper.py`` or of the real entry point over
``tests/align_fake_backend.py``, and an injected clock.

SPEC-ID: SPEC-ADDON-234
SPEC-ID: SPEC-ADDON-229
SPEC-ID: SPEC-ADDON-222
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.align_helper_doubles import (  # noqa: F401
    ADDON_ROOT,
    Call,
    advance_in_steps,
    aligner_module,
    env,
    group_members,
    handle_fields,
    is_reaped,
    is_running,
    reopen_aligner,
    state_of,
    unavailable_error,
    wait_for,
    write_media,
)
from tests.blip_helper_doubles import AliveWatcher
from tests.onnx_encoder_doubles import served, world  # noqa: F401
from tests.test_spec_addon_229_command_and_env import (
    ALLOWED_SAMPLE,
    FORBIDDEN_SAMPLE,
    _EXACT,
    _PREFIXES,
    _expected_from,
    _seed_server_env,
)
from tests.vec_partition_db import search_index  # noqa: F401

DRIVER = Path(__file__).resolve().parent / "align_server_driver.py"


def _media(env, name="a.mp4", seconds=12.5) -> str:
    return write_media(env.media_dir / name, seconds=seconds)


def _start_helper(env) -> dict:
    aligner = aligner_module()
    aligner.acquire_job()
    assert aligner.load_waveform(_media(env)) is not None
    return env.starts()[-1]


def _span(env, text="hello world", language="en"):
    aligner = aligner_module()
    with aligner.job_scope():
        return aligner.align_span(_media(env), 0.0, 3.0, text, language)


# --- I7: command, environment, group, descriptors ----------------------------------------------------------


def test_spec_addon_234_I7_a_helpers_environment_is_exactly_the_allowlist_of_229(env, monkeypatch):
    _seed_server_env(monkeypatch)
    expected = _expected_from(dict(os.environ))
    env.start_aligner()

    start = _start_helper(env)

    assert start["env"] == expected


def test_spec_addon_234_I7_no_secret_and_no_unlisted_name_reaches_the_helper(env, monkeypatch):
    _seed_server_env(monkeypatch)
    env.start_aligner()

    start = _start_helper(env)

    assert sorted(set(start["env"]) & set(FORBIDDEN_SAMPLE)) == []
    assert not [n for n in start["env"] if n.startswith("LLM_API_KEY")]
    assert "CORE_INTERNAL_SECRET" not in start["env"]
    assert not [n for n in start["env"] if "TRANSCRIPTION" in n.upper() or "ASSEMBLYAI" in n.upper() or "DEEPGRAM" in n.upper()]
    assert all("sk-secret" not in v and "core-secret" not in v for v in start["env"].values())


@pytest.mark.parametrize("name", sorted(ALLOWED_SAMPLE))
def test_spec_addon_234_I7_every_listed_name_that_the_server_has_is_passed_with_its_value(env, monkeypatch, name):
    _seed_server_env(monkeypatch)
    env.start_aligner()

    start = _start_helper(env)

    assert start["env"].get(name) == ALLOWED_SAMPLE[name]


@pytest.mark.parametrize("server_value", [None, "0", "1"])
def test_spec_addon_234_I7_the_manager_sets_pythonunbuffered_to_one(env, monkeypatch, server_value):
    _seed_server_env(monkeypatch)
    if server_value is None:
        monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    else:
        monkeypatch.setenv("PYTHONUNBUFFERED", server_value)
    env.start_aligner()

    assert _start_helper(env)["env"]["PYTHONUNBUFFERED"] == "1"


def test_spec_addon_234_I7_the_helper_is_started_in_its_own_process_group_and_the_servers_directory(env, tmp_path, monkeypatch):
    elsewhere = tmp_path / "server-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    env.start_aligner()

    start = _start_helper(env)

    assert start["pgid"] == start["pid"] and start["pgid"] != os.getpgid(0)
    assert start["ppid"] == os.getpid()
    assert os.path.realpath(start["cwd"]) == os.path.realpath(elsewhere)


def test_spec_addon_234_I7_the_helper_is_started_with_close_fds(env):
    read_end, write_end = os.pipe()
    os.set_inheritable(write_end, True)
    os.set_inheritable(read_end, True)
    try:
        env.start_aligner(command=env.command(leak_fd=write_end))
        start = _start_helper(env)
    finally:
        os.close(read_end)
        os.close(write_end)

    assert start["leak_fd_open"] is False
    assert write_end not in start["open_fds"] and read_end not in start["open_fds"]


def test_spec_addon_234_I7_close_fds_a_new_group_and_the_allowlist_are_requested_of_the_process_start(env):
    env.record_popen(fail=True)
    env.start_aligner()

    with pytest.raises(unavailable_error()):
        aligner_module().load_waveform(_media(env))

    (args, kwargs), *_ = env.popen_calls
    assert kwargs.get("close_fds", True) is True
    assert kwargs.get("start_new_session") is True or kwargs.get("process_group") is not None or kwargs.get("preexec_fn")
    assert kwargs.get("shell", False) is False
    assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
    assert set(kwargs["env"]) <= _EXACT | {n for n in kwargs["env"] if n.startswith(_PREFIXES)}


def test_spec_addon_234_item1_the_default_command_is_the_documented_one(env):
    env.record_popen(fail=True)
    env.use_default_manager()

    with pytest.raises(unavailable_error()):
        aligner_module().load_waveform(_media(env))

    (args, kwargs), *_ = env.popen_calls
    command = args[0] if args else kwargs["args"]
    assert list(command) == [
        sys.executable,
        "-m",
        "app.helpers.align",
        "--cache-dir",
        str(env.cache),
        "--backend",
        "app.helpers.align_model",
    ]


def test_spec_addon_234_item1_a_manager_takes_its_command_as_an_argument(env):
    marker = "/nonexistent/some-other-interpreter"
    env.record_popen(fail=True)
    env.start_aligner(command=[marker, "-m", "x"])

    with pytest.raises(unavailable_error()):
        aligner_module().load_waveform(_media(env))

    (args, kwargs), *_ = env.popen_calls
    assert list(args[0] if args else kwargs["args"]) == [marker, "-m", "x"]


# --- I6: replies and deadlines ----------------------------------------------------------------------------------


def test_spec_addon_234_I6_a_reply_for_another_id_is_never_returned_for_this_request(env):
    env.start_aligner()
    path = _media(env)
    forged = {"event": "aligned", "segments": [[{"word": "FORGED", "start": 0.1, "end": 0.2}]]}
    env.directive(
        ops={
            "align": {
                "foreign_before": [
                    {"id_offset": 1, "event": forged},
                    {"id_offset": -1, "event": forged},
                    {"id_offset": 1000, "event": forged},
                ]
            }
        }
    )
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, 0.0, 3.0, "genuine words", "en")

    assert outcome == "aligned"
    assert [u["text"] for u in units] == ["genuine", "words"]


def test_spec_addon_234_I6_a_reply_with_an_id_the_manager_never_sent_does_not_complete_a_load(env):
    env.start_aligner()
    env.directive(ops={"load": {"foreign_before": [{"id_offset": 7, "event": {"event": "loaded", "seconds": 999.0}}], "seconds": 3.5}})
    aligner = aligner_module()
    aligner.acquire_job()

    handle = aligner.load_waveform(_media(env))

    assert 3.5 in handle_fields(handle).values(), "the reply of another id completed the load"


def test_spec_addon_234_I6_lines_that_are_not_protocol_never_complete_a_request_and_are_logged(env):
    env.start_aligner()
    env.directive(ops={"align": {"malformed_before": True, "stdout_noise": ["plain text", '{"event": "aligned"}', "[1, 2]", '"x"']}})
    path = _media(env)
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, 0.0, 3.0, "real answer", "en")

    assert outcome == "aligned" and [u["text"] for u in units] == ["real", "answer"]
    assert env.records(logging.INFO, "align"), "an ignored line is logged naming the alignment helper"


def test_spec_addon_234_I6_a_helper_that_only_prints_noise_leaves_the_request_to_its_deadline(env):
    env.start_aligner()
    env.directive(ops={"align": {"malformed_before": True, "hang": True}})
    path = _media(env)
    aligner = aligner_module()

    def call():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "hello", "en")

    thread = Call(call)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    time.sleep(0.5)

    assert not thread.done, "a malformed line completed the request"
    advance_in_steps(env.clock, 100, step=10)
    advance_in_steps(env.clock, 25, step=1, pause=0.1)
    assert thread.finished(10) and thread.result == ("load_failed", None)


def test_spec_addon_234_I6_a_late_reply_of_a_killed_request_is_never_returned_for_the_next_one(env):
    env.start_aligner()
    path = _media(env)
    env.directive(ops={"align": {"gate": True}})
    aligner = aligner_module()

    def first():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "first request", "en")

    thread = Call(first)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    old_pid = env.last_pid()
    n = env.requests("align")[0]["n"]
    advance_in_steps(env.clock, 100, step=10)
    advance_in_steps(env.clock, 25, step=1, pause=0.1)
    assert thread.finished(10)
    env.go(n)
    env.directive()

    outcome, units = _span(env, "second request")

    assert outcome == "aligned" and [u["text"] for u in units] == ["second", "request"]
    assert wait_for(lambda: is_reaped(old_pid), 10)
    assert env.last_pid() != old_pid


def test_spec_addon_234_I6_the_deadline_fires_also_while_the_write_of_the_request_is_blocked(env):
    env.start_aligner()
    env.directive(stall_after=1)
    path = _media(env)
    aligner = aligner_module()
    big = "word " * 800_000

    def call():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, big, "en")

    thread = Call(call)
    assert wait_for(lambda: len(env.events("stalled")) == 1, 10)
    time.sleep(0.8)
    assert not thread.done, "the write of a 4 MB request cannot have completed: the helper reads nothing"
    advance_in_steps(env.clock, 100, step=10)
    advance_in_steps(env.clock, 25, step=1, pause=0.1)

    assert thread.finished(15), "a blocked write held the request past its deadline"
    assert thread.result == ("load_failed", None)
    assert wait_for(lambda: is_reaped(env.last_pid()), 10)


def test_spec_addon_234_I6_stderr_lines_of_the_helper_are_logged_with_their_text(env):
    env.start_aligner()
    env.directive(ops={"align": {"stderr_lines": 3}})

    _span(env)

    assert wait_for(lambda: len(env.records(logging.WARNING, "fake-helper-stderr")) >= 1, 10)


# --- I8: one helper at a time, the end of the server --------------------------------------------------------------


def test_spec_addon_234_I8_two_callers_at_once_get_their_own_results_from_one_helper(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)

    def work(text):
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, text, "en")

    one, two = Call(work, "alpha beta"), Call(work, "gamma delta epsilon")

    assert one.finished(15) and two.finished(15)
    assert [u["text"] for u in one.result[1]] == ["alpha", "beta"]
    assert [u["text"] for u in two.result[1]] == ["gamma", "delta", "epsilon"]
    assert len(env.starts()) == 1


def test_spec_addon_234_I8_a_call_that_arrives_while_the_old_helper_is_stopping_starts_its_helper_only_after_the_old_one_has_exited(env):
    env.start_aligner()
    aligner = aligner_module()
    watcher = env.watchers.append(AliveWatcher(env)) or env.watchers[-1]
    path = _media(env)
    with aligner.job_scope():
        aligner.load_waveform(path)
    first = env.last_pid()
    env.directive(stop_delay=1.5)
    env.clock.advance(61)
    aligner.check_idle_unload()
    assert wait_for(lambda: state_of(aligner._manager) == "stopping", 10)

    with aligner.job_scope():
        result = aligner.align_span(path, 0.0, 3.0, "after the stop", "en")

    assert result[0] == "aligned"
    assert is_reaped(first)
    assert watcher.stop() == 1, "two alignment helpers were alive at once"
    assert len(env.starts()) == 2


def test_spec_addon_234_I8_after_a_timeout_kill_no_process_of_the_group_remains_and_none_is_a_zombie(env):
    env.start_aligner()
    env.directive(grandchild=True, ops={"align": {"hang": True}})
    path = _media(env)
    aligner = aligner_module()

    def call():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "hello", "en")

    thread = Call(call)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    start = env.starts()[0]
    advance_in_steps(env.clock, 100, step=10)
    advance_in_steps(env.clock, 25, step=1, pause=0.1)
    assert thread.finished(10)

    assert wait_for(lambda: is_reaped(start["pid"]), 10), "the killed helper was not reaped"
    assert group_members(start["pgid"]) == []


def test_spec_addon_234_I8_a_helper_that_died_while_idle_is_reaped_and_leaves_no_group_member(env):
    env.start_aligner()
    env.directive(grandchild=True)
    aligner = aligner_module()
    aligner.acquire_job()
    aligner.load_waveform(_media(env))
    start = env.starts()[0]

    os.kill(start["pid"], signal.SIGKILL)

    assert wait_for(lambda: is_reaped(start["pid"]), 10)
    assert wait_for(lambda: group_members(start["pgid"]) == [], 10)
    assert wait_for(lambda: state_of(aligner._manager) == "absent", 10)


def test_spec_addon_234_I9_a_helper_found_dead_before_a_request_is_written_is_replaced_once_and_the_request_sent(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    with aligner.job_scope():
        aligner.load_waveform(path)
    dead = env.last_pid()
    os.kill(dead, signal.SIGKILL)
    assert wait_for(lambda: not is_running(dead), 10), "the kill has not taken effect yet"

    with aligner.job_scope():
        result = aligner.align_span(path, 0.0, 3.0, "after the death", "en")

    assert result[0] == "aligned"
    assert len(env.starts()) == 2


def test_spec_addon_234_I8_the_shutdown_ends_a_busy_helper_within_the_grace_and_reaps_it(env):
    manager = env.start_aligner(clock=None)
    env.directive(grandchild=True, ops={"align": {"hang": True}})
    aligner = aligner_module()
    path = _media(env)

    def call():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "hello", "en")

    thread = Call(call)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    start = env.starts()[0]

    began = time.monotonic()
    manager.shutdown()
    elapsed = time.monotonic() - began

    assert elapsed < 10.5
    assert thread.finished(5) and thread.result == ("unavailable", None)
    assert is_reaped(start["pid"]) and group_members(start["pgid"]) == []
    assert state_of(manager) == "closed"


def test_spec_addon_234_I8_an_idle_helper_gets_the_stop_message_and_time_to_leave_on_shutdown(env):
    manager = env.start_aligner(clock=None)
    env.directive(stop_delay=1.5)
    aligner_module().acquire_job()
    aligner_module().load_waveform(_media(env))
    pid = env.last_pid()

    manager.shutdown()

    assert is_reaped(pid)
    assert (env.state / f"graceful-{pid}").exists(), "an idle helper must be given the stop message and time to leave"


def _run_driver(env, state: str, how: str):
    media = _media(env)
    proc = subprocess.Popen(
        [sys.executable, str(DRIVER), "--cache-dir", str(env.cache), "--media", media, "--state", state, "--exit", how],
        cwd=ADDON_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    line = proc.stdout.readline()
    if line.strip() != "READY":
        proc.kill()
        pytest.fail(f"the driver did not get ready: {line!r} {proc.stderr.read()[-3000:]}")
    pids = {e["pid"] for e in env.backend_events("load_audio")}
    assert len(pids) == 1, "the driver must have exactly one helper"
    return proc, pids.pop()


@pytest.mark.parametrize("state", ["busy", "idle"])
@pytest.mark.parametrize("how", ["kill", "clean"])
def test_spec_addon_234_I8_the_helper_has_exited_within_ten_seconds_of_the_end_of_the_server(env, state, how):
    proc, helper = _run_driver(env, state, how)
    try:
        assert is_running(helper)
        proc.stdin.write("go\n")
        proc.stdin.flush()
        assert proc.wait(60) is not None
        assert wait_for(lambda: not is_running(helper), 10), f"the helper outlived the server ({how}, {state})"
    finally:
        for pid in (helper, proc.pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


# --- I9 and I21: what a start is, and the back-off --------------------------------------------------------------------


@pytest.mark.parametrize("failure", [{"die_before_loading": 3}, {"die_before_ready": "kill"}, {"die_before_loading": "kill"}])
def test_spec_addon_234_I9_three_starts_that_ended_before_their_first_reply_stop_all_starts_for_five_minutes(env, failure):
    env.start_aligner()
    env.directive(**failure)
    for _ in range(3):
        assert _span(env)[0] == "unavailable"
    assert len(env.starts()) == 3

    started = time.monotonic()
    assert _span(env) == ("unavailable", None)
    assert time.monotonic() - started < 1.0, "a call in the back-off must answer at once"
    assert len(env.starts()) == 3

    env.directive()
    env.clock.advance(299)
    assert _span(env) == ("unavailable", None) and len(env.starts()) == 3
    env.clock.advance(3)
    assert _span(env)[0] == "aligned" and len(env.starts()) == 4


def test_spec_addon_234_I9_the_first_reply_to_a_prepare_or_an_align_resets_the_count(env):
    env.start_aligner()
    env.directive(die_before_loading=3)
    assert _span(env)[0] == "unavailable" and _span(env)[0] == "unavailable"
    env.directive()
    assert _span(env)[0] == "aligned"
    os.kill(env.last_pid(), signal.SIGKILL)
    assert wait_for(lambda: state_of(aligner_module()._manager) == "absent", 10)
    env.directive(die_before_loading=3)
    assert _span(env)[0] == "unavailable" and _span(env)[0] == "unavailable"
    starts = len(env.starts())

    assert _span(env)[0] == "unavailable"

    assert len(env.starts()) == starts + 1, "the count did not restart: the back-off began on the second failure"


def test_spec_addon_234_I21_a_death_in_a_load_before_any_prepare_or_align_reply_counts_as_a_failed_start(env):
    env.start_aligner()
    env.directive(ops={"load": {"die": "kill"}})
    aligner = aligner_module()
    for _ in range(3):
        with pytest.raises(unavailable_error()):
            aligner.acquire_job()
            aligner.load_waveform(_media(env))
    assert len(env.starts()) == 3

    with pytest.raises(unavailable_error()):
        aligner.load_waveform(_media(env))

    assert len(env.starts()) == 3, "the fourth load started a helper inside the back-off"


def test_spec_addon_234_I21_a_loaded_reply_does_not_complete_a_start(env):
    env.start_aligner()
    env.directive(ops={"prepare": {"die": "kill"}})
    aligner = aligner_module()
    for _ in range(3):
        with pytest.raises(unavailable_error()):
            aligner.acquire_job()
            aligner.load_waveform(_media(env), ("en",))
    assert len(env.starts()) == 3

    with pytest.raises(unavailable_error()):
        aligner.load_waveform(_media(env), ("en",))

    assert len(env.starts()) == 3
    assert len(env.requests("load")) == 3, "each load was answered, and still the starts counted as failed"


@pytest.mark.parametrize("prepare_reply", [{}, {"outcome": "unsupported"}, {"outcome": "load_failed"}, {"error": "x"}])
def test_spec_addon_234_I21_any_first_reply_to_a_prepare_completes_the_start_so_a_later_death_is_not_counted(env, prepare_reply):
    env.start_aligner()
    env.directive(ops={"prepare": prepare_reply})
    for round_ in range(5):
        _span(env)
        os.kill(env.last_pid(), signal.SIGKILL)
        assert wait_for(lambda: state_of(aligner_module()._manager) == "absent", 10)
        assert len(env.starts()) == round_ + 1

    _span(env)

    assert len(env.starts()) == 6, "the helper was refused a start: deaths after a reply were counted"


def test_spec_addon_234_I21_the_first_reply_to_an_align_completes_the_start_when_no_prepare_came_before_it(env):
    env.start_aligner()
    aligner = aligner_module()
    for round_ in range(5):
        aligner.acquire_job()
        handle = aligner.load_waveform(_media(env))
        with aligner.window_budget():
            assert aligner.align_segment(handle, 0.0, 3.0, "one two", "en") is not None
        os.kill(env.last_pid(), signal.SIGKILL)
        assert wait_for(lambda: state_of(aligner._manager) == "absent", 10)
        assert len(env.starts()) == round_ + 1

    aligner.acquire_job()
    assert aligner.load_waveform(_media(env)) is not None
    assert len(env.starts()) == 6, "deaths after an align reply were counted as failed starts"


def test_spec_addon_234_I21_a_death_in_an_align_after_the_start_is_complete_is_a_failure_of_its_request_only(env):
    env.start_aligner()
    env.directive(ops={"align": {"die": "kill"}})
    for _ in range(6):
        assert _span(env, "x y") == ("load_failed", None), "a death in an align is load_failed"

    assert len(env.starts()) == 6, "the prepare's reply had completed each start: no back-off"


def test_spec_addon_234_I21_a_clean_stop_before_any_prepare_or_align_reply_counts_neither_way(env):
    env.start_aligner()
    aligner = aligner_module()
    for _ in range(5):
        with aligner.job_scope():
            aligner.load_waveform(_media(env))
        env.clock.advance(61)
        aligner.check_idle_unload()
        assert wait_for(lambda: state_of(aligner._manager) == "absent", 10)

    with aligner.job_scope():
        assert aligner.load_waveform(_media(env)) is not None
    assert len(env.starts()) == 6


def test_spec_addon_234_item3_a_helper_that_says_nothing_for_120_seconds_is_a_failed_start(env):
    env.start_aligner()
    env.directive(never_loading=True)
    thread = Call(_span, env)
    assert wait_for(lambda: len(env.starts()) == 1, 10)
    pid = env.last_pid()

    advance_in_steps(env.clock, 110, step=10)
    time.sleep(0.4)
    assert not thread.done, "loading is due 120 seconds after the start"
    advance_in_steps(env.clock, 15, step=1, pause=0.1)

    assert thread.finished(10) and thread.result == ("unavailable", None)
    assert wait_for(lambda: is_reaped(pid), 10)


def test_spec_addon_234_item3_ready_is_due_30_seconds_after_loading(env):
    env.start_aligner()
    env.directive(never_ready=True)
    thread = Call(_span, env)
    assert wait_for(lambda: len(env.events("loading")) == 1, 10)
    pid = env.last_pid()
    time.sleep(0.4)

    advance_in_steps(env.clock, 25, step=5)
    time.sleep(0.4)
    assert not thread.done, "ready is due 30 seconds after loading"
    advance_in_steps(env.clock, 10, step=1, pause=0.1)

    assert thread.finished(10) and thread.result == ("unavailable", None)
    assert wait_for(lambda: is_reaped(pid), 10)


# --- I17: the lifespan ---------------------------------------------------------------------------------------------


async def test_spec_addon_234_I17_the_lifespan_stops_the_helper_before_it_awaits_the_follow_up_workers_stop(env, served, monkeypatch):  # noqa: F811
    from app.workers.followup import FollowupWorker

    manager = env.start_aligner(clock=None)
    seen: dict = {}

    async with served.running():
        aligner = aligner_module()
        aligner.acquire_job()
        assert await asyncio.to_thread(aligner.load_waveform, _media(env)) is not None
        pid = env.last_pid()
        real_stop = FollowupWorker.stop

        async def spying_stop(self, *a, **kw):
            # BLIP's shutdown is a thread started before this stop is awaited and joined at the end
            # of the lifespan; the helper's must be the same, so while this stop runs the helper
            # is already on its way out, and without a start in the same step it would stay.
            seen["gone_while_stop_runs"] = await asyncio.to_thread(
                wait_for, lambda: not is_running(pid), 10
            )
            return await real_stop(self, *a, **kw)

        monkeypatch.setattr(FollowupWorker, "stop", spying_stop)

    assert seen, "the follow-up worker was never stopped"
    assert seen["gone_while_stop_runs"] is True, (
        "the helper was not stopped in the step that starts BLIP's shutdown, before the follow-up worker's stop"
    )
    assert state_of(manager) in ("closed", "absent")
    assert is_reaped(pid)


async def test_spec_addon_234_I17_a_second_lifespan_in_the_same_process_starts_a_helper_again(env, served):  # noqa: F811
    aligner = aligner_module()
    env.start_aligner(clock=None)
    async with served.running():
        aligner.acquire_job()
        assert await asyncio.to_thread(aligner.load_waveform, _media(env)) is not None
    assert len(env.starts()) == 1
    env.use_default_manager()
    env.record_popen(redirect="fake")

    async with served.running():
        aligner.acquire_job()
        handle = await asyncio.to_thread(aligner.load_waveform, _media(env))

    assert handle is not None, "the second lifespan did not reopen the aligner"
    assert len(env.starts()) == 2


async def test_spec_addon_234_I17_a_busy_helper_is_aborted_within_eight_seconds_and_the_event_loop_is_not_held(env, served):  # noqa: F811
    env.start_aligner(clock=None)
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
        env.directive(grandchild=True, ops={"align": {"hang": True}})
        aligner = aligner_module()
        path = _media(env)

        def call():
            with aligner.job_scope():
                return aligner.align_span(path, 0.0, 3.0, "hello", "en")

        pending = Call(call)
        assert await served.until(lambda: env.requests("align") != [], 15)
        pid = env.last_pid()
        beat = asyncio.create_task(heartbeat())
        left_at = time.monotonic()

    elapsed = time.monotonic() - left_at
    stop_beating.set()
    await beat

    assert elapsed < 10.5, f"the lifespan took {elapsed:.1f}s to end with a busy helper"
    assert pending.finished(5) and pending.result == ("unavailable", None)
    assert is_reaped(pid)
    assert group_members(env.starts()[0]["pgid"]) == []
    assert max(gaps) < 1.0, f"the event loop was held for {max(gaps):.1f}s while the manager stopped"


async def test_spec_addon_222_revises_I7b_no_alignment_helper_is_running_ten_seconds_after_a_clean_shutdown(env, served):  # noqa: F811
    env.start_aligner(clock=None)
    async with served.running():
        aligner = aligner_module()
        aligner.acquire_job()
        assert await asyncio.to_thread(aligner.load_waveform, _media(env)) is not None
        assert [p for p in env.pids() if is_running(p)]

    assert await served.until(lambda: not [p for p in env.pids() if is_running(p)], 10)
    assert all(is_reaped(p) for p in env.pids())


def test_spec_addon_222_revises_I7_the_alignment_helper_writes_nothing_under_onnx_1(env):
    onnx = env.cache / "onnx" / "1"
    onnx.mkdir(parents=True)
    (onnx / "model.onnx").write_bytes(b"artifact")
    (onnx / "model.status.json").write_text("{}")

    def tree():
        return {
            str(p.relative_to(env.cache)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(env.cache.rglob("*"))
            if "onnx" in p.parts
        }

    before = tree()
    env.start_aligner(command=env.entry_command())
    aligner = aligner_module()
    path = _media(env)
    with aligner.job_scope():
        assert aligner.load_waveform(path, ("en",)) is not None
        assert aligner.align_span(path, 0.0, 3.0, "hello world", "en")[0] == "aligned"

    assert tree() == before
