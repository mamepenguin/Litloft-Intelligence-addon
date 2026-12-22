"""SPEC-ADDON-229 item 3 (the states), item 11 (idle), invariants I4, I8 (after an exit or a
kill), I9 (``check_idle_unload`` and ``unload_model`` do not wait) and I10 (one helper at a
time). Real subprocesses of ``tests/blip_fake_helper.py``; time is the injected clock."""

from __future__ import annotations

import threading
import time

import pytest

from tests.blip_helper_doubles import (
    env,  # noqa: F401
    expected_text,
    group_members,
    is_reaped,
    is_running,
    make_image,
    pillow_real,  # noqa: F401
    proc_state,
    state_of,
    timed,
    wait_for,
)


def _warm(env):  # noqa: F811
    manager = env.start_blip()
    assert env.caption(make_image(seed=100)) is not None
    return manager, env.last_pid()


# --- I4: when the helper exits ----------------------------------------------------------------------------------------------


def test_spec_addon_229_i4_the_next_caption_after_the_idle_exit_starts_a_new_helper_and_succeeds(env):  # noqa: F811
    from app.workers import blip

    _, first = _warm(env)
    env.clock.advance(400)
    blip.check_idle_unload()
    assert wait_for(lambda: is_reaped(first), 10)
    image = make_image(seed=2)

    result = env.caption(image)

    assert result == expected_text(image)
    assert len(env.starts()) == 2 and env.last_pid() != first


def test_spec_addon_229_i4_idle_is_measured_from_the_end_of_the_last_request_and_a_request_in_flight_is_never_idle(env):  # noqa: F811
    from app.workers import blip

    env.settings(blip_idle_unload=300)
    env.start_blip()
    env.directive(sleep=2.0)
    image = make_image(seed=1)
    call = env.caption_in_thread(image)
    assert wait_for(lambda: env.events("header") != [], 10)

    env.clock.advance(250)
    blip.check_idle_unload()
    blip.unload_model()

    assert call.finished(15)
    assert call.result == expected_text(image), "a helper with a request in flight must not be stopped"
    pid = env.last_pid()
    assert not wait_for(lambda: not is_running(pid), 1.0)
    blip.check_idle_unload()
    assert not wait_for(lambda: not is_running(pid), 1.0), "the request ended at clock+250: that is not 300 s ago"

    env.clock.advance(299)
    blip.check_idle_unload()
    assert not wait_for(lambda: not is_running(pid), 1.0), "299 s after the end of the request"

    env.clock.advance(2)
    blip.check_idle_unload()
    assert wait_for(lambda: is_reaped(pid), 10), "301 s after the end of the request"


def test_spec_addon_229_item11_each_request_moves_the_start_of_the_idle_time(env):  # noqa: F811
    from app.workers import blip

    env.settings(blip_idle_unload=300)
    _, pid = _warm(env)
    env.clock.advance(250)
    assert env.caption(make_image(seed=2)) is not None
    env.clock.advance(250)

    blip.check_idle_unload()

    assert not wait_for(lambda: not is_running(pid), 1.0), "250 s after the second request is within the window"
    assert len(env.starts()) == 1


def test_spec_addon_229_i4_a_stopped_helper_is_asked_to_stop_not_killed(env):  # noqa: F811
    from app.workers import blip

    env.settings(blip_idle_unload=300)
    _, pid = _warm(env)
    env.clock.advance(400)

    blip.check_idle_unload()

    assert wait_for(lambda: is_reaped(pid), 10)
    assert (env.state / f"graceful-{pid}").exists(), "the helper must leave on the stop message, not on a kill"


# --- item 3: the states ----------------------------------------------------------------------------------------------------------


def test_spec_addon_229_item3_the_states_follow_the_table(env):  # noqa: F811
    from app.workers import blip

    env.settings(blip_idle_unload=300)
    manager = env.start_blip()
    assert state_of(manager) == "absent"

    env.directive(loading_sleep=1.5)
    call = env.caption_in_thread(make_image(seed=1))
    assert wait_for(lambda: state_of(manager) == "starting", 5)
    assert call.finished(15)
    assert wait_for(lambda: state_of(manager) == "idle", 2)

    env.directive(sleep=1.5)
    call = env.caption_in_thread(make_image(seed=2))
    assert wait_for(lambda: state_of(manager) == "busy", 5)
    assert call.finished(15)
    assert wait_for(lambda: state_of(manager) == "idle", 2)

    env.directive(stop_delay=1.5)
    env.clock.advance(400)
    blip.check_idle_unload()
    assert state_of(manager) == "stopping"
    assert wait_for(lambda: state_of(manager) == "absent", 10)


def test_spec_addon_229_item3_a_closed_manager_starts_nothing_and_answers_none(env):  # noqa: F811
    from app.workers import blip

    manager = env.start_blip()
    assert env.caption(make_image()) is not None
    manager.shutdown()
    assert state_of(manager) == "closed"
    starts = len(env.starts())

    result, elapsed = timed(env.caption, make_image(seed=2))

    assert result is None and elapsed < 0.5
    assert len(env.starts()) == starts
    blip.check_idle_unload()
    blip.unload_model()
    assert len(env.starts()) == starts


def test_spec_addon_229_item3_a_shutdown_while_a_helper_is_starting_kills_it_and_the_waiting_caller_gets_none(env):  # noqa: F811
    manager = env.start_blip(clock=None)
    env.directive(loading_sleep=30, grandchild=True)
    call = env.caption_in_thread(make_image())
    assert wait_for(lambda: env.events("loading") != [], 10)
    assert state_of(manager) == "starting"

    _, elapsed = timed(manager.shutdown)

    assert call.finished(10), "the caller waiting for the start never came back"
    assert call.result is None
    (start,) = env.starts()
    assert wait_for(lambda: is_reaped(start["pid"]) and group_members(start["pgid"]) == [], 10)
    assert state_of(manager) == "closed"
    assert elapsed < 10


# --- I9: neither call waits ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["in-flight", "starting", "hung", "stopping"])
def test_spec_addon_229_i9_check_idle_unload_and_unload_model_return_within_100_ms_and_never_stop_a_request(env, scenario):  # noqa: F811
    from app.workers import blip

    env.settings(blip_idle_unload=1)
    image = make_image(seed=1)
    manager = env.start_blip()
    call = None
    if scenario == "stopping":
        assert env.caption(make_image(seed=9)) is not None
        env.directive(stop_delay=3.0)
        env.clock.advance(50)
        blip.check_idle_unload()
        assert state_of(manager) == "stopping"
    elif scenario == "in-flight":
        env.directive(sleep=3.0)
        call = env.caption_in_thread(image)
        assert wait_for(lambda: env.events("header") != [], 10)
    elif scenario == "starting":
        env.directive(loading_sleep=3.0)
        call = env.caption_in_thread(image)
        assert wait_for(lambda: env.events("loading") != [], 10)
    else:
        env.directive(hang=True)
        call = env.caption_in_thread(image)
        assert wait_for(lambda: env.events("request") != [], 10)
    env.clock.advance(100)
    pid = env.last_pid()

    _, check_elapsed = timed(blip.check_idle_unload)
    _, unload_elapsed = timed(blip.unload_model)
    _, again = timed(blip.check_idle_unload)

    assert max(check_elapsed, unload_elapsed, again) < 0.1, (check_elapsed, unload_elapsed, again)
    if scenario in ("in-flight", "starting"):
        assert call.finished(20)
        assert call.result == expected_text(image), "a request in flight (or a start for one) must not be stopped"
    elif scenario == "hung":
        assert is_running(pid), "a helper with a request in flight is not stopped by either call"
        assert not call.finished(1.0)
        env.clock.advance(301)
        assert call.finished(10) and call.result is None


def test_spec_addon_229_i9_the_idle_task_calls_do_not_wait_for_a_lock_a_request_holds(env):  # noqa: F811
    from app.workers import blip

    env.settings(blip_idle_unload=1)
    env.start_blip()
    env.directive(hang=True)
    first = env.caption_in_thread(make_image(seed=1))
    assert wait_for(lambda: env.events("request") != [], 10)
    second = env.caption_in_thread(make_image(seed=2))
    time.sleep(0.3)
    env.clock.advance(50)

    elapsed = [timed(f)[1] for f in (blip.check_idle_unload, blip.unload_model)]

    assert max(elapsed) < 0.1
    env.directive()
    env.clock.advance(300)
    assert first.finished(10) and second.finished(30)
    assert first.result is None
    assert second.result is not None, "the caller that waited behind the hung request is served by a new helper"


# --- I10: at most one helper alive -----------------------------------------------------------------------------------------------


def test_spec_addon_229_i10_a_request_during_stopping_starts_its_helper_only_after_the_old_one_has_exited(env):  # noqa: F811
    """Also SPEC-ADDON-222 I7 as revised: at most one BLIP helper is alive."""
    from app.workers import blip

    env.settings(blip_idle_unload=300)
    _, old = _warm(env)
    watcher = env.watch()
    env.directive(stop_delay=2.0)
    env.clock.advance(400)
    blip.check_idle_unload()
    assert wait_for(lambda: env.events("stop") != [], 5)
    env.directive()
    image = make_image(seed=2)

    started = time.monotonic()
    result = env.caption(image)
    waited = time.monotonic() - started

    assert result == expected_text(image)
    assert waited >= 1.0, "the request must wait for the stopping helper to exit"
    assert watcher.stop() <= 1, f"two helpers were alive at once: {watcher.alive_at_max}"
    old_exit = [e for e in env.events("exit") if e["pid"] == old][0]
    assert env.starts()[-1]["t"] >= old_exit["t"], "the new helper started before the old one exited"
    assert len(env.starts()) == 2


def test_spec_addon_229_i10_two_callers_at_once_get_their_own_results_from_one_helper(env):  # noqa: F811
    """Also SPEC-ADDON-222 I7 as revised: at most one BLIP helper is alive."""
    env.start_blip()
    env.directive(sleep=0.4)
    watcher = env.watch()
    images = [make_image(5 + n, 4, seed=n) for n in range(2)]

    calls = [env.caption_in_thread(i) for i in images]

    assert all(c.finished(30) for c in calls)
    assert [c.result for c in calls] == [expected_text(i) for i in images]
    assert watcher.stop() == 1
    assert len(env.starts()) == 1


def test_spec_addon_229_i10_many_callers_and_stops_at_once_never_mix_a_request_or_run_two_helpers(env):  # noqa: F811
    from app.workers import blip

    env.start_blip()
    watcher = env.watch()
    callers = 3
    per_caller = 5
    results: dict[tuple[int, int], tuple[object, str]] = {}
    hammer_stop = threading.Event()

    def caller(n: int) -> None:
        for k in range(per_caller):
            image = make_image(3 + n, 2 + k, seed=n * 100 + k)
            results[(n, k)] = (env.caption(image), expected_text(image))

    def hammer() -> None:
        while not hammer_stop.is_set():
            blip.unload_model()
            time.sleep(0.02)

    threads = [threading.Thread(target=caller, args=(n,), daemon=True) for n in range(callers)]
    stopper = threading.Thread(target=hammer, daemon=True)
    stopper.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join(90)
    hammer_stop.set()
    stopper.join(5)

    assert len(results) == callers * per_caller, "a caller never came back"
    wrong = {k: v for k, v in results.items() if v[0] != v[1]}
    assert wrong == {}, "a caller received something other than its own answer"
    assert env.events("protocol_error") == [], "a stop interleaved with a request"
    assert watcher.stop() <= 1, f"two helpers were alive at once: {watcher.alive_at_max}"


# --- I8: after an exit or a kill, no process of the group remains and no zombie is left ----------------------------------


def test_spec_addon_229_i8_after_an_idle_stop_the_group_is_killed_and_the_helper_reaped(env):  # noqa: F811
    from app.workers import blip

    env.settings(blip_idle_unload=300)
    env.start_blip()
    env.directive(grandchild=True)
    assert env.caption(make_image()) is not None
    (start,) = env.starts()
    grandchild = env.events("grandchild")[0]["grandchild"]
    assert is_running(grandchild)
    env.clock.advance(400)

    blip.check_idle_unload()

    assert wait_for(lambda: is_reaped(start["pid"]), 10)
    assert wait_for(lambda: not is_running(grandchild), 10), "a process of the helper's group outlived the helper"
    assert group_members(start["pgid"]) == []


def test_spec_addon_229_i8_after_a_shutdown_the_group_is_killed_and_the_helper_reaped(env):  # noqa: F811
    manager = env.start_blip()
    env.directive(grandchild=True)
    assert env.caption(make_image()) is not None
    (start,) = env.starts()
    grandchild = env.events("grandchild")[0]["grandchild"]

    manager.shutdown()

    assert is_reaped(start["pid"]), "the helper was not reaped when shutdown returned"
    assert wait_for(lambda: not is_running(grandchild), 10)
    assert group_members(start["pgid"]) == []


def test_spec_addon_229_i8_every_helper_of_many_lives_is_reaped_with_no_zombie(env):  # noqa: F811
    from app.workers import blip

    env.start_blip()
    env.directive(grandchild=True)
    for n in range(4):
        assert env.caption(make_image(seed=n)) is not None
        blip.unload_model()
        assert wait_for(lambda: is_reaped(env.last_pid()), 10)
    pids = env.pids()
    assert len(pids) == 4

    assert all(is_reaped(p) for p in pids)
    assert all(not is_running(e["grandchild"]) for e in env.events("grandchild"))
    assert [p for p in pids if proc_state(p) == "Z"] == [], "a helper was left as a zombie"
