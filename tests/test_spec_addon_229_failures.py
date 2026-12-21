"""SPEC-ADDON-229 item 2 (failure cases), the deadlines of contract items 3 and 6, and
invariants I5, I6 (deadline), I8 (after a kill), I11. Real subprocesses of
``tests/blip_fake_helper.py``; the time of the deadlines and of the back-off is the injected clock,
which the tests advance (the supervisor of the manager reads it)."""

from __future__ import annotations

import os
import signal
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
    state_of,
    timed,
    wait_for,
)


def _started(env, count: int = 1, timeout: float = 10.0) -> None:  # noqa: F811
    assert wait_for(lambda: len(env.starts()) >= count, timeout), f"{count} helper start(s) expected"


def _gone(env, start: dict, timeout: float = 10.0) -> bool:  # noqa: F811
    return wait_for(lambda: is_reaped(start["pid"]) and group_members(start["pgid"]) == [], timeout)


def _mentions(env, *words: str) -> bool:  # noqa: F811
    return any(any(w in r.getMessage().lower() for w in words) for r in env.records(minimum=30, needle="blip"))


# --- the helper cannot start ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "directive",
    [{"die_before_loading": 3}, {"die_before_ready": 3}, {"die_before_loading": "kill"}, {"die_before_ready": "kill"}],
    ids=["exit-before-loading", "exit-before-ready", "kill-before-loading", "kill-before-ready"],
)
def test_spec_addon_229_item2_a_helper_that_exits_before_ready_is_a_failed_start_none_and_reaped(env, directive):  # noqa: F811
    env.start_blip()
    env.directive(grandchild=True, **directive)

    assert env.caption(make_image()) is None

    (start,) = env.starts()
    assert _gone(env, start), "the failed helper must be reaped and its group empty"
    assert env.records(minimum=30, needle="blip"), "the reason is logged"


def test_spec_addon_229_item2_the_exit_code_of_a_helper_that_failed_to_start_is_in_the_log(env):  # noqa: F811
    env.start_blip()
    env.directive(die_before_ready=17)

    assert env.caption(make_image()) is None

    assert _mentions(env, "17"), [r.getMessage() for r in env.records(minimum=20)]


def test_spec_addon_229_item2_no_loading_line_within_120_seconds_is_a_failed_start(env):  # noqa: F811
    env.start_blip()
    env.directive(never_loading=True, grandchild=True)
    call = env.caption_in_thread(make_image())
    _started(env)
    time.sleep(0.5)

    env.clock.advance(119)
    assert not call.finished(1.5), "the start was abandoned before 120 seconds"

    env.clock.advance(2)
    assert call.finished(10), "the start was not abandoned after 120 seconds without a loading line"
    assert call.result is None
    assert _gone(env, env.starts()[0])
    assert _mentions(env, "timeout", "timed out", "deadline", "loading")


def test_spec_addon_229_item2_no_ready_line_within_900_seconds_of_loading_is_a_failed_start(env):  # noqa: F811
    env.start_blip()
    env.directive(never_ready=True, grandchild=True)
    call = env.caption_in_thread(make_image())
    assert wait_for(lambda: env.events("loading") != [], 10)
    time.sleep(0.5)

    env.clock.advance(500)
    assert not call.finished(1.5), "the 120 second limit must stop applying once loading was read"
    env.clock.advance(399)
    assert not call.finished(1.5), "the start was abandoned before 900 seconds after loading"

    env.clock.advance(2)
    assert call.finished(10), "the start was not abandoned 900 seconds after loading"
    assert call.result is None
    assert _gone(env, env.starts()[0])
    assert _mentions(env, "timeout", "timed out", "deadline", "ready")


def test_spec_addon_229_item2_a_first_download_that_takes_most_of_900_seconds_still_succeeds(env):  # noqa: F811
    env.start_blip()
    env.directive(loading_sleep=2.0)
    image = make_image()
    call = env.caption_in_thread(image)
    assert wait_for(lambda: env.events("loading") != [], 10)
    time.sleep(0.4)

    env.clock.advance(850)

    assert call.finished(15)
    assert call.result == expected_text(image)
    assert len(env.starts()) == 1


def test_spec_addon_229_item2_a_caller_waiting_during_a_failed_start_returns_none_without_a_start_of_its_own(env):  # noqa: F811
    env.start_blip()
    env.directive(start_sleep=1.5, die_before_loading=3)
    first = env.caption_in_thread(make_image(seed=1))
    _started(env)
    second = env.caption_in_thread(make_image(seed=2))

    assert first.finished(15) and second.finished(15)

    assert first.result is None and second.result is None
    assert len(env.starts()) == 1, "the waiting caller must not start a helper of its own"
    assert [r for r in env.requests()] == []


def test_spec_addon_229_item2_a_caller_that_arrives_after_a_failed_start_starts_again(env):  # noqa: F811
    env.start_blip()
    env.directive(die_before_loading=3)
    assert env.caption(make_image(seed=1)) is None
    env.directive()
    image = make_image(seed=2)

    assert env.caption(image) == expected_text(image)

    assert len(env.starts()) == 2


# --- the back-off (I11) ---------------------------------------------------------------------------------------------------


def _fail_three_times(env) -> None:  # noqa: F811
    env.directive(die_before_loading=3)
    for n in range(3):
        assert env.caption(make_image(seed=n)) is None
    assert len(env.starts()) == 3


def test_spec_addon_229_i11_after_three_failed_starts_a_caption_is_none_at_once_and_starts_nothing(env):  # noqa: F811
    env.start_blip()
    _fail_three_times(env)
    env.directive()

    result, elapsed = timed(env.caption, make_image(seed=9))

    assert result is None
    assert elapsed < 0.5
    assert len(env.starts()) == 3, "no start is attempted during the back-off"


def test_spec_addon_229_i11_the_back_off_lasts_five_minutes_on_the_clock(env):  # noqa: F811
    env.start_blip()
    _fail_three_times(env)
    env.directive()

    env.clock.advance(299)
    assert env.caption(make_image(seed=9)) is None
    assert len(env.starts()) == 3, "still inside the 5 minutes"

    env.clock.advance(2)
    image = make_image(seed=10)
    assert env.caption(image) == expected_text(image)
    assert len(env.starts()) == 4, "after 5 minutes a start is attempted again"


def test_spec_addon_229_i11_two_failed_starts_do_not_start_the_back_off(env):  # noqa: F811
    env.start_blip()
    env.directive(die_before_loading=3)
    for n in range(2):
        assert env.caption(make_image(seed=n)) is None
    env.directive()
    image = make_image(seed=5)

    assert env.caption(image) == expected_text(image)
    assert len(env.starts()) == 3


def test_spec_addon_229_i11_a_ready_resets_the_count(env):  # noqa: F811
    env.start_blip()
    env.directive(die_before_loading=3)
    for n in range(2):
        assert env.caption(make_image(seed=n)) is None
    env.directive()
    assert env.caption(make_image(seed=3)) is not None
    from app.workers import blip

    blip.unload_model()
    assert wait_for(lambda: is_reaped(env.last_pid()), 10)
    env.directive(die_before_loading=3)
    assert env.caption(make_image(seed=4)) is None
    assert env.caption(make_image(seed=5)) is None
    assert len(env.starts()) == 5, "two failures after a ready are not a third failure in a row"

    assert env.caption(make_image(seed=6)) is None
    assert len(env.starts()) == 6, "the third failure in a row is still attempted"

    result, elapsed = timed(env.caption, make_image(seed=7))
    assert result is None and elapsed < 0.5
    assert len(env.starts()) == 6


def test_spec_addon_229_i11_failures_after_ready_do_not_count_as_failed_starts(env):  # noqa: F811
    env.start_blip()
    env.directive(error="no")
    for n in range(5):
        assert env.caption(make_image(seed=n)) is None
    env.directive()
    image = make_image(seed=9)

    assert env.caption(image) == expected_text(image)
    assert len(env.starts()) == 1


def test_spec_addon_229_i11_a_helper_that_dies_while_serving_is_replaced_by_the_next_request_with_no_back_off(env):  # noqa: F811
    env.start_blip()
    env.directive(die="kill")
    for n in range(4):
        assert env.caption(make_image(seed=n)) is None
    env.directive()
    image = make_image(seed=9)

    assert env.caption(image) == expected_text(image)
    assert len(env.starts()) == 5


# --- the helper dies ----------------------------------------------------------------------------------------------------


def test_spec_addon_229_item2_a_helper_that_dies_while_serving_returns_none_is_reaped_and_replaced(env):  # noqa: F811
    env.start_blip()
    env.directive(grandchild=True, die="kill")

    assert env.caption(make_image()) is None

    (first,) = env.starts()
    assert _gone(env, first), "the dead helper must be reaped and its group killed"
    env.directive()
    image = make_image(seed=2)
    assert env.caption(image) == expected_text(image)
    assert env.starts()[-1]["pid"] != first["pid"]


def test_spec_addon_229_i11_a_helper_found_dead_before_the_request_is_written_is_replaced_once_and_the_request_sent(env):  # noqa: F811
    env.start_blip()
    assert env.caption(make_image(seed=1)) is not None
    (first,) = env.starts()
    os.killpg(first["pgid"], signal.SIGKILL)
    assert wait_for(lambda: not is_running(first["pid"]), 5), "the kill has not taken effect"
    image = make_image(seed=2)

    result = env.caption(image)

    assert result == expected_text(image)
    assert len(env.starts()) == 2
    assert len(env.requests()) == 2
    assert env.requests()[-1]["pid"] == env.starts()[-1]["pid"], "the request is sent to the replacement, once"


def test_spec_addon_229_i11_a_replacement_that_also_fails_is_a_failed_start_not_a_second_replacement(env):  # noqa: F811
    env.start_blip()
    assert env.caption(make_image(seed=1)) is not None
    (first,) = env.starts()
    os.killpg(first["pgid"], signal.SIGKILL)
    assert wait_for(lambda: not is_running(first["pid"]), 5), "the kill has not taken effect"
    env.directive(die_before_loading=3)

    assert env.caption(make_image(seed=2)) is None

    assert len(env.starts()) == 2, "the dead helper is replaced once"
    assert len(env.requests()) == 1


def test_spec_addon_229_item6_a_helper_that_dies_while_idle_is_reaped_its_group_killed_and_the_state_is_absent(env):  # noqa: F811
    manager = env.start_blip()
    env.directive(grandchild=True)
    assert env.caption(make_image()) is not None
    (start,) = env.starts()
    grandchild = env.events("grandchild")[0]["grandchild"]
    os.kill(start["pid"], signal.SIGKILL)

    assert wait_for(lambda: is_reaped(start["pid"]), 10), "a helper that died while idle must be reaped (no zombie)"
    assert wait_for(lambda: not is_running(grandchild), 10), "the rest of its group must be killed"
    assert group_members(start["pgid"]) == []
    assert wait_for(lambda: state_of(manager) == "absent", 5)


# --- a request that takes too long (I6, I8) -------------------------------------------------------------------------------------


def test_spec_addon_229_i6_a_request_has_300_seconds_and_then_the_group_is_killed_and_the_caption_is_none(env):  # noqa: F811
    env.start_blip()
    env.directive(hang=True, grandchild=True)
    call = env.caption_in_thread(make_image())
    assert wait_for(lambda: env.events("request") != [], 10)
    time.sleep(0.4)

    env.clock.advance(299)
    assert not call.finished(1.5), "the request was abandoned before 300 seconds"

    env.clock.advance(2)
    assert call.finished(10), "the request was not abandoned after 300 seconds"
    assert call.result is None
    assert _gone(env, env.starts()[0]), "after a timeout kill no process of the group remains and no zombie is left"
    assert _mentions(env, "timeout", "timed out", "deadline")


def test_spec_addon_229_i6_after_a_timeout_the_helper_is_discarded_and_the_next_request_gets_its_own_answer(env):  # noqa: F811
    env.start_blip()
    env.directive(sleep=1.0)
    call = env.caption_in_thread(make_image(seed=1))
    assert wait_for(lambda: env.events("request") != [], 10)
    env.clock.advance(301)
    assert call.finished(10) and call.result is None
    env.directive()
    image = make_image(seed=2)

    result = env.caption(image)

    assert result == expected_text(image), "a late reply of the abandoned request must never be taken for this one"
    first, second = env.starts()
    assert first["pid"] != second["pid"], "the helper that timed out is discarded, not reused"
    assert wait_for(lambda: is_reaped(first["pid"]), 5)


def test_spec_addon_229_i6_the_deadline_fires_while_the_write_of_a_large_request_is_blocked(env):  # noqa: F811
    env.start_blip()
    env.directive(ignore_read=True, grandchild=True)
    big = make_image(1000, 800, seed=3)
    call = env.caption_in_thread(big)
    assert wait_for(lambda: env.events("header") != [], 10)
    time.sleep(0.6)

    env.clock.advance(299)
    assert not call.finished(1.5), "the write was abandoned before 300 seconds"

    env.clock.advance(2)
    assert call.finished(10), "the deadline did not fire while the write was blocked on a helper that reads nothing"
    assert call.result is None
    assert _gone(env, env.starts()[0])


def test_spec_addon_229_item3_a_caller_waiting_behind_another_request_has_no_deadline_of_its_own(env):  # noqa: F811
    env.start_blip()
    env.directive(sleep=2.5)
    first_image, second_image = make_image(seed=1), make_image(seed=2)
    first = env.caption_in_thread(first_image)
    assert wait_for(lambda: len(env.events("header")) >= 1, 10)
    second = env.caption_in_thread(second_image)
    time.sleep(0.3)

    env.clock.advance(280)
    assert first.finished(15)
    assert first.result == expected_text(first_image)
    assert wait_for(lambda: len(env.events("header")) >= 2, 10)
    env.clock.advance(280)

    assert second.finished(15), "the second request never completed"
    assert second.result == expected_text(second_image), (
        "560 seconds after it arrived, 280 after its own write began: it still has its 300 seconds"
    )


# --- the supervisor kills a stopping helper after 10 seconds ------------------------------------------------------------------


def test_spec_addon_229_item6_a_stopping_helper_that_has_not_exited_after_10_seconds_is_killed(env):  # noqa: F811
    from app.workers import blip

    manager = env.start_blip()
    env.directive(stop_ignore=True, grandchild=True)
    env.settings(blip_idle_unload=300)
    assert env.caption(make_image()) is not None
    (start,) = env.starts()
    env.clock.advance(400)

    blip.check_idle_unload()
    assert wait_for(lambda: env.events("stop") != [], 5)

    env.clock.advance(9)
    assert not wait_for(lambda: not is_running(start["pid"]), 1.5), "killed before the 10 seconds were over"
    assert state_of(manager) == "stopping"

    env.clock.advance(2)
    assert _gone(env, start), "the stopping helper was not killed and reaped after 10 seconds"
    assert wait_for(lambda: state_of(manager) == "absent", 5)


# --- the real default command, offline: the caption is None and the reason is logged ---------------------------------------------


def test_spec_addon_229_item2_the_real_default_helper_cannot_load_a_model_that_is_not_in_the_cache_so_the_caption_is_none(env, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    env.settings(model="nobody/not-in-the-cache")
    env.use_default_manager()

    result, elapsed = timed(env.caption, make_image())

    assert result is None
    assert elapsed < 60
    assert env.records(minimum=30, needle="blip"), "the reason the helper could not start is logged"
