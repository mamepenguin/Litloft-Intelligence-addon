"""SPEC-ADDON-229 contract items 2, 7 and 8 and invariants I6 and I7 from the manager's side:
framing of a request, reply matching by request id, lines on standard output that are not
protocol, and what the manager does with the helper's standard error. A fake helper script
under a real subprocess (what the helper itself must do is in
``test_spec_addon_229_entry_point.py``)."""

from __future__ import annotations

import logging
import threading
import time

import pytest

from tests.blip_helper_doubles import (
    env,  # noqa: F401
    expected_text,
    make_image,
    pillow_real,  # noqa: F401
    wait_for,
)

HEADER_KEYS = ["bytes", "height", "id", "max_tokens", "mode", "num_beams", "op", "width"]


def _logged_by(env, image):  # noqa: F811
    """The result of one caption and how many INFO-or-above records about the helper it added."""
    before = len(env.records(minimum=logging.INFO, needle="blip"))
    result = env.caption(image)
    return result, len(env.records(minimum=logging.INFO, needle="blip")) - before


def _baseline(env) -> int:  # noqa: F811
    """What a clean caption on a warm helper logs, so that a dropped line must log more than that."""
    assert env.caption(make_image(seed=90)) is not None
    _, clean = _logged_by(env, make_image(seed=91))
    return clean


# --- item 2: framing ------------------------------------------------------------------------------


def test_spec_addon_229_item2_a_caption_request_is_one_json_line_with_exactly_these_keys(env):  # noqa: F811
    env.settings(max_tokens=21, num_beams=4)
    env.start_blip()
    image = make_image(11, 6)

    assert env.caption(image) == expected_text(image, 21, 4)

    (request,) = env.requests()
    assert request["op"] == "caption"
    assert request["keys"] == HEADER_KEYS
    assert request["mode"] == "RGB"
    assert request["bytes"] == 11 * 6 * 3
    assert (request["max_tokens"], request["num_beams"]) == (21, 4)


def test_spec_addon_229_item2_each_request_has_its_own_id_and_the_bytes_follow_exactly_the_header(env):  # noqa: F811
    env.start_blip()
    images = [make_image(w, h, seed=n) for n, (w, h) in enumerate([(2, 2), (30, 17), (1, 1), (200, 100)])]

    results = [env.caption(i) for i in images]

    assert results == [expected_text(i) for i in images]
    ids = [r["id"] for r in env.requests()]
    assert len(set(ids)) == len(ids) == 4
    assert env.events("protocol_error") == []
    assert len(env.starts()) == 1


def test_spec_addon_229_item2_the_stop_message_is_one_json_line_sent_when_the_helper_is_stopped(env):  # noqa: F811
    from app.workers import blip

    env.start_blip()
    assert env.caption(make_image()) is not None

    blip.unload_model()

    assert wait_for(lambda: env.events("stop") != [], 5), "the helper never read a stop message"
    assert wait_for(lambda: env.events("exit") != [], 5), "the helper did not exit on stop"
    assert env.events("protocol_error") == []


# --- I6: a reply is delivered only to the request whose id it carries -----------------------------------


@pytest.mark.parametrize(
    "offsets",
    [[-1], [1], [1000], [-1, 1], [-1, -2, 3]],
    ids=["previous-id", "next-id", "far-id", "both-sides", "several"],
)
def test_spec_addon_229_i6_a_reply_for_another_id_is_dropped_and_the_request_keeps_waiting(env, offsets):  # noqa: F811
    env.start_blip()
    clean = _baseline(env)
    env.directive(foreign_before=[{"id_offset": o, "text": f"FOREIGN-{o}"} for o in offsets])
    image = make_image(9, 9, seed=2)

    result, logged = _logged_by(env, image)

    assert result == expected_text(image)
    assert logged > clean, "a dropped reply is logged"


def test_spec_addon_229_i6_a_stale_reply_of_the_previous_request_is_never_the_next_ones_result(env):  # noqa: F811
    env.start_blip()
    first = make_image(4, 4, seed=1)
    assert env.caption(first) == expected_text(first)
    env.directive(foreign_before=[{"id_offset": -1, "text": "STALE-ANSWER"}])
    second = make_image(4, 4, seed=2)

    result = env.caption(second)

    assert result == expected_text(second)
    assert result != expected_text(first)


# --- I7: lines on stdout that are not protocol --------------------------------------------------------------------

NOISE = [
    "hello from a library",
    "[1, 2, 3]",
    '{"event": "caption", "text": "no id"}',
    '{"event": "bogus", "id": 1}',
    '{"not json',
    "null",
    '"a string"',
    "42",
]


@pytest.mark.parametrize("line", NOISE)
def test_spec_addon_229_i7_a_line_that_is_not_a_protocol_line_is_ignored_logged_and_never_completes_a_request(env, line):  # noqa: F811
    env.start_blip()
    clean = _baseline(env)
    env.directive(stdout_noise=[line])
    image = make_image(6, 5)

    result, logged = _logged_by(env, image)

    assert result == expected_text(image)
    assert logged > clean, "an ignored line is logged"


def test_spec_addon_229_i7_noise_before_loading_and_ready_does_not_fail_the_start(env):  # noqa: F811
    env.start_blip()
    env.directive(start_noise=["warming up", "{broken", "[]"])
    image = make_image()

    assert env.caption(image) == expected_text(image)
    assert len(env.starts()) == 1


def test_spec_addon_229_i7_noise_instead_of_a_reply_leaves_the_request_waiting_until_its_deadline(env):  # noqa: F811
    env.start_blip()
    env.directive(stdout_noise=["not a reply", "still not a reply"], hang=True)
    call = env.caption_in_thread(make_image())

    assert not call.finished(1.5), "a malformed line completed the request"

    env.clock.advance(301)
    assert call.finished(10)
    assert call.result is None


# --- I7 and item 7: standard error ----------------------------------------------------------------------------------


def test_spec_addon_229_item7_the_helpers_standard_error_is_logged_line_by_line_at_warning_level(env):  # noqa: F811
    env.start_blip()
    env.directive(stderr_lines=3, stderr_line_length=10)

    assert env.caption(make_image()) is not None

    assert wait_for(lambda: len(env.records(minimum=logging.WARNING, needle="stderr-line-")) >= 3, 5)
    for n in range(3):
        matching = env.records(minimum=logging.WARNING, needle=f"stderr-line-{n} ")
        assert len(matching) == 1, f"line {n} is one log record"
        assert matching[0].levelno == logging.WARNING


def test_spec_addon_229_i7_more_than_a_pipes_capacity_on_standard_error_does_not_stall_the_request(env):  # noqa: F811
    env.start_blip()
    env.directive(stderr_bytes=3 * 1024 * 1024)
    image = make_image(8, 8)

    call = env.caption_in_thread(image)

    assert call.finished(20), "the request stalled while the helper wrote to its standard error"
    assert call.result == expected_text(image)


def test_spec_addon_229_item7_standard_error_is_logged_at_most_ten_lines_a_second(env):  # noqa: F811
    env.start_blip()
    env.directive(stderr_lines=600, stderr_line_length=8)

    assert env.caption(make_image()) is not None
    time.sleep(1.5)

    times = sorted(r.created for r in env.records(minimum=logging.WARNING, needle="stderr-line-"))
    assert times, "none of the helper's standard error reached the log"
    assert len(times) < 600, "every line was logged"
    for i, start in enumerate(times):
        in_window = [t for t in times[i:] if t - start < 1.0]
        assert len(in_window) <= 10, f"{len(in_window)} lines logged within one second"


def test_spec_addon_229_item7_a_line_of_standard_error_is_bounded_when_logged(env):  # noqa: F811
    env.start_blip()
    env.directive(stderr_long=4 * 1024 * 1024)
    image = make_image(3, 3)

    call = env.caption_in_thread(image)

    assert call.finished(20)
    assert call.result == expected_text(image)
    assert wait_for(lambda: env.records(minimum=logging.WARNING, needle="LLLL") != [], 5)
    longest = max(len(r.getMessage()) for r in env.records(minimum=logging.WARNING, needle="LLLL"))
    assert longest < 1_000_000, f"a logged line of {longest} characters is not bounded"


def test_spec_addon_229_item7_the_stderr_reader_ends_with_the_child(env):  # noqa: F811
    from app.workers import blip

    env.start_blip()

    def cycle():
        assert env.caption(make_image()) is not None
        pid = env.last_pid()
        blip.unload_model()
        assert wait_for(lambda: not _alive(pid), 10)
        time.sleep(0.3)

    def _alive(pid):
        from tests.blip_helper_doubles import is_reaped

        return not is_reaped(pid)

    cycle()
    cycle()
    settled = threading.active_count()

    for _ in range(4):
        cycle()
    time.sleep(0.5)

    assert threading.active_count() <= settled, "threads accumulate over helper lives"
