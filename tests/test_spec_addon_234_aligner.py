"""SPEC-ADDON-234: ``app.workers.aligner`` as the server's side of the alignment helper, over a fake
helper script (``tests/align_fake_helper.py``) and an injected clock.

SPEC-ID: SPEC-ADDON-234

Invariants and items checked here: I4 (no ``whisperx`` in the server; the handle holds no samples),
I5 (the units, from the reduced segments), I10 and I15 and I23 (the outcomes and the requests that
are not sent), I12 (``align_segment`` under a write session), I19 (``is_loaded``), I24 (``prepare``
once per normalised language) and items 2, 3, 6, 8 and 9 of the normal flow. The job count, the
linger and ``release`` (item 10 and 11, I11, I16) are in ``test_spec_addon_234_idle_and_release.py``;
the process lifecycle (I6 to I9, I21) in ``test_spec_addon_234_lifecycle.py``.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time

import pytest

from tests.align_helper_doubles import (  # noqa: F401
    Call,
    advance_in_steps,
    aligner_module,
    env,
    group_members,
    handle_fields,
    is_reaped,
    is_running,
    reduced,
    reopen_aligner,
    state_of,
    timed,
    triples,
    unavailable_error,
    wait_for,
    write_media,
)


def _media(env, name="a.mp4", seconds=12.5, **kw) -> str:
    return write_media(env.media_dir / name, seconds=seconds, **kw)


LOGGED = logging.INFO


def _load(env, path=None, languages=()):
    """``load_waveform`` inside a job that stays open (the fixture's ``release_all`` ends it)."""
    path = path or _media(env)
    aligner = aligner_module()
    aligner.acquire_job()
    return path, aligner.load_waveform(path, languages)


def _in_session(fn):
    with aligner_module().window_budget():
        return fn()


def _align_requests(env):
    return env.requests("align")


# --- item 3 and I4: load_waveform ---------------------------------------------------------------


def test_spec_addon_234_item3_load_waveform_starts_the_helper_sends_load_and_returns_a_small_handle(env):
    env.start_aligner()
    path = _media(env, seconds=12.5)

    _path, handle = _load(env, path)

    assert handle is not None
    assert len(env.starts()) == 1
    (load,) = env.requests("load")
    assert sorted(load["keys"]) == ["id", "op", "path"] and load["req"]["path"] == path
    assert env.requests("prepare") == [] and env.requests("align") == []


def test_spec_addon_234_I4_the_handle_has_exactly_three_attributes_a_path_a_float_of_seconds_and_an_int_and_holds_no_samples(env):
    env.start_aligner()
    env.directive(ops={"load": {"seconds": 12.5}})
    path = _media(env)

    _p, handle = _load(env, path)

    fields = handle_fields(handle)
    assert len(fields) == 3, fields
    values = list(fields.values())
    texts = [v for v in values if isinstance(v, (str, os.PathLike))]
    floats = [v for v in values if isinstance(v, float)]
    ints = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    assert [os.fspath(t) for t in texts] == [path]
    assert floats == [12.5]
    assert len(ints) == 1
    for value in values:
        assert not isinstance(value, (list, tuple, bytes, bytearray, memoryview, set, dict))
        assert type(value).__module__.split(".")[0] != "numpy"


def test_spec_addon_234_I4_the_helper_number_counts_up_with_every_start(env):
    env.start_aligner()
    _p, first = _load(env)
    os.kill(env.last_pid(), signal.SIGKILL)
    assert wait_for(lambda: state_of(aligner_module()._manager) == "absent", 10)
    _p, second = _load(env)

    number = lambda h: next(v for v in handle_fields(h).values() if isinstance(v, int) and not isinstance(v, bool))  # noqa: E731
    assert number(second) > number(first)


def test_spec_addon_234_I4_after_load_align_segment_and_align_span_the_server_has_no_whisperx(env):
    env.start_aligner()
    path, handle = _load(env, languages=("en",))
    aligner = aligner_module()

    with aligner.job_scope():
        assert _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, "hello world", "en")) is not None
        assert aligner.align_span(path, 1.0, 4.0, "hello world", "en")[0] == "aligned"

    assert "whisperx" not in sys.modules


def test_spec_addon_234_item3_load_waveform_prepares_each_given_language_after_the_load_in_order(env):
    env.start_aligner()

    _load(env, languages=("ja", "en"))

    assert [(r["op"], r["req"].get("language")) for r in env.requests()] == [
        ("load", None),
        ("prepare", "ja"),
        ("prepare", "en"),
    ]
    prepare = env.requests("prepare")[0]
    assert sorted(prepare["keys"]) == ["id", "language", "op"]


@pytest.mark.parametrize("given", [("jpn",), ("ja-JP",), ("JPN", "ja"), ("jpn", "ja-JP", "ja")])
def test_spec_addon_234_I24_two_languages_that_normalise_to_the_same_code_are_prepared_once_under_that_code(env, given):
    env.start_aligner()

    _load(env, languages=given)

    assert [r["req"]["language"] for r in env.requests("prepare")] == ["ja"]


def test_spec_addon_234_item3_without_languages_load_waveform_prepares_nothing(env):
    env.start_aligner()

    _load(env)

    assert env.requests("prepare") == []


@pytest.mark.parametrize("failure", [{"outcome": "unsupported"}, {"outcome": "load_failed"}, {"error": "no network"}])
def test_spec_addon_234_item3_a_prepare_that_fails_is_not_an_error_of_load_waveform(env, failure):
    env.start_aligner()
    env.directive(ops={"prepare": failure})

    _path, handle = _load(env, languages=("en",))

    assert handle is not None


@pytest.mark.parametrize("reply", [{"error": "cannot decode"}, {"outcome": "unreachable"}])
def test_spec_addon_234_item3_load_waveform_is_none_when_the_helper_reports_unreadable_audio(env, reply):
    env.start_aligner()
    env.directive(ops={"load": reply})

    _path, handle = _load(env)

    assert handle is None
    assert len(env.starts()) == 1


def test_spec_addon_234_item3_every_load_waveform_sends_a_load_so_the_helper_decodes_the_file_again(env):
    env.start_aligner()
    path = _media(env)

    _load(env, path)
    _load(env, path)

    assert len(env.requests("load")) == 2


@pytest.mark.parametrize(
    ("where", "directive"),
    [
        ("died_in_load", {"ops": {"load": {"die": 3}}}),
        ("killed_in_load", {"ops": {"load": {"die": "kill"}}}),
        ("died_in_prepare", {"ops": {"prepare": {"die": 3}}}),
        ("killed_in_prepare", {"ops": {"prepare": {"die": "kill"}}}),
    ],
)
def test_spec_addon_234_I10_load_waveform_raises_aligner_unavailable_when_the_helper_dies_in_its_load_or_prepare(env, where, directive):
    env.start_aligner()
    env.directive(**directive)

    with pytest.raises(unavailable_error()):
        _load(env, languages=("en",))


def test_spec_addon_234_I10_load_waveform_raises_aligner_unavailable_when_the_helper_cannot_start(env):
    env.start_aligner(command=["/nonexistent/interpreter", "-m", "x"])

    with pytest.raises(unavailable_error()):
        _load(env)

    assert env.starts() == []


def test_spec_addon_234_I10_load_waveform_raises_aligner_unavailable_when_the_server_is_shutting_down(env):
    manager = env.start_aligner()
    manager.shutdown()

    started = time.monotonic()
    with pytest.raises(unavailable_error()):
        _load(env)

    assert time.monotonic() - started < 8
    assert env.starts() == []


def test_spec_addon_234_I10_a_load_that_outlasts_its_300_second_deadline_kills_the_helper_and_raises_unavailable(env):
    env.start_aligner()
    env.directive(ops={"load": {"hang": True}})
    call = Call(_load, env)
    assert env.wait_request(1)
    pid = env.last_pid()

    advance_in_steps(env.clock, 290, step=30)
    time.sleep(0.4)
    assert not call.done, "the load deadline is 300 seconds"
    advance_in_steps(env.clock, 20, step=1, pause=0.1)

    assert call.finished(10)
    assert isinstance(call.error, unavailable_error())
    assert wait_for(lambda: is_reaped(pid), 10)


def test_spec_addon_234_I10_a_prepare_may_take_nine_hundred_seconds_before_the_helper_is_killed(env):
    env.start_aligner()
    env.directive(ops={"prepare": {"hang": True}})
    call = Call(_load, env, None, ("en",))
    assert env.wait_request(2)
    pid = env.last_pid()

    advance_in_steps(env.clock, 880, step=40)
    time.sleep(0.4)
    assert not call.done, "the prepare deadline is 900 seconds"
    advance_in_steps(env.clock, 30, step=1, pause=0.1)

    assert call.finished(10)
    assert isinstance(call.error, unavailable_error())
    assert wait_for(lambda: is_reaped(pid), 10)


# --- items 2, 6, 8, 9: the requests ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "sent", "chars"),
    [
        ("ja", "ja", True),
        ("jpn", "ja", True),
        ("JPN", "ja", True),
        ("ja-JP", "ja", True),
        ("zh", "zh", True),
        ("chi", "zh", True),
        ("ko", "ko", True),
        ("tha", "th", True),
        ("en", "en", False),
        ("eng", "en", False),
        ("en_US", "en", False),
        ("de", "de", False),
    ],
)
def test_spec_addon_234_I5_the_language_is_normalised_before_it_is_sent_and_only_cjk_languages_ask_for_characters(env, language, sent, chars):
    env.start_aligner()
    _path, handle = _load(env)
    aligner = aligner_module()

    _in_session(lambda: aligner.align_segment(handle, 0.0, 4.0, "some text", language))

    (request,) = _align_requests(env)
    assert request["req"]["language"] == sent
    assert request["req"]["chars"] is chars


def test_spec_addon_234_item6_an_align_segment_request_carries_the_documented_fields(env):
    env.start_aligner()
    path, handle = _load(env)
    aligner = aligner_module()

    _in_session(lambda: aligner.align_segment(handle, 2.0, 6.5, "hello there", "en"))

    (request,) = _align_requests(env)
    assert sorted(request["keys"]) == sorted(
        ["op", "id", "path", "span", "chunk_start", "chunk_end", "text", "language", "chars"]
    )
    req = request["req"]
    assert (req["path"], req["span"], req["chunk_start"], req["chunk_end"], req["text"]) == (path, None, 2.0, 6.5, "hello there")


def test_spec_addon_234_item6_align_span_prepares_the_language_then_aligns_with_a_span_and_the_window_zero_to_end_minus_start(env):
    env.start_aligner()
    path = _media(env)
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, 10.0, 14.0, "hello world", "en")

    assert outcome == "aligned" and units
    assert [r["op"] for r in env.requests()] == ["prepare", "align"], "no load: the helper decodes the span itself"
    req = env.requests("align")[0]["req"]
    assert (req["span"], req["chunk_start"], req["chunk_end"], req["path"]) == ([10.0, 14.0], 0.0, 4.0, path)


def test_spec_addon_234_item6_align_span_prepares_a_language_once_per_helper(env):
    env.start_aligner()
    path = _media(env)
    aligner = aligner_module()

    with aligner.job_scope():
        aligner.align_span(path, 0.0, 2.0, "one", "en")
        aligner.align_span(path, 2.0, 4.0, "two", "eng")
        aligner.align_span(path, 4.0, 6.0, "ichi", "ja")

    assert [r["req"]["language"] for r in env.requests("prepare")] == ["en", "ja"]
    assert len(_align_requests(env)) == 3


@pytest.mark.parametrize("prepare_reply", [{"outcome": "unsupported"}, {"outcome": "load_failed"}, {"error": "boom"}])
def test_spec_addon_234_I23_a_failed_prepare_is_the_outcome_of_align_span_without_an_align_and_is_not_recorded_as_prepared(env, prepare_reply):
    env.start_aligner()
    path = _media(env)
    aligner = aligner_module()
    expected = {"unsupported": "unsupported", "load_failed": "load_failed"}.get(prepare_reply.get("outcome"), "load_failed")
    env.directive(ops={"prepare": prepare_reply})

    with aligner.job_scope():
        first = aligner.align_span(path, 0.0, 2.0, "text", "en")
        second = aligner.align_span(path, 0.0, 2.0, "text", "en")

    assert first == (expected, None) and second == (expected, None)
    assert _align_requests(env) == []
    assert len(env.requests("prepare")) == 2, "a failed prepare is not recorded as prepared"


# --- items 8 and 9, I15, I23: nothing is sent ------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "text", "start", "end", "expected"),
    [
        ("", "some text", 0.0, 4.0, "unsupported"),
        ("   ", "some text", 0.0, 4.0, "unsupported"),
        ("en", "   ", 0.0, 4.0, "no_result"),
        ("en", "", 0.0, 4.0, "no_result"),
        ("en", "some text", 4.0, 4.0, "unreachable"),
        ("en", "some text", 5.0, 4.0, "unreachable"),
        ("", "   ", 5.0, 4.0, "unsupported"),
        ("en", "   ", 5.0, 4.0, "no_result"),
    ],
)
def test_spec_addon_234_I23_align_span_answers_unsupported_then_no_result_then_unreachable_without_a_request_or_a_helper(
    env, language, text, start, end, expected
):
    env.start_aligner()
    env.record_popen()
    path = _media(env)
    aligner = aligner_module()

    with aligner.job_scope():
        result = aligner.align_span(path, start, end, text, language)

    assert result == (expected, None)
    assert env.popen_calls == [] and env.starts() == [] and env.requests() == []


@pytest.mark.parametrize(("text", "start", "end"), [("   ", 0.0, 4.0), ("", 0.0, 4.0), ("hello", 4.0, 4.0), ("hello", 5.0, 4.0)])
def test_spec_addon_234_I15_align_segment_answers_none_without_a_request_for_a_blank_text_or_an_empty_window(env, text, start, end):
    env.start_aligner()
    _path, handle = _load(env)
    before = len(env.requests())
    aligner = aligner_module()

    result = _in_session(lambda: aligner.align_segment(handle, start, end, text, "en"))

    assert result is None
    assert len(env.requests()) == before


def test_spec_addon_234_item9_the_blank_text_check_comes_before_any_model_is_loaded(env):
    """Before the change a blank text for a language with no model answered ``unsupported``."""
    env.start_aligner()
    path = _media(env)
    env.directive(ops={"prepare": {"outcome": "unsupported"}})
    aligner = aligner_module()

    with aligner.job_scope():
        result = aligner.align_span(path, 0.0, 3.0, "   ", "xx")

    assert result == ("no_result", None)
    assert env.requests() == []


# --- the outcome table (I10) --------------------------------------------------------------------------------


@pytest.mark.parametrize("outcome", ["unsupported", "load_failed", "unreachable", "no_result"])
def test_spec_addon_234_I10_an_outcome_reply_is_the_outcome_of_align_span_and_none_for_align_segment(env, outcome):
    env.start_aligner()
    path, handle = _load(env)
    env.directive(ops={"align": {"outcome": outcome}})
    aligner = aligner_module()

    with aligner.job_scope():
        span = aligner.align_span(path, 0.0, 3.0, "hello", "en")
        segment = _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, "hello", "en"))

    assert span == (outcome, None)
    assert segment is None


def test_spec_addon_234_I10_an_error_reply_to_an_align_is_no_result(env):
    env.start_aligner()
    path = _media(env)
    env.directive(ops={"align": {"error": "whisperx raised"}})
    aligner = aligner_module()

    with aligner.job_scope():
        assert aligner.align_span(path, 0.0, 3.0, "hello", "en") == ("no_result", None)
        assert aligner.align_span(path, 0.0, 3.0, "hello", "en") == ("no_result", None)

    assert len(env.starts()) == 1, "an error does not stop the helper"


@pytest.mark.parametrize("how", [3, "kill"])
def test_spec_addon_234_I10_a_helper_that_dies_or_is_killed_in_an_align_is_load_failed(env, how):
    env.start_aligner()
    path = _media(env)
    env.directive(ops={"align": {"die": how}})
    aligner = aligner_module()

    with aligner.job_scope():
        result = aligner.align_span(path, 0.0, 3.0, "hello", "en")

    assert result == ("load_failed", None)


@pytest.mark.parametrize("how", [3, "kill"])
def test_spec_addon_234_I10_a_helper_that_dies_or_is_killed_in_a_prepare_is_load_failed(env, how):
    env.start_aligner()
    path = _media(env)
    env.directive(ops={"prepare": {"die": how}})
    aligner = aligner_module()

    with aligner.job_scope():
        result = aligner.align_span(path, 0.0, 3.0, "hello", "en")

    assert result == ("load_failed", None)


def test_spec_addon_234_I10_an_align_that_outlasts_its_120_second_deadline_is_load_failed_and_the_helper_is_discarded(env):
    env.start_aligner()
    path = _media(env)
    env.directive(ops={"align": {"hang": True}})
    aligner = aligner_module()

    def call():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "hello", "en")

    thread = Call(call)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    pid = env.last_pid()
    advance_in_steps(env.clock, 100, step=10)
    time.sleep(0.4)
    assert not thread.done, "the align deadline is 120 seconds"
    advance_in_steps(env.clock, 25, step=1, pause=0.1)

    assert thread.finished(10)
    assert thread.result == ("load_failed", None)
    assert wait_for(lambda: is_reaped(pid), 10)


@pytest.mark.parametrize(
    "setup",
    ["cannot_start", "die_before_loading", "die_before_ready", "backoff", "shutdown"],
)
def test_spec_addon_234_I10_align_span_is_unavailable_when_the_helper_cannot_start_is_in_backoff_or_the_server_is_shutting_down(env, setup):
    aligner = aligner_module()
    path = _media(env)
    if setup == "cannot_start":
        env.start_aligner(command=["/nonexistent/interpreter"])
    elif setup == "shutdown":
        env.start_aligner().shutdown()
    else:
        env.start_aligner()
        if setup == "backoff":
            env.directive(die_before_loading=3)
            for _ in range(3):
                with aligner.job_scope():
                    aligner.align_span(path, 0.0, 3.0, "hello", "en")
            starts = len(env.starts())
        else:
            env.directive(**{setup: 3})

    started = time.monotonic()
    with aligner.job_scope():
        result = aligner.align_span(path, 0.0, 3.0, "hello", "en")

    assert result == ("unavailable", None)
    assert time.monotonic() - started < 8
    if setup == "backoff":
        assert len(env.starts()) == starts, "no helper starts in the back-off"


def test_spec_addon_234_I10_a_request_killed_by_the_shutdown_is_unavailable_not_load_failed(env):
    manager = env.start_aligner()
    path = _media(env)
    env.directive(ops={"align": {"hang": True}})
    aligner = aligner_module()

    def call():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "hello", "en")

    thread = Call(call)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)

    manager.shutdown()

    assert thread.finished(12)
    assert thread.result == ("unavailable", None), "checked first: the shutdown, not a failed model"


def test_spec_addon_234_I9_each_call_returns_its_failure_value_at_once_during_the_five_minute_backoff_and_a_helper_starts_after_it(env):
    env.start_aligner()
    path = _media(env)
    env.directive(die_before_loading=3)
    aligner = aligner_module()
    for _ in range(3):
        with aligner.job_scope():
            aligner.align_span(path, 0.0, 3.0, "hello", "en")
    starts = len(env.starts())
    assert starts == 3

    with aligner.job_scope():
        with pytest.raises(unavailable_error()):
            aligner.load_waveform(path)
        assert aligner.align_span(path, 0.0, 3.0, "hello", "en") == ("unavailable", None)
    assert len(env.starts()) == starts

    env.directive()
    env.clock.advance(301)
    with aligner.job_scope():
        assert aligner.align_span(path, 0.0, 3.0, "hello", "en")[0] == "aligned"
    assert len(env.starts()) == starts + 1


# --- I5: the units from the reduced segments --------------------------------------------------------------


def _units(env, segments, *, language="en", window=(0.0, 20.0), text="some text"):
    env.start_aligner()
    _path, handle = _load(env)
    env.directive(ops={"align": {"segments": segments}})
    aligner = aligner_module()
    return _in_session(lambda: aligner.align_segment(handle, window[0], window[1], text, language))


def test_spec_addon_234_I5_every_sentence_of_a_word_level_result_is_kept_in_order(env):
    text = "We walked far. It rained all day. Then we went home."
    segments = [
        reduced(("We", 0.0, 0.4), ("walked", 0.4, 0.9), ("far.", 0.9, 1.5)),
        reduced(("It", 2.0, 2.3), ("rained", 2.3, 2.8), ("all", 2.8, 3.1), ("day.", 3.1, 3.6)),
        reduced(("Then", 4.0, 4.3), ("we", 4.3, 4.5), ("went", 4.5, 4.9), ("home.", 4.9, 5.5)),
    ]

    rows = _units(env, segments, text=text)

    assert rows is not None
    assert [r["text"] for r in rows] == text.split()
    assert triples(rows)[3] == ("It", 2.0, 2.3)
    assert triples(rows)[-1] == ("home.", 4.9, 5.5)
    assert set(rows[0]) == {"text", "timestamp_start", "timestamp_end"}


def test_spec_addon_234_I5_every_sentence_of_a_character_level_result_is_kept_in_order(env):
    segments = [
        reduced(("歩", 0.0, 0.2), ("い", 0.2, 0.4), ("た", 0.4, 0.6), ("。", 0.6, 0.7), key="char"),
        reduced(("雨", 1.0, 1.2), ("だ", 1.2, 1.4), ("。", 1.4, 1.5), key="char"),
    ]

    rows = _units(env, segments, language="ja", text="歩いた。雨だ。")

    assert [r["text"] for r in rows] == list("歩いた。雨だ。")


def test_spec_addon_234_I5_an_empty_first_sentence_still_yields_the_later_rows(env):
    segments = [
        [],
        reduced(("It", 2.0, 2.3), ("rained.", 2.3, 2.8)),
        [],
        reduced(("Then", 4.0, 4.3), ("home.", 4.3, 4.9)),
    ]

    rows = _units(env, segments, text="It rained. Then home.")

    assert [r["text"] for r in rows] == ["It", "rained.", "Then", "home."]


@pytest.mark.parametrize("segments", [[[], []], [[]], []], ids=["two-empty", "one-empty", "none"])
def test_spec_addon_234_I5_no_rows_in_any_sentence_yields_none(env, segments):
    assert _units(env, segments, text="It rained. Then home.") is None


def test_spec_addon_234_I5_rows_out_of_time_order_across_sentences_keep_segment_order(env):
    segments = [
        reduced(("late", 6.0, 6.5), ("first.", 6.5, 7.0)),
        reduced(("early", 2.0, 2.5), ("second.", 2.5, 3.0)),
    ]

    rows = _units(env, segments, window=(1.0, 10.0), text="late first. early second.")

    assert [r["text"] for r in rows] == ["late", "first.", "early", "second."]


def test_spec_addon_234_I5_rows_outside_the_window_are_dropped_from_every_sentence(env):
    segments = [
        reduced(("before", 0.2, 0.8), ("inside.", 1.2, 1.8)),
        reduced(("also", 3.0, 3.5), ("after.", 4.8, 5.4)),
    ]

    rows = _units(env, segments, window=(1.0, 5.0), text="before inside. also after.")

    assert [r["text"] for r in rows] == ["inside.", "also"]
    assert all(1.0 <= r["timestamp_start"] <= r["timestamp_end"] <= 5.0 for r in rows)


def test_spec_addon_234_I5_an_untimed_token_at_a_sentence_start_sits_in_the_gap_between_sentences(env):
    segments = [
        reduced(("we", 1.0, 1.5), ("walked.", 1.5, 2.0)),
        [{"word": "3"}, {"word": "km", "start": 4.0, "end": 4.5}],
    ]

    rows = _units(env, segments, window=(0.0, 10.0), text="we walked. 3 km")

    assert [r["text"] for r in rows] == ["we", "walked.", "3", "km"]
    assert 2.0 <= rows[2]["timestamp_start"] <= rows[2]["timestamp_end"] <= 4.0


def test_spec_addon_234_I5_units_that_leak_over_the_window_edges_are_dropped(env):
    segments = [[
        {"word": "hello", "start": 1.1, "end": 2.0},
        {"word": "world", "start": 2.0, "end": 3.0},
        {"word": "before", "start": 0.5, "end": 1.1},
        {"word": "after", "start": 4.9, "end": 5.2},
    ]]

    rows = _units(env, segments, window=(1.0, 5.0), text="hello world")

    assert [r["text"] for r in rows] == ["hello", "world"]


def test_spec_addon_234_I5_untimed_tokens_take_the_midpoint_of_their_timed_neighbours_or_the_window_edge(env):
    segments = [[
        {"char": "。"},
        {"char": "あ", "start": 1.0, "end": 1.5},
        {"char": "、"},
        {"char": "い", "start": 2.5, "end": 3.0},
        {"char": "。"},
    ]]

    rows = _units(env, segments, language="ja", window=(0.0, 4.0), text="。あ、い。")

    assert triples(rows) == [
        ("。", 0.5, 0.5),
        ("あ", 1.0, 1.5),
        ("、", 2.0, 2.0),
        ("い", 2.5, 3.0),
        ("。", 3.5, 3.5),
    ]


def test_spec_addon_234_I5_consecutive_untimed_tokens_share_the_same_midpoint_and_a_chunk_with_no_timed_token_is_none(env):
    all_untimed = [[{"char": "。"}, {"char": "、"}]]

    assert _units(env, all_untimed, language="ja", text="。、") is None


def test_spec_addon_234_I5_align_span_shifts_the_units_back_to_the_files_timeline(env):
    env.start_aligner()
    path = _media(env)
    env.directive(ops={"align": {"segments": [reduced(("hello", 0.5, 1.0), ("world", 1.0, 1.5))]}})
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, 10.0, 14.0, "hello world", "en")

    assert outcome == "aligned"
    assert triples(units) == [("hello", 10.5, 11.0), ("world", 11.0, 11.5)]


def test_spec_addon_234_I5_align_span_clamps_to_its_span_and_answers_no_result_without_units(env):
    env.start_aligner()
    path = _media(env)
    aligner = aligner_module()
    env.directive(ops={"align": {"segments": [reduced(("hello", 0.5, 1.0), ("late", 3.9, 4.0))]}})

    with aligner.job_scope():
        _o, units = aligner.align_span(path, 10.0, 14.0, "hello late", "en")
    assert all(10.0 <= u["timestamp_start"] <= u["timestamp_end"] <= 14.0 for u in units)

    env.directive(ops={"align": {"segments": [[]]}})
    with aligner.job_scope():
        assert aligner.align_span(path, 10.0, 14.0, "hello", "en") == ("no_result", None)


# --- I12: align_segment under a write session ---------------------------------------------------------------


def test_spec_addon_234_I12_align_segment_with_no_live_helper_returns_none_without_starting_one_or_sending_a_request(env):
    manager = env.start_aligner()
    aligner = aligner_module()
    _path, handle = _load(env)
    os.kill(env.last_pid(), signal.SIGKILL)
    assert wait_for(lambda: state_of(manager) == "absent", 10)
    env.record_popen()
    starts, requests = len(env.starts()), len(env.requests())

    result = _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, "hello", "en"))

    assert result is None
    assert env.popen_calls == [] and len(env.starts()) == starts and len(env.requests()) == requests
    assert state_of(manager) == "absent"


def test_spec_addon_234_I12_align_segment_for_a_path_the_helper_no_longer_holds_returns_none_without_a_request(env):
    env.start_aligner()
    aligner = aligner_module()
    path, handle = _load(env, _media(env, "held.mp4"))
    env.directive(ops={"load": {"error": "cannot decode"}})
    assert aligner.load_waveform(path) is None, "a failed load leaves the path out of the helper's set"
    before = len(env.requests())

    result = _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, "hello", "en"))

    assert result is None
    assert len(env.requests()) == before
    assert len(env.starts()) == 1


def test_spec_addon_234_I12_align_segment_never_decodes_a_file_it_only_sends_align(env):
    env.start_aligner()
    _path, handle = _load(env)
    aligner = aligner_module()

    for n in range(4):
        _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, f"chunk {n}", "en"))

    assert [r["op"] for r in env.requests()] == ["load", "align", "align", "align", "align"]


def test_spec_addon_234_I12_a_dead_helper_is_not_replaced_under_the_write_lock_and_the_next_load_starts_a_new_one(env):
    manager = env.start_aligner()
    path, handle = _load(env)
    aligner = aligner_module()
    os.kill(env.last_pid(), signal.SIGKILL)
    assert wait_for(lambda: state_of(manager) == "absent", 10)
    starts = len(env.starts())

    assert _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, "hello", "en")) is None
    assert len(env.starts()) == starts, "a helper was started under the write lock"

    assert aligner.is_loaded(handle) is False
    with aligner.job_scope():
        again = aligner.load_waveform(path)
    assert again is not None and len(env.starts()) == starts + 1 and aligner.is_loaded(again) is True


def test_spec_addon_234_I12_a_call_waits_at_most_ten_seconds_for_the_request_lock_and_is_logged_as_busy(env):
    env.start_aligner()
    path, handle = _load(env)
    aligner = aligner_module()
    env.directive(ops={"align": {"gate": True}})

    def blocker():
        with aligner.job_scope():
            return aligner.align_span(path, 0.0, 3.0, "other utterance", "en")

    held = Call(blocker)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    waiter = Call(lambda: _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, "hello", "en")))
    time.sleep(0.4)
    assert not waiter.done, "it waits for the lock"

    advance_in_steps(env.clock, 8, step=2, pause=0.1)
    time.sleep(0.3)
    assert not waiter.done, "ten seconds are not over yet"
    advance_in_steps(env.clock, 4, step=1, pause=0.15)

    assert waiter.finished(10)
    assert waiter.result is None
    assert len(env.requests("align")) == 1, "the skipped call sent nothing"
    assert env.records(LOGGED, "aligner busy"), [r.getMessage() for r in env.caplog.records]
    assert is_running(env.last_pid()), "the request of the other caller must not be killed"
    env.go(env.requests("align")[0]["n"])
    assert held.finished(10) and held.result[0] == "aligned"


def test_spec_addon_234_I12_once_the_budget_of_150_seconds_is_spent_every_further_call_returns_none_at_once(env):
    env.start_aligner()
    _path, handle = _load(env)
    aligner = aligner_module()

    with aligner.window_budget():
        first = aligner.align_segment(handle, 0.0, 3.0, "one two", "en")
        env.clock.advance(151)
        started = time.monotonic()
        second = aligner.align_segment(handle, 0.0, 3.0, "three four", "en")
        third = aligner.align_segment(handle, 0.0, 3.0, "five six", "en")
        elapsed = time.monotonic() - started

    assert first is not None and second is None and third is None
    assert elapsed < 1.0
    assert len(env.requests("align")) == 1
    assert env.records(LOGGED, "aligner busy"), "a skip for the budget is logged as aligner busy"


def test_spec_addon_234_I12_a_new_write_session_has_a_new_budget(env):
    env.start_aligner()
    _path, handle = _load(env)
    aligner = aligner_module()
    with aligner.window_budget():
        aligner.align_segment(handle, 0.0, 3.0, "one", "en")
        env.clock.advance(151)
        assert aligner.align_segment(handle, 0.0, 3.0, "two", "en") is None

    with aligner.window_budget():
        assert aligner.align_segment(handle, 0.0, 3.0, "three", "en") is not None


def test_spec_addon_234_I12_a_helper_that_answers_at_119_seconds_lets_a_window_of_ten_chunks_hold_the_write_lock_at_most_150_seconds(env):
    env.start_aligner()
    _path, handle = _load(env)
    aligner = aligner_module()
    env.directive(ops={"align": {"gate": True}})
    results: list = []
    started_at = env.clock()

    def window():
        with aligner.window_budget():
            for n in range(10):
                results.append(aligner.align_segment(handle, 0.0, 3.0, f"chunk {n}", "en"))

    thread = Call(window)
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)
    pid = env.last_pid()

    env.clock.advance(118)
    env.go(env.requests("align")[0]["n"])
    assert wait_for(lambda: len(env.requests("align")) == 2, 10), "the first answer at 118 s was not accepted"
    env.clock.advance(30)
    time.sleep(0.5)
    assert not thread.done, "the second request still has time: 150 - 118 = 32 seconds"
    for _ in range(20):
        if thread.done:
            break
        env.clock.advance(1)
        time.sleep(0.3)

    assert thread.finished(5), "the window kept holding the write lock"
    assert env.clock() - started_at <= 150 + 5
    assert results[0] is not None and results[1:] == [None] * 9
    assert len(env.requests("align")) == 2, "after the kill no further request is sent"
    assert wait_for(lambda: is_reaped(pid), 10)
    assert group_members(env.starts()[0]["pgid"]) == []
    assert env.records(LOGGED, "aligner busy") or env.records(LOGGED, "aligner gone")


# --- I19: is_loaded -------------------------------------------------------------------------------------


def _helper_number(handle) -> int:
    return next(v for v in handle_fields(handle).values() if isinstance(v, int) and not isinstance(v, bool))


def test_spec_addon_234_I19_is_loaded_is_true_for_an_idle_helper_that_holds_the_path(env):
    env.start_aligner()
    _path, handle = _load(env)
    before = len(env.requests())

    assert aligner_module().is_loaded(handle) is True
    assert len(env.requests()) == before, "is_loaded sends no request"


def test_spec_addon_234_I19_is_loaded_is_true_for_a_busy_helper_that_holds_the_path(env):
    env.start_aligner()
    path, handle = _load(env)
    aligner = aligner_module()
    env.directive(ops={"align": {"gate": True}})

    busy = Call(lambda: aligner.align_span(path, 0.0, 3.0, "hello", "en"))
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)

    result, elapsed = timed(aligner.is_loaded, handle)
    env.go(env.requests("align")[0]["n"])
    assert busy.finished(10)

    assert result is True
    assert elapsed < 0.1, "is_loaded took the state lock to wait for a request"


def test_spec_addon_234_I19_is_loaded_is_false_for_an_absent_helper(env):
    manager = env.start_aligner()
    _path, handle = _load(env)
    os.kill(env.last_pid(), signal.SIGKILL)
    assert wait_for(lambda: state_of(manager) == "absent", 10)

    assert aligner_module().is_loaded(handle) is False


def test_spec_addon_234_I19_is_loaded_is_false_for_a_closed_manager(env):
    manager = env.start_aligner()
    _path, handle = _load(env)

    manager.shutdown()

    assert aligner_module().is_loaded(handle) is False


def test_spec_addon_234_I19_is_loaded_is_false_while_the_helper_is_stopping_and_returns_at_once(env):
    manager = env.start_aligner()
    _path, handle = _load(env)
    aligner = aligner_module()
    env.directive(stop_delay=3)
    aligner.release_job()
    env.clock.advance(61)
    aligner.check_idle_unload()
    assert wait_for(lambda: state_of(manager) == "stopping", 10)

    result, elapsed = timed(aligner.is_loaded, handle)

    assert result is False and elapsed < 0.1


def test_spec_addon_234_I19_a_handle_of_an_earlier_helper_is_false_also_when_the_same_path_was_loaded_again_in_a_later_one(env):
    manager = env.start_aligner()
    path = _media(env)
    _p, old = _load(env, path)
    os.kill(env.last_pid(), signal.SIGKILL)
    assert wait_for(lambda: state_of(manager) == "absent", 10)
    _p, new = _load(env, path)
    aligner = aligner_module()

    assert aligner.is_loaded(new) is True
    assert aligner.is_loaded(old) is False
    assert _helper_number(new) != _helper_number(old)


def test_spec_addon_234_I19_release_empties_the_set_of_loaded_paths(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    with aligner.job_scope():
        handle = aligner.load_waveform(path)
        assert aligner.is_loaded(handle) is True

    assert aligner.is_loaded(handle) is False
    assert wait_for(lambda: len(env.releases()) == 1, 10)


def test_spec_addon_234_I19_a_failed_load_removes_the_path_from_the_set(env):
    env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    with aligner.job_scope():
        handle = aligner.load_waveform(path)
        env.directive(ops={"load": {"error": "cannot decode"}})
        assert aligner.load_waveform(path) is None

        assert aligner.is_loaded(handle) is False


def test_spec_addon_234_I19_a_timed_out_load_removes_the_path_and_discards_the_helper(env):
    manager = env.start_aligner()
    aligner = aligner_module()
    path = _media(env)
    with aligner.job_scope():
        handle = aligner.load_waveform(path)
        env.directive(ops={"load": {"hang": True}})
        call = Call(aligner.load_waveform, path)
        assert wait_for(lambda: len(env.requests("load")) == 2, 10)
        advance_in_steps(env.clock, 290, step=30)
        advance_in_steps(env.clock, 20, step=1, pause=0.1)
        assert call.finished(10)

        assert isinstance(call.error, unavailable_error())
        assert aligner.is_loaded(handle) is False
    assert state_of(manager) in ("absent", "stopping")


def test_spec_addon_234_I19_is_loaded_returns_within_100_ms_while_the_helper_is_starting(env):
    manager = env.start_aligner()
    path, handle = _load(env)
    aligner = aligner_module()
    os.kill(env.last_pid(), signal.SIGKILL)
    assert wait_for(lambda: state_of(manager) == "absent", 10)
    env.directive(start_sleep=3)
    starter = Call(lambda: aligner.load_waveform(path))
    assert wait_for(lambda: state_of(manager) == "starting", 10)

    result, elapsed = timed(aligner.is_loaded, handle)

    assert result is False and elapsed < 0.1
    starter.finished(15)


def test_spec_addon_234_I19_is_loaded_returns_within_100_ms_when_a_request_hangs(env):
    env.start_aligner()
    path, handle = _load(env)
    aligner = aligner_module()
    env.directive(ops={"align": {"hang": True}})
    Call(lambda: aligner.align_span(path, 0.0, 3.0, "hello", "en"))
    assert wait_for(lambda: len(env.requests("align")) == 1, 10)

    _result, elapsed = timed(aligner.is_loaded, handle)

    assert elapsed < 0.1


# --- items 11 and 12 of the spec text: the lifespan helpers ---------------------------------------------------


def test_spec_addon_234_item12_shutdown_closes_the_aligner_after_which_no_helper_starts_and_every_call_returns_its_failure_value(env):
    env.start_aligner()
    aligner = aligner_module()
    path, handle = _load(env)
    pid = env.last_pid()

    aligner.shutdown()
    started = time.monotonic()
    with aligner.job_scope():
        assert aligner.align_span(path, 0.0, 3.0, "hello", "en") == ("unavailable", None)
        with pytest.raises(unavailable_error()):
            aligner.load_waveform(path)
        assert _in_session(lambda: aligner.align_segment(handle, 0.0, 3.0, "hello", "en")) is None
    assert time.monotonic() - started < 8

    assert wait_for(lambda: is_reaped(pid), 10)
    assert len(env.starts()) == 1


def test_spec_addon_234_item12_reset_reopens_a_closed_aligner_so_a_helper_starts_again(env):
    aligner = aligner_module()
    env.start_aligner()
    aligner.shutdown()
    aligner.reset()
    env.record_popen(redirect="fake")
    env.use_default_manager()
    path = _media(env)

    with aligner.job_scope():
        assert aligner.align_span(path, 0.0, 3.0, "hello", "en")[0] == "aligned"

    assert len(env.starts()) == 1
