"""SPEC-ADDON-234 helper contract: what the helper itself does, over the real entry point
(``python -m app.helpers.align``) and ``tests/align_fake_backend.py``.

SPEC-ID: SPEC-ADDON-234

Invariants checked here: I14 (two models, least recently used out first; ``load`` always decodes
the file again and replaces its entry; ``align`` with a span decodes only the span, caches nothing;
``align`` without a span uses the loaded waveform), the helper side of I15 (a model-load exception
is ``load_failed``, WhisperX's ``ValueError`` is ``unsupported``, a span-decode exception is
``unreachable``, a ``whisperx.align`` exception is ``error``, the model first and the audio second),
I24 (``prepare`` downloads and loads into the helper's memory), the helper side of I6/I8 (standard
output carries only protocol lines; ``stop`` is honoured while busy), and the framing of item 7 of
the normal flow (WhisperX's segments reduced to one list each).

The backend interface is the one assumed in ``tests/align_fake_backend.py``.
"""

from __future__ import annotations

import os
import time

import pytest

from tests.align_helper_doubles import (  # noqa: F401
    bare_env,
    raw,
    ready,
    reopen_aligner,
    write_media,
)


@pytest.fixture()
def env(bare_env):
    """The entry point needs none of the server's new surface: only ``app.helpers.align`` itself."""
    return bare_env


def _media(env, name="a.mp4", seconds=12.5, version=1, unreadable=False) -> str:
    return write_media(env.media_dir / name, seconds=seconds, version=version, unreadable=unreadable)


def _count(env, event, **match) -> int:
    return len([e for e in env.backend_events(event) if all(e.get(k) == v for k, v in match.items())])


# --- start ------------------------------------------------------------------------------------


def test_spec_addon_234_helper_says_loading_then_ready_and_loads_no_model_at_start(env, raw):
    helper = raw()

    events = helper.wait_ready()

    assert [e["event"] for e in events] == ["loading", "ready"]
    assert env.backend_events("load_model") == [], "no model is loaded at start"


# --- stdout hygiene (I6, helper side) -----------------------------------------------------------


def test_spec_addon_234_I6_standard_output_carries_only_protocol_lines_even_when_the_backend_prints(env, ready):
    env.backend(
        load_stdout=["NOISE load"], load_fd_stdout=["NOISE load fd"], stdout=["NOISE align"], fd_stdout=["NOISE align fd"]
    )
    path = _media(env)

    assert ready.call("load", path=path)["event"] == "loaded"
    assert ready.call("prepare", language="en")["event"] == "prepared"
    reply = ready.call("align", path=path, span=None, chunk_start=0.0, chunk_end=4.0, text="hi there", language="en", chars=False)

    assert reply["event"] == "aligned"
    for line in ready.seen:
        assert b"NOISE" not in line, line
        assert "event" in __import__("json").loads(line)
    assert b"NOISE" in bytes(ready.stderr), "the noise is not lost, it goes to standard error"


# --- load ---------------------------------------------------------------------------------------


def test_spec_addon_234_load_replies_loaded_with_the_length_of_the_decoded_audio_in_seconds(env, ready):
    path = _media(env, seconds=12.5)

    reply = ready.call("load", path=path)

    assert reply["event"] == "loaded"
    assert reply["seconds"] == pytest.approx(12.5, abs=0.01)
    assert _count(env, "load_audio", path=path) == 1


def test_spec_addon_234_I15_a_load_of_audio_that_cannot_be_decoded_is_an_error_or_unreachable_and_the_helper_serves_on(env, ready):
    bad = _media(env, "bad.mp4", unreadable=True)
    good = _media(env, "good.mp4")

    reply = ready.call("load", path=bad)

    assert reply["event"] in ("error", "outcome")
    if reply["event"] == "outcome":
        assert reply["outcome"] == "unreachable"
    assert ready.call("load", path=good)["event"] == "loaded"
    assert ready.proc.poll() is None


def test_spec_addon_234_I14_load_always_decodes_the_file_again_so_a_file_replaced_at_the_same_path_is_never_aligned_against_the_old_samples(
    env, ready
):
    path = _media(env, seconds=10, version=1)
    request = dict(path=path, span=None, chunk_start=0.0, chunk_end=3.0, text="one two", language="en", chars=False)
    assert ready.call("load", path=path)["event"] == "loaded"
    ready.call("align", **request)
    _media(env, seconds=20, version=2)
    reloaded = ready.call("load", path=path)
    ready.call("align", **request)

    first, second = env.backend_events("align")
    assert (first["marker"], first["samples"]) == (1.0, 160000)
    assert (second["marker"], second["samples"]) == (2.0, 320000), "the old samples were used after the file was replaced"
    assert reloaded["seconds"] == pytest.approx(20.0, abs=0.01)
    assert _count(env, "load_audio", path=path) == 2


# --- align --------------------------------------------------------------------------------------


def test_spec_addon_234_I14_an_align_without_a_span_uses_the_waveform_loaded_for_its_path(env, ready):
    path = _media(env, seconds=8, version=3)
    ready.call("load", path=path)

    reply = ready.call(
        "align", path=path, span=None, chunk_start=2.0, chunk_end=6.0, text="hello world", language="en", chars=False
    )

    (call,) = env.backend_events("align")
    assert reply["event"] == "aligned"
    assert (call["marker"], call["samples"]) == (3.0, 128000)
    assert (call["chunk_start"], call["chunk_end"], call["text"], call["chars"]) == (2.0, 6.0, "hello world", False)
    assert call["language"] == "en"
    assert _count(env, "load_audio", path=path) == 1, "an align without a span decodes nothing"
    assert _count(env, "decode_span") == 0


def test_spec_addon_234_I14_an_align_for_a_path_the_helper_does_not_hold_answers_unreachable(env, ready):
    path = _media(env)

    reply = ready.call(
        "align", path=path, span=None, chunk_start=0.0, chunk_end=3.0, text="hello", language="en", chars=False
    )

    assert reply["event"] == "outcome" and reply["outcome"] == "unreachable"
    assert env.backend_events("align") == []


def test_spec_addon_234_I14_an_align_with_a_span_decodes_only_that_span_and_caches_nothing(env, ready):
    path = _media(env, seconds=30, version=4)
    request = dict(path=path, span=[3.0, 8.0], chunk_start=0.0, chunk_end=5.0, text="span text", language="en", chars=False)

    first = ready.call("align", **request)
    second = ready.call("align", **request)

    assert first["event"] == second["event"] == "aligned"
    spans = env.backend_events("decode_span")
    assert [(s["path"], s["start"], s["end"]) for s in spans] == [(path, 3.0, 8.0)] * 2, "decoded twice: nothing is cached"
    assert env.backend_events("load_audio") == [], "the whole file is not decoded for a span"
    for call in env.backend_events("align"):
        assert (call["chunk_start"], call["chunk_end"]) == (0.0, 5.0), "the window is 0 to end - start"
        assert (call["marker"], call["samples"]) == (-4.0, 80000)


def test_spec_addon_234_I14_a_span_align_leaves_the_loaded_waveform_of_the_path_alone(env, ready):
    path = _media(env, seconds=10, version=5)
    ready.call("load", path=path)
    ready.call("align", path=path, span=[1.0, 2.0], chunk_start=0.0, chunk_end=1.0, text="x", language="en", chars=False)
    ready.call("align", path=path, span=None, chunk_start=0.0, chunk_end=3.0, text="y z", language="en", chars=False)

    span_call, whole_call = env.backend_events("align")
    assert span_call["marker"] == -5.0
    assert whole_call["marker"] == 5.0 and whole_call["samples"] == 160000


def test_spec_addon_234_I14_a_span_align_leaves_no_temporary_file(env, ready, tmp_path):
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.gettempdir())
    before = {p.name for p in tmp.iterdir()}
    path = _media(env, seconds=10, version=1)

    reply = ready.call("align", path=path, span=[1.0, 4.0], chunk_start=0.0, chunk_end=3.0, text="a b", language="en", chars=False)

    assert reply["event"] == "aligned"
    created = {p.name for p in tmp.iterdir()} - before
    assert [n for n in created if n.endswith((".wav", ".tmp")) or "align" in n.lower()] == []


@pytest.mark.parametrize("chars", [False, True])
def test_spec_addon_234_item7_the_reply_carries_each_segment_reduced_to_one_list_of_words_or_characters(env, ready, chars):
    path = _media(env)
    ready.call("load", path=path)
    env.backend(
        segments=[
            {"text": "a. b.", "words": [{"word": "a.", "start": 0.0, "end": 0.5}], "chars": [{"char": "あ", "start": 0.0, "end": 0.5}]},
            {"text": "b.", "words": [{"word": "b.", "start": 1.0, "end": 1.5}], "chars": [{"char": "い", "start": 1.0, "end": 1.5}]},
        ]
    )

    reply = ready.call("align", path=path, span=None, chunk_start=0.0, chunk_end=3.0, text="a. b.", language="ja" if chars else "en", chars=chars)

    key, expected = ("char", ["あ", "い"]) if chars else ("word", ["a.", "b."])
    assert reply["event"] == "aligned"
    assert [[entry[key] for entry in segment] for segment in reply["segments"]] == [[expected[0]], [expected[1]]]
    assert reply["segments"][1][0]["start"] == 1.0 and reply["segments"][1][0]["end"] == 1.5
    other = "word" if chars else "char"
    assert all(other not in entry for segment in reply["segments"] for entry in segment)


def test_spec_addon_234_item7_the_segments_keep_their_order_and_an_empty_one_keeps_its_place(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    env.backend(
        segments=[
            {"words": []},
            {"words": [{"word": "later", "start": 2.0, "end": 2.5}]},
        ]
    )

    reply = ready.call("align", path=path, span=None, chunk_start=0.0, chunk_end=5.0, text="x. later", language="en", chars=False)

    assert reply["event"] == "aligned"
    assert reply["segments"][0] == []
    assert reply["segments"][1][0]["word"] == "later"


def test_spec_addon_234_item7_an_entry_without_times_has_its_token_and_no_times(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    env.backend(segments=[{"chars": [{"char": "。"}, {"char": "あ", "start": 0.5, "end": 0.9}]}])

    reply = ready.call("align", path=path, span=None, chunk_start=0.0, chunk_end=5.0, text="。あ", language="ja", chars=True)

    first, second = reply["segments"][0]
    assert first["char"] == "。" and first.get("start") is None and first.get("end") is None
    assert (second["char"], second["start"], second["end"]) == ("あ", 0.5, 0.9)


# --- the outcomes (I15, helper side) --------------------------------------------------------------


def _align_request(path, language="en", span=None, chunk=(0.0, 3.0)):
    return dict(path=path, span=span, chunk_start=chunk[0], chunk_end=chunk[1], text="some text", language=language, chars=False)


def test_spec_addon_234_I15_an_exception_while_loading_a_model_answers_load_failed(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    env.backend(load_raise="out of memory")

    reply = ready.call("align", **_align_request(path))

    assert reply["event"] == "outcome" and reply["outcome"] == "load_failed"


def test_spec_addon_234_I15_whisperxs_value_error_for_a_language_with_no_model_answers_unsupported(env, ready):
    path = _media(env)
    ready.call("load", path=path)

    reply = ready.call("align", **_align_request(path, language="xx"))

    assert reply["event"] == "outcome" and reply["outcome"] == "unsupported"


def test_spec_addon_234_I15_an_exception_while_decoding_the_span_answers_unreachable(env, ready):
    path = _media(env)
    env.backend(decode_raise="ffmpeg failed")

    reply = ready.call("align", **_align_request(path, span=[1.0, 3.0], chunk=(0.0, 2.0)))

    assert reply["event"] == "outcome" and reply["outcome"] == "unreachable"


def test_spec_addon_234_I15_an_exception_inside_the_alignment_answers_error_and_the_helper_serves_on(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    env.backend(align_raise="boom")

    reply = ready.call("align", **_align_request(path))

    assert reply["event"] == "error"
    assert "boom" in str(reply.get("message", "")) or reply.get("message")
    env.backend()
    assert ready.call("align", **_align_request(path))["event"] == "aligned"
    assert ready.proc.poll() is None


def test_spec_addon_234_I15_an_unsupported_language_and_an_unreadable_file_answer_unsupported_the_model_comes_first(env, ready):
    bad = _media(env, "bad.mp4", unreadable=True)

    reply = ready.call("align", **_align_request(bad, language="xx", span=[0.0, 2.0], chunk=(0.0, 2.0)))

    assert reply["event"] == "outcome" and reply["outcome"] == "unsupported"
    assert env.backend_events("decode_span") == [], "the audio is not touched when the model is missing"


def test_spec_addon_234_I15_a_failed_model_load_answers_load_failed_before_the_audio_is_read(env, ready):
    bad = _media(env, "bad.mp4", unreadable=True)
    env.backend(load_raise="network")

    reply = ready.call("align", **_align_request(bad, span=[0.0, 2.0], chunk=(0.0, 2.0)))

    assert reply["event"] == "outcome" and reply["outcome"] == "load_failed"
    assert env.backend_events("decode_span") == []


# --- prepare (I24, I14) -----------------------------------------------------------------------


def test_spec_addon_234_I24_prepare_loads_the_model_into_memory_so_a_later_align_loads_nothing(env, ready):
    path = _media(env)
    ready.call("load", path=path)

    assert ready.call("prepare", language="en")["event"] == "prepared"
    assert _count(env, "load_model", language="en") == 1
    assert ready.call("align", **_align_request(path))["event"] == "aligned"

    assert _count(env, "load_model", language="en") == 1, "the align loaded the model again"
    assert env.backend_events("load_model")[0]["cache_dir"] == str(env.cache)


def test_spec_addon_234_I24_a_prepared_model_takes_a_place_in_the_helpers_two(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    for language in ("ja", "en", "ko"):
        assert ready.call("prepare", language=language)["event"] == "prepared"

    ready.call("align", **_align_request(path, language="en"))
    ready.call("align", **_align_request(path, language="ko"))
    assert _count(env, "load_model") == 3, "the two most recent models are still in memory"
    ready.call("align", **_align_request(path, language="ja"))

    assert _count(env, "load_model", language="ja") == 2, "ja was the least recently used and was dropped"


def test_spec_addon_234_I15_a_prepare_for_a_language_with_no_model_answers_unsupported(env, ready):
    reply = ready.call("prepare", language="xx")

    assert reply["event"] == "outcome" and reply["outcome"] == "unsupported"


def test_spec_addon_234_I15_a_prepare_whose_model_cannot_be_loaded_is_load_failed_or_an_error_and_the_helper_serves_on(env, ready):
    env.backend(load_raise="no network")

    reply = ready.call("prepare", language="en")

    assert reply["event"] in ("outcome", "error")
    if reply["event"] == "outcome":
        assert reply["outcome"] == "load_failed"
    env.backend()
    assert ready.call("prepare", language="en")["event"] == "prepared"
    assert ready.proc.poll() is None


# --- the cache of two models (I14) ----------------------------------------------------------------


def test_spec_addon_234_I14_the_helper_keeps_two_models_least_recently_used_out_first(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    for language in ("ja", "en"):
        ready.call("align", **_align_request(path, language=language))
    ready.call("align", **_align_request(path, language="ja"))  # ja is now the most recent
    ready.call("align", **_align_request(path, language="ko"))  # en goes out
    assert _count(env, "load_model") == 3

    ready.call("align", **_align_request(path, language="ja"))
    ready.call("align", **_align_request(path, language="ko"))
    assert _count(env, "load_model") == 3, "ja and ko are in memory"
    ready.call("align", **_align_request(path, language="en"))

    assert _count(env, "load_model", language="en") == 2


def test_spec_addon_234_I14_a_model_that_is_in_memory_is_not_loaded_again(env, ready):
    path = _media(env)
    ready.call("load", path=path)

    for _ in range(3):
        ready.call("align", **_align_request(path, language="en"))

    assert _count(env, "load_model") == 1


# --- release, stop ------------------------------------------------------------------------------


def test_spec_addon_234_item10_release_drops_every_model_and_waveform_and_has_no_reply(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    ready.call("align", **_align_request(path, language="en"))

    ready.release()
    after_release = ready.call("align", **_align_request(path, language="en"))

    assert after_release["event"] == "outcome" and after_release["outcome"] == "unreachable", "the waveform survived release"
    ready.call("load", path=path)
    ready.call("align", **_align_request(path, language="en"))
    assert _count(env, "load_model", language="en") == 2, "the model survived release"
    ids = [__import__("json").loads(line).get("id") for line in ready.seen[2:]]
    assert None not in ids, "release produced a reply line"


def test_spec_addon_234_item10_release_keeps_the_helper_alive_and_serving(env, ready):
    ready.release()

    assert ready.call("prepare", language="en")["event"] == "prepared"
    assert ready.proc.poll() is None


def test_spec_addon_234_stop_ends_an_idle_helper_within_ten_seconds(env, ready):
    ready.send_stop()

    assert ready.exited(10)


def test_spec_addon_234_I8_stop_is_honoured_while_a_request_is_in_flight(env, ready):
    path = _media(env)
    ready.call("load", path=path)
    env.backend(hang=True)
    ready.send({"op": "align", "id": 99, **_align_request(path)})
    deadline = time.monotonic() + 10
    while not env.backend_events("align") and time.monotonic() < deadline:
        time.sleep(0.02)
    assert env.backend_events("align"), "the backend never received the request"

    ready.send_stop()

    assert ready.exited(10), "a busy helper must leave when told to stop"


def test_spec_addon_234_I8_the_helper_leaves_when_its_standard_input_closes(env, ready):
    ready.close_stdin()

    assert ready.exited(10)
