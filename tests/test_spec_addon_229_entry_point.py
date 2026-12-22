"""SPEC-ADDON-229 contract items 2, 4, 8 and invariants I2 (first half), I7 and I8 for what the
helper itself does: the real ``python -m app.helpers.blip`` entry point over the fake backend
``tests/blip_fake_backend.py`` (``--backend`` names the module that loads the model and makes a
caption). The child has no ``PYTHONUNBUFFERED``, so a line that is not flushed never arrives.

The interface the entry point is assumed to call on the backend is in
``tests/blip_fake_backend.py``: ``load(model_id, cache_dir)`` and
``caption(model, image, max_tokens, num_beams)`` with an RGB PIL image."""

from __future__ import annotations

import hashlib
import json
import time

import pytest

from tests.blip_helper_doubles import (
    MODEL,
    env,  # noqa: F401
    make_image,
    pillow_real,  # noqa: F401
    raw,  # noqa: F401
    wait_for,
)

PROTOCOL_EVENTS = {"loading", "ready", "caption", "error"}


def _fake_text(image, max_tokens=50, num_beams=1) -> str:
    digest = hashlib.sha1(image.tobytes()).hexdigest()
    return f"fake:{digest[:10]}:{image.size[0]}x{image.size[1]}:{max_tokens}:{num_beams}"


# --- start-up lines -----------------------------------------------------------------------------------------------


def test_spec_addon_229_item2_the_helper_says_loading_then_ready_and_nothing_else(env, raw):  # noqa: F811
    helper = raw()

    events = helper.wait_ready()

    assert events == [{"event": "loading"}, {"event": "ready"}]


def test_spec_addon_229_item2_loading_is_sent_when_the_imports_are_done_before_the_model_load_begins(env, raw):  # noqa: F811
    env.backend(load_sleep=2.0)
    helper = raw()

    first = helper.next_event()
    seen_loading_at = time.monotonic()
    second = helper.next_event()
    seen_ready_at = time.monotonic()

    assert first == {"event": "loading"}
    assert second == {"event": "ready"}
    assert seen_ready_at - seen_loading_at >= 1.5, "ready must wait for the model load, loading must not"


def test_spec_addon_229_item1_the_backend_gets_the_model_id_and_the_cache_directory_of_the_command(env, raw):  # noqa: F811
    helper = raw(model="org/some-blip")
    helper.wait_ready()

    (load,) = env.backend_events("load")

    assert load["model"] == "org/some-blip"
    assert load["cache_dir"] == str(env.cache)


def test_spec_addon_229_i7_a_model_that_cannot_load_never_reaches_ready_and_the_helper_exits(env, raw):  # noqa: F811
    env.backend(load_raise="the weights are corrupt")
    helper = raw()

    assert helper.exited(20), "a helper whose model cannot load must exit"

    assert helper.proc.returncode != 0
    assert all(b'"ready"' not in line for line in helper.seen)
    assert b"the weights are corrupt" in bytes(helper.stderr) or any(
        b"the weights are corrupt" in line for line in helper.seen
    ), "the reason is reported (standard error)"


# --- I2: pixels, mode and size, and the reply -----------------------------------------------------------------------------


@pytest.mark.parametrize("width,height", [(1, 1), (5, 3), (3, 5), (300, 200), (1200, 900)])
def test_spec_addon_229_i2_the_backend_receives_the_pixels_mode_and_size_of_the_request_unchanged(env, raw, width, height):  # noqa: F811
    helper = raw()
    helper.wait_ready()
    image = make_image(width, height, seed=width + height)

    helper.send_caption(41, image, max_tokens=33, num_beams=2)
    reply = helper.next_event(30)

    assert reply == {"event": "caption", "id": 41, "text": _fake_text(image, 33, 2)}
    (seen,) = env.backend_events("caption")
    assert seen["mode"] == "RGB"
    assert seen["size"] == [width, height]
    assert seen["sha1"] == hashlib.sha1(image.tobytes()).hexdigest()
    assert (seen["max_tokens"], seen["num_beams"]) == (33, 2)
    assert seen["model"] == MODEL


def test_spec_addon_229_item2_several_requests_in_a_row_are_each_answered_with_their_id(env, raw):  # noqa: F811
    helper = raw()
    helper.wait_ready()
    images = [make_image(4 + n, 3, seed=n) for n in range(4)]

    replies = []
    for n, image in enumerate(images):
        helper.send_caption(100 + n, image)
        replies.append(helper.next_event())

    assert replies == [{"event": "caption", "id": 100 + n, "text": _fake_text(i)} for n, i in enumerate(images)]


# --- item 2: errors ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["L", "RGBA", "rgb"])
def test_spec_addon_229_item2_a_mode_other_than_rgb_is_an_error_and_does_not_stop_the_helper(env, raw, mode):  # noqa: F811
    helper = raw()
    helper.wait_ready()
    image = make_image(4, 4, mode="RGBA" if mode == "RGBA" else "L" if mode == "L" else "RGB")

    helper.send_caption(7, image, mode=mode)
    reply = helper.next_event()

    assert reply["event"] == "error"
    assert reply["id"] == 7
    assert isinstance(reply["message"], str) and reply["message"]
    assert env.backend_events("caption") == [], "the backend must not see a picture the helper refused"

    good = make_image(4, 4, seed=5)
    helper.send_caption(8, good)
    assert helper.next_event() == {"event": "caption", "id": 8, "text": _fake_text(good)}
    assert helper.proc.poll() is None


def test_spec_addon_229_item2_a_backend_failure_is_an_error_line_with_the_message_and_the_helper_stays(env, raw):  # noqa: F811
    helper = raw()
    helper.wait_ready()
    env.backend(**{"raise": "generate blew up"})

    helper.send_caption(3, make_image())
    reply = helper.next_event()

    assert reply["event"] == "error" and reply["id"] == 3
    assert "generate blew up" in reply["message"]

    env.backend()
    good = make_image(seed=2)
    helper.send_caption(4, good)
    assert helper.next_event() == {"event": "caption", "id": 4, "text": _fake_text(good)}
    assert helper.proc.poll() is None


# --- I7: standard output carries only protocol lines -----------------------------------------------------------------------------


def _drain_until_caption(helper, request_id: int) -> list[bytes]:
    lines = []
    while True:
        line = helper.next_line(30)
        assert line is not None, "stdout closed before the reply"
        lines.append(line)
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("event") in ("caption", "error") and obj.get("id") == request_id:
            return lines


def _assert_only_protocol(lines: list[bytes]) -> None:
    for line in lines:
        obj = json.loads(line)
        assert isinstance(obj, dict) and obj.get("event") in PROTOCOL_EVENTS, f"not a protocol line: {line!r}"
        assert obj.get("text") != "FORGED"


def test_spec_addon_229_i7_a_library_that_prints_while_loading_cannot_put_a_line_on_standard_output(env, raw):  # noqa: F811
    env.backend(load_stdout=["Downloading weights", '{"event": "ready"}'])
    helper = raw()

    events = helper.wait_ready()

    assert events == [{"event": "loading"}, {"event": "ready"}]


def test_spec_addon_229_i7_a_library_that_prints_while_captioning_cannot_forge_or_corrupt_a_reply(env, raw):  # noqa: F811
    helper = raw()
    helper.wait_ready()
    env.backend(stdout=["progress 10%", "progress 100%"], forge=True)
    image = make_image(6, 6)

    helper.send_caption(12, image)
    lines = _drain_until_caption(helper, 12)

    _assert_only_protocol(lines)
    assert lines[-1] and b'"FORGED"' not in b"".join(lines)
    assert [json.loads(l) for l in lines] == [{"event": "caption", "id": 12, "text": _fake_text(image)}]


def test_spec_addon_229_i7_output_written_straight_to_file_descriptor_one_does_not_reach_standard_output(env, raw):  # noqa: F811
    env.backend(load_fd_stdout=["native library banner"])
    helper = raw()
    helper.wait_ready()
    env.backend(fd_stdout=["native library progress", '{"event": "caption", "id": 5, "text": "FORGED"}'])
    image = make_image(5, 5)

    helper.send_caption(5, image)
    lines = _drain_until_caption(helper, 5)

    _assert_only_protocol(lines)
    assert all(b"native library" not in l for l in helper.seen)
    assert json.loads(lines[-1]) == {"event": "caption", "id": 5, "text": _fake_text(image)}


# --- item 4: the helper sees stop and end-of-file while busy ---------------------------------------------------------------------


def test_spec_addon_229_item4_stop_while_idle_exits_the_helper(env, raw):  # noqa: F811
    helper = raw()
    helper.wait_ready()

    helper.send_stop()

    assert helper.exited(10)
    assert helper.proc.returncode == 0


def test_spec_addon_229_item4_end_of_file_while_idle_exits_the_helper(env, raw):  # noqa: F811
    helper = raw()
    helper.wait_ready()

    helper.close_stdin()

    assert helper.exited(10)


@pytest.mark.parametrize("how", ["stop", "eof"])
def test_spec_addon_229_item4_stop_or_end_of_file_is_seen_while_the_backend_is_busy(env, raw, how):  # noqa: F811
    helper = raw()
    helper.wait_ready()
    env.backend(hang=True)
    helper.send_caption(1, make_image())
    assert wait_for(lambda: env.backend_events("caption") != [], 15), "the request never reached the backend"

    if how == "stop":
        helper.send_stop()
    else:
        helper.close_stdin()

    assert helper.exited(10), "a busy helper did not leave on stop or end-of-file (its input thread must see it)"


def test_spec_addon_229_item4_a_busy_helper_whose_parent_is_gone_leaves_with_its_standard_input(env, raw):  # noqa: F811
    helper = raw()
    helper.wait_ready()
    env.backend(sleep=60)
    helper.send_caption(1, make_image(300, 300))
    assert wait_for(lambda: env.backend_events("caption") != [], 15)

    helper.proc.stdin.close()
    helper.proc.stdout.close()

    assert helper.exited(10)


# --- the manager over the real entry point --------------------------------------------------------------------------------------------


def test_spec_addon_229_i2_the_manager_over_the_real_entry_point_returns_the_backends_text(env):  # noqa: F811
    env.start_blip(command=env.entry_command(), clock=None)
    image = make_image(21, 13, seed=4)

    result = env.caption(image)

    assert result == _fake_text(image)
    (seen,) = env.backend_events("caption")
    assert seen["sha1"] == hashlib.sha1(image.tobytes()).hexdigest()
    assert seen["mode"] == "RGB" and seen["size"] == [21, 13]


def test_spec_addon_229_i7_the_manager_over_the_real_entry_point_ignores_what_a_library_prints(env):  # noqa: F811
    env.backend(load_stdout=["loading weights"], stdout=["tick"], forge=True, fd_stdout=["native tick"])
    env.start_blip(command=env.entry_command(), clock=None)
    image = make_image(8, 8, seed=6)

    assert env.caption(image) == _fake_text(image)


def test_spec_addon_229_i5_the_manager_over_the_real_entry_point_returns_none_for_an_error_and_keeps_the_helper(env):  # noqa: F811
    env.backend(**{"raise": "boom"})
    env.start_blip(command=env.entry_command(), clock=None)

    assert env.caption(make_image()) is None
    env.backend()
    image = make_image(seed=3)
    assert env.caption(image) == _fake_text(image)
    assert len({e["pid"] for e in env.backend_events("load")}) == 1, "an error must not restart the helper"
