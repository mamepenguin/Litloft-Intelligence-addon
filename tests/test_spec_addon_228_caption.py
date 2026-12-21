"""SPEC-ADDON-228: ``blip.generate_caption(image)`` keeps its signature and its result, now
answered by a helper process (a fake helper script under real subprocesses).

Covered here: item 1 (normal flow), item 2 (a caption that fails is ``None``), invariants I2
(first half), I5. I1 and the second half of I2 need the real ``torch`` and are measured in
R-5. The invariants of the helper contract are in ``test_spec_addon_229_*.py``.
"""

from __future__ import annotations

import tempfile

import pytest

from tests.blip_helper_doubles import (
    env,  # noqa: F401
    expected_text,
    is_running,
    make_image,
    pillow_real,  # noqa: F401
    wait_for,
)


# --- item 1: the normal flow ---------------------------------------------------------------------


def test_spec_addon_228_item1_the_caption_is_the_text_the_helper_replies_with(env):  # noqa: F811
    env.start_blip()
    image = make_image(7, 4)

    result = env.caption(image)

    assert result == expected_text(image)
    assert len(env.starts()) == 1


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("a red square", "a red square"),
        ("  a red square \n", "a red square"),
        ("\t\ntwo  words\n ", "two  words"),
    ],
)
def test_spec_addon_228_item1_5_the_text_is_stripped_as_before(env, reply, expected):  # noqa: F811
    env.start_blip()
    env.directive(text=reply)

    assert env.caption(make_image()) == expected


@pytest.mark.parametrize("reply", ["", " ", "\n", " \t\n "])
def test_spec_addon_228_i2_an_empty_text_is_none(env, reply):  # noqa: F811
    env.start_blip()
    env.directive(text=reply)

    assert env.caption(make_image()) is None
    assert len(env.requests()) == 1, "the request was made; its empty answer is the result"


@pytest.mark.parametrize(
    ("width", "height"),
    [(1, 1), (5, 3), (3, 5), (64, 64), (640, 480), (1500, 1200)],
)
def test_spec_addon_228_i2_the_helper_receives_pixels_mode_and_size_unchanged(env, width, height):  # noqa: F811
    env.start_blip()
    image = make_image(width, height, seed=width * 31 + height)

    result = env.caption(image)

    (request,) = env.requests()
    import hashlib

    assert (request["width"], request["height"], request["mode"]) == (width, height, "RGB")
    assert request["bytes"] == width * height * 3
    assert request["sha1"] == hashlib.sha1(image.tobytes()).hexdigest()
    assert result == expected_text(image)


def test_spec_addon_228_item1_4_the_generation_settings_reach_the_helper(env):  # noqa: F811
    env.settings(max_tokens=17, num_beams=3)
    env.start_blip()
    image = make_image()

    result = env.caption(image)

    (request,) = env.requests()
    assert (request["max_tokens"], request["num_beams"]) == (17, 3)
    assert result == expected_text(image, max_tokens=17, num_beams=3)


def test_spec_addon_228_item1_4_a_setting_changed_between_captions_applies_to_the_next_one(env):  # noqa: F811
    env.start_blip()
    first = env.caption(make_image(seed=1))
    env.settings(max_tokens=9, num_beams=2)

    second = env.caption(make_image(seed=2))

    assert first is not None and second is not None
    assert [(r["max_tokens"], r["num_beams"]) for r in env.requests()] == [(50, 1), (9, 2)]
    assert len(env.starts()) == 1


def test_spec_addon_228_item1_the_helper_is_started_by_the_first_caption_not_before(env):  # noqa: F811
    env.start_blip()
    assert env.starts() == []

    env.caption(make_image())
    env.caption(make_image(seed=2))

    assert len(env.starts()) == 1


def test_spec_addon_228_item4_no_scratch_file_is_written_the_pixels_go_through_the_pipe(env, tmp_path, monkeypatch):  # noqa: F811
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    env.start_blip()

    assert env.caption(make_image(900, 700)) is not None

    assert list(scratch.iterdir()) == []
    assert list(env.cache.iterdir()) == [], "the cache directory is not written by the manager"


# --- item 2 and I5: nothing starts when models.blip is empty --------------------------------------


def test_spec_addon_228_item1_2_with_models_blip_empty_no_helper_starts_and_the_caption_is_none(env):  # noqa: F811
    from app.workers import blip

    env.settings(model="")
    env.start_blip()
    env.record_popen()

    assert blip.generate_caption(make_image()) is None
    blip.check_idle_unload()
    blip.unload_model()

    assert env.popen_calls == []
    assert env.starts() == []


@pytest.mark.parametrize(("model", "enabled"), [("", False), ("Salesforce/blip-image-captioning-base", True), ("fake/m", True)])
def test_spec_addon_228_item7_is_enabled_keeps_its_meaning(env, model, enabled):  # noqa: F811
    from app.workers import blip

    env.settings(model=model)
    env.start_blip()

    assert bool(blip.is_enabled()) is enabled
    assert env.starts() == []


# --- I5: a caption that fails is None and raises nothing -----------------------------------------


@pytest.mark.parametrize(
    "directive",
    [
        {"die_before_loading": 3},
        {"die_before_ready": 3},
        {"die_before_loading": "kill"},
        {"die": "kill"},
        {"die": 5},
        {"error": "model exploded"},
        {"text": ""},
    ],
    ids=["exit-before-loading", "exit-before-ready", "killed-at-start", "killed-in-request", "exit-in-request", "error-reply", "empty-text"],
)
def test_spec_addon_228_i5_a_failed_caption_returns_none_and_raises_nothing(env, directive):  # noqa: F811
    env.start_blip()
    env.directive(**directive)

    result = env.caption(make_image())

    assert result is None


def test_spec_addon_228_i5_a_command_that_cannot_be_executed_returns_none_and_raises_nothing(env):  # noqa: F811
    env.start_blip(command=["/nonexistent/interpreter", "-m", "app.helpers.blip"])

    assert env.caption(make_image()) is None
    assert env.records(minimum=30), "the reason of a failed start is logged (warning or above)"


def test_spec_addon_228_item2_an_error_reply_is_logged_and_does_not_stop_the_helper(env):  # noqa: F811
    env.start_blip()
    env.directive(error="the model said no")

    assert env.caption(make_image()) is None
    pid = env.last_pid()
    assert is_running(pid), "an error does not stop the helper"
    assert any("the model said no" in r.getMessage() for r in env.records()), "the message is logged"

    env.directive()
    image = make_image(seed=9)
    assert env.caption(image) == expected_text(image)
    assert env.starts()[-1]["pid"] == pid and len(env.starts()) == 1, "the same helper serves the next request"


def test_spec_addon_228_i5_every_failed_caption_is_logged_with_the_helper_name_and_the_reason(env):  # noqa: F811
    env.start_blip()
    env.directive(die=42)

    assert env.caption(make_image()) is None

    logged = [r.getMessage() for r in env.records(minimum=30, needle="blip")]
    assert any("42" in m for m in logged), f"the exit code is in the log: {logged}"
    assert wait_for(lambda: not is_running(env.last_pid()))
