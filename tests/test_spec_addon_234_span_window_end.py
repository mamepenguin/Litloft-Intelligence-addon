"""SPEC-ADDON-234: ``align_span`` keeps a word that ends exactly at the window edge.

SPEC-ID: SPEC-ADDON-234

I5: the units ``align_span`` returns equal what aligning the whole file gives. The
helper rounds word times to milliseconds, so a last word whose end equals the rounded
window length is dropped when the window length is the raw float subtraction.
"""

from __future__ import annotations

import pytest

from tests.align_helper_doubles import (  # noqa: F401
    aligner_module,
    env,
    reopen_aligner,
    write_media,
)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (64.021, 76.86),
        (0.1, 0.3),
        (100.001, 105.002),
        (0.007, 0.411),
    ],
)
def test_spec_addon_234_I5_align_span_keeps_the_last_word_ending_at_an_inexact_window_edge(env, start, end):
    window = round(end - start, 6)
    half = round(window / 2, 3)
    words = [("hello", 0.0, half), ("world", half, round(window, 3))]
    overflow = ("overflow", round(window - 0.05, 3), window + 0.01)

    env.start_aligner()
    path = write_media(env.media_dir / "span.mp4")
    env.directive(
        ops={
            "align": {
                "segments": [
                    [{"word": w, "start": s, "end": e} for w, s, e in [*words, overflow]]
                ]
            }
        }
    )
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, start, end, "hello world overflow", "en")

    assert outcome == "aligned"
    assert units is not None
    assert [u["text"] for u in units] == [w for w, _s, _e in words]
    for unit, (_w, ws, we) in zip(units, words):
        assert round(unit["timestamp_start"], 3) == round(start + ws, 3)
        assert round(unit["timestamp_end"], 3) == round(start + we, 3)
        assert start <= unit["timestamp_start"] <= unit["timestamp_end"] <= end


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (2.0005, 5.188),
        (9.5704, 18.746),
        (24.8665, 27.626),
    ],
)
def test_spec_addon_234_I5_align_span_keeps_the_last_word_of_an_off_grid_span(env, start, end):
    window = round(end - start, 6)
    assert round(window, 3) > window, "the rounded last word end lands past the window"
    assert round(window, 3) - window <= 0.0005 + 1e-9
    half = round(window / 2, 3)
    words = [("hello", 0.0, half), ("world", half, round(window, 3))]
    overflow = ("overflow", round(window - 0.05, 3), window + 0.01)

    env.start_aligner()
    path = write_media(env.media_dir / "span.mp4")
    env.directive(
        ops={
            "align": {
                "segments": [
                    [{"word": w, "start": s, "end": e} for w, s, e in [*words, overflow]]
                ]
            }
        }
    )
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, start, end, "hello world overflow", "en")

    assert outcome == "aligned"
    assert units is not None
    assert [u["text"] for u in units] == [w for w, _s, _e in words]
    for unit, (_w, ws, we) in zip(units, words):
        assert round(unit["timestamp_start"], 3) == round(start + ws, 3)
        assert unit["timestamp_end"] == pytest.approx(min(start + we, end), abs=1e-6)
        assert start <= unit["timestamp_start"] <= unit["timestamp_end"] <= end


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (8.1725, 13.0),
        (2.0005, 5.188),
        (9.5704, 18.746),
        (1.3566, 1.8661),
        (1.4845, 7.942),
        (4.8664, 22.7539),
        (24.0845, 25.424),
    ],
)
def test_spec_addon_234_I5_align_span_keeps_every_word_of_an_off_grid_span(env, start, end):
    raw_window = float(end) - float(start)
    last_end = round(raw_window, 3)
    half = round(last_end / 2, 3)
    words = [("hello", 0.0, half), ("world", half, last_end)]
    overflow = ("overflow", round(last_end - 0.05, 3), last_end + 0.01)

    env.start_aligner()
    path = write_media(env.media_dir / "span.mp4")
    env.directive(
        ops={
            "align": {
                "segments": [
                    [{"word": w, "start": s, "end": e} for w, s, e in [*words, overflow]]
                ]
            }
        }
    )
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, start, end, "hello world overflow", "en")

    assert outcome == "aligned"
    assert units is not None
    assert [u["text"] for u in units] == [w for w, _s, _e in words]
    for unit, (_w, ws, we) in zip(units, words):
        assert round(unit["timestamp_start"], 3) == round(start + ws, 3)
        assert start <= unit["timestamp_start"] <= unit["timestamp_end"] <= end


def _load_whole_file(env, name="whole.mp4"):
    env.start_aligner()
    path = write_media(env.media_dir / name)
    aligner = aligner_module()
    aligner.acquire_job()
    handle = aligner.load_waveform(path)
    assert handle is not None
    return aligner, handle


def test_spec_addon_234_I5_align_segment_keeps_a_last_word_ending_past_the_chunk_end_and_clamps_it(env):
    aligner, handle = _load_whole_file(env)
    env.directive(
        ops={
            "align": {
                "segments": [
                    [
                        {"word": "hello", "start": 10.0, "end": 11.0},
                        {"word": "world", "start": 11.5, "end": 12.008},
                    ]
                ]
            }
        }
    )

    with aligner.window_budget():
        units = aligner.align_segment(handle, 10.0, 12.0075, "hello world", "en")

    assert units is not None
    assert [u["text"] for u in units] == ["hello", "world"]
    assert units[-1]["timestamp_end"] <= 12.0075
    assert 10.0 <= units[-1]["timestamp_start"] <= units[-1]["timestamp_end"] <= 12.0075


def test_spec_addon_234_I5_align_segment_keeps_a_word_starting_just_before_an_off_grid_chunk_start_and_clamps_it(env):
    aligner, handle = _load_whole_file(env)
    env.directive(
        ops={
            "align": {
                "segments": [
                    [
                        {"word": "before", "start": 2.0, "end": 2.5},
                        {"word": "after", "start": 2.5, "end": 3.0},
                    ]
                ]
            }
        }
    )

    with aligner.window_budget():
        units = aligner.align_segment(handle, 2.0004, 5.0, "before after", "en")

    assert units is not None
    assert [u["text"] for u in units] == ["before", "after"]
    assert units[0]["timestamp_start"] == 2.0004
    assert 2.0004 <= units[0]["timestamp_start"] <= units[0]["timestamp_end"] <= 5.0


def test_spec_addon_234_I5_an_untimed_trailing_token_of_a_span_stays_at_the_midpoint_of_its_neighbour_and_the_window_end(env):
    env.start_aligner()
    path = write_media(env.media_dir / "span.mp4")
    env.directive(
        ops={
            "align": {
                "segments": [[{"word": "hello", "start": 0.0, "end": 3.0}, {"word": "trail"}]]
            }
        }
    )
    aligner = aligner_module()

    with aligner.job_scope():
        outcome, units = aligner.align_span(path, 0.0, 4.0, "hello trail", "en")

    assert outcome == "aligned"
    assert units is not None
    assert units[-1]["text"] == "trail"
    assert units[-1]["timestamp_start"] == 3.5
    assert units[-1]["timestamp_end"] == 3.5


def test_spec_addon_234_I5_a_word_overflowing_by_ten_milliseconds_is_dropped_on_both_paths(env):
    env.start_aligner()
    path = write_media(env.media_dir / "span.mp4")
    env.directive(
        ops={
            "align": {
                "segments": [
                    [
                        {"word": "keep", "start": 0.0, "end": 1.5},
                        {"word": "overflow", "start": 3.0, "end": 4.01},
                    ]
                ]
            }
        }
    )
    aligner = aligner_module()
    with aligner.job_scope():
        outcome, span_units = aligner.align_span(path, 1.0, 5.0, "keep overflow", "en")

    assert outcome == "aligned"
    assert span_units is not None
    assert [u["text"] for u in span_units] == ["keep"]

    aligner2, handle = _load_whole_file(env, "whole.mp4")
    env.directive(
        ops={
            "align": {
                "segments": [
                    [
                        {"word": "keep", "start": 1.0, "end": 2.0},
                        {"word": "overflow", "start": 4.5, "end": 5.01},
                    ]
                ]
            }
        }
    )
    with aligner2.window_budget():
        segment_units = aligner2.align_segment(handle, 1.0, 5.0, "keep overflow", "en")

    assert segment_units is not None
    assert [u["text"] for u in segment_units] == ["keep"]
