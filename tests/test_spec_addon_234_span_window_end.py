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
    assert end - start != round(end - start, 3), "the span is chosen so float subtraction is inexact"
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
