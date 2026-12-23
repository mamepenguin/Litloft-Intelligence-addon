"""Tests for the :mod:`app.workers.aligner` wrapper state management.

These cover the acquire/release reference counter, the helper-backed
load_waveform and the post-processing of the helper's segments.
"""

from __future__ import annotations

from app.workers import aligner
from tests.align_helper_doubles import (  # noqa: F401
    aligner_module,
    env,
    handle_fields,
    raw,
    reopen_aligner,
    wait_for,
    write_media,
)


def test_release_job_frees_only_after_last_job(env):  # noqa: F811
    env.start_aligner()
    aligner = aligner_module()
    path = write_media(env.media_dir / "a.mp4")
    aligner.acquire_job()
    aligner.acquire_job()
    aligner.acquire_job()
    handle = aligner.load_waveform(path)
    assert aligner.is_loaded(handle)

    # First two releases: the helper still holds the file.
    aligner.release_job()
    assert aligner.is_loaded(handle)
    assert env.releases() == []
    aligner.release_job()
    assert aligner.is_loaded(handle)
    assert env.releases() == []

    # Last release: the helper is told to release.
    aligner.release_job()
    assert not aligner.is_loaded(handle)
    assert wait_for(lambda: len(env.releases()) == 1, 10)


def test_release_job_floors_counter_at_zero():
    aligner.release_all()
    # Unpaired release shouldn't go negative or crash.
    aligner.release_job()
    aligner.release_job()
    assert aligner._active_jobs == 0


def test_load_waveform_loads_every_call_and_returns_a_small_handle(env):  # noqa: F811
    env.start_aligner()
    aligner = aligner_module()
    path_a = write_media(env.media_dir / "a.mp4", seconds=11.0)
    path_b = write_media(env.media_dir / "b.mp4", seconds=12.0)
    aligner.acquire_job()

    h1 = aligner.load_waveform(path_a)
    h2 = aligner.load_waveform(path_a)
    h3 = aligner.load_waveform(path_b)

    assert len(env.requests("load")) == 3
    assert [handle_fields(h)["path"] for h in (h1, h2, h3)] == [
        path_a,
        path_a,
        path_b,
    ]
    assert all(isinstance(handle_fields(h)["seconds"], float) for h in (h1, h2, h3))
    assert all(len(handle_fields(h)) == 3 for h in (h1, h2, h3))


def test_load_waveform_returns_none_on_failure(env):  # noqa: F811
    env.start_aligner()
    aligner = aligner_module()
    aligner.acquire_job()
    env.directive(ops={"load": {"error": "decode failed"}})

    assert aligner.load_waveform(write_media(env.media_dir / "missing.mp4")) is None


def test_align_segment_returns_none_without_waveform():
    aligner.release_all()
    assert aligner.align_segment(
        waveform=None,
        chunk_start=0.0,
        chunk_end=1.0,
        text="hello",
        language="en",
    ) is None


def test_align_segment_returns_none_on_empty_text():
    aligner.release_all()
    assert aligner.align_segment(
        waveform=object(),
        chunk_start=0.0,
        chunk_end=1.0,
        text="   ",
        language="en",
    ) is None


def test_align_segment_returns_none_on_bad_range():
    aligner.release_all()
    assert aligner.align_segment(
        waveform=object(),
        chunk_start=5.0,
        chunk_end=5.0,
        text="hello",
        language="en",
    ) is None


def test_align_segment_clamps_units_outside_window(env):  # noqa: F811
    """WhisperX CTC can emit edge tokens slightly outside the segment
    window (rounding, padding frames). align_segment drops those so
    callers receive a window-bounded result by construction — no need
    for a second clamp in the refine worker.
    """
    env.start_aligner()
    aligner = aligner_module()
    path = write_media(env.media_dir / "a.mp4", seconds=8)
    handle = aligner.load_waveform(path)
    env.directive(
        ops={
            "align": {
                "segments": [[
                    # Two units inside [1.0, 5.0].
                    {"word": "hello", "start": 1.1, "end": 2.0},
                    {"word": "world", "start": 2.0, "end": 3.0},
                    # Leaks below the window.
                    {"word": "before", "start": 0.5, "end": 1.1},
                    # Leaks above the window.
                    {"word": "after", "start": 4.9, "end": 5.2},
                ]]
            }
        }
    )

    with aligner.window_budget():
        units = aligner.align_segment(
            waveform=handle,
            chunk_start=1.0,
            chunk_end=5.0,
            text="hello world",
            language="en",
        )
    assert units is not None
    texts = [u["text"] for u in units]
    assert texts == ["hello", "world"]
    for u in units:
        assert u["timestamp_start"] >= 1.0
        assert u["timestamp_end"] <= 5.0


def test_job_scope_releases_on_exception(env):  # noqa: F811
    """Context manager must release even when the body raises.

    Regression guard: an asyncio CancelledError or a DB commit error
    inside the refine loop used to risk pinning ~1 GB of model memory
    if the ``release_job()`` call in ``finally`` was missed.
    """
    env.start_aligner()
    aligner = aligner_module()
    path = write_media(env.media_dir / "a.mp4")

    class _Boom(RuntimeError):
        pass

    try:
        with aligner.job_scope():
            handle = aligner.load_waveform(path)
            assert aligner._active_jobs == 1
            raise _Boom("simulated failure inside scope")
    except _Boom:
        pass

    assert aligner._active_jobs == 0
    assert not aligner.is_loaded(handle)
    assert wait_for(lambda: len(env.releases()) == 1, 10)


def test_model_cache_evicts_lru_when_over_cap(env, raw):  # noqa: F811
    """The helper keeps two models and evicts the least-recently-used
    language. Prevents pathological language diversity from pinning
    unbounded memory (~1 GB per model).
    """
    helper = raw()
    helper.wait_ready()
    path = write_media(env.media_dir / "a.mp4", seconds=1)
    assert helper.call("load", path=path)["event"] == "loaded"

    def align(language: str) -> None:
        reply = helper.call(
            "align",
            path=path,
            span=None,
            chunk_start=0.0,
            chunk_end=1.0,
            text="x",
            language=language,
            chars=False,
        )
        assert reply["event"] == "aligned"

    def loads(language: str) -> int:
        return len([
            e for e in env.backend_events("load_model")
            if e.get("language") == language
        ])

    # Load cap + 1 distinct languages: the first-loaded (ja) is evicted.
    for language in ("ja", "en", "ko"):
        align(language)
    assert [loads(language) for language in ("ja", "en", "ko")] == [1, 1, 1]

    # Touching en marks it recent, so loading de evicts ko.
    align("en")
    align("de")
    assert [loads(language) for language in ("ja", "en", "ko", "de")] == [
        1, 1, 1, 1,
    ]

    # ko was the least-recently-used after the touch above and is reloaded.
    align("ko")
    assert loads("ko") == 2
    # ja was evicted by the first three loads and is reloaded too.
    align("ja")
    assert loads("ja") == 2

    # ja and ko are the two most recent and stay in memory.
    align("ko")
    align("ja")
    assert loads("ko") == 2 and loads("ja") == 2
