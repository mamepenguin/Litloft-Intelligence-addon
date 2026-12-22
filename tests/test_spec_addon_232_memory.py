"""SPEC-ADDON-232 I4 (``app.utils.memory.release_freed_memory``) and I8 (the three releases that
already collect and trim keep doing so).

I8 guards behaviour that exists before this change, so those tests are expected to pass on the
previous commit and must keep passing."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import app.utils.memory as memory
from tests.spec_addon_232_doubles import trace  # noqa: F401 - fixture


# --- I4 ---------------------------------------------------------------------------------------------


def test_spec_addon_232_i4_release_freed_memory_collects_then_trims_once_each(trace):  # noqa: F811
    memory.release_freed_memory()

    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i4_every_call_collects_and_trims_again(trace):  # noqa: F811
    memory.release_freed_memory()
    memory.release_freed_memory()

    assert trace.names == ["gc", "trim", "gc", "trim"]


def test_spec_addon_232_i4_a_collector_that_raises_does_not_skip_the_trim(trace, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    trace.gc_error = RuntimeError("collector failed")

    memory.release_freed_memory()

    assert trace.names == ["gc", "trim"]
    assert caplog.records == []


def test_spec_addon_232_i4_a_trim_that_raises_is_swallowed_without_a_log_record(trace, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    trace.trim_error = OSError("no glibc")

    memory.release_freed_memory()

    assert trace.names == ["gc", "trim"]
    assert caplog.records == []


def test_spec_addon_232_i4_both_raising_is_swallowed_without_a_log_record(trace, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    trace.gc_error = RuntimeError("collector failed")
    trace.trim_error = OSError("no glibc")

    memory.release_freed_memory()

    assert trace.names == ["gc", "trim"]
    assert caplog.records == []


def test_spec_addon_232_i4_a_successful_call_logs_nothing(trace, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)

    memory.release_freed_memory()

    assert trace.names == ["gc", "trim"]
    assert caplog.records == []


# --- I8: the existing releases keep collecting and trimming ------------------------------------------


def test_spec_addon_232_i8_whisper_unload_model_collects_then_trims(trace, monkeypatch):  # noqa: F811
    from app.workers import whisper

    monkeypatch.setattr(whisper, "_model", object())
    monkeypatch.setattr(whisper, "_batched_pipeline", object())
    monkeypatch.setattr(whisper, "_loaded", True)

    whisper.unload_model()

    assert whisper._model is None
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i8_aligner_release_job_collects_then_trims_when_it_frees_models(trace):  # noqa: F811
    from app.workers import aligner

    aligner.release_all()
    aligner._align_models["ja"] = (MagicMock(), MagicMock())
    aligner.acquire_job()
    trace.events.clear()

    aligner.release_job()

    assert aligner._align_models == {}
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i8_haas_local_release_recognizer_collects_then_trims(trace, monkeypatch):  # noqa: F811
    from app.workers.transcription import haas_local

    monkeypatch.setattr(haas_local, "_recognizer", object())

    haas_local._release_recognizer()

    assert haas_local._recognizer is None
    assert trace.names == ["gc", "trim"]

