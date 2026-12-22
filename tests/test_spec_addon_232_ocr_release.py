"""SPEC-ADDON-232 I1, I5, I6, I7 and I9 for the OCR engine.

The engine is a plain object built by a replacement ``_create_engine``; only a weak reference to
it is kept here, so "the part is unreachable" is observable.

Every test ends on a release that must give exactly one collect and trim, so a test that
asserts "nothing was released" also fails when the release does not return the pages."""

from __future__ import annotations

import dataclasses
import importlib
import logging
import time
import weakref

import pytest

import app.config as config
from tests.spec_addon_232_doubles import (  # noqa: F401 - fixtures
    lock_is_free,
    release_stub,
    trace,
)

TIMEOUT = 60
STALE = 10_000
IDLE_LINE = "Releasing OCR engine (idle timeout)"


class _Engine:
    pass


class Ocr:
    def __init__(self, module, built):
        self.module = module
        self.built = built

    def load(self) -> weakref.ref:
        """Load the engine as a job would, and keep only a weak reference to it."""
        return weakref.ref(self.module._get_engine())

    def go_stale(self) -> None:
        self.module._last_used = time.monotonic() - STALE

    def probe(self) -> dict:
        return {
            "engine_dropped": self.module._engine is None,
            "lock_free": lock_is_free(self.module._lock),
        }


@pytest.fixture()
def ocr(monkeypatch) -> Ocr:
    module = importlib.import_module("app.workers.ocr")
    built: list[weakref.ref] = []

    def create(*_args, **_kwargs):
        engine = _Engine()
        built.append(weakref.ref(engine))
        return engine

    monkeypatch.setattr(module, "_create_engine", create)
    monkeypatch.setattr(module, "_engine", None)
    monkeypatch.setattr(module, "_engine_failed", False)
    monkeypatch.setattr(module, "_last_used", 0.0)
    set_timeout(monkeypatch, module, TIMEOUT)
    return Ocr(module, built)


def set_timeout(monkeypatch, module, seconds: int) -> None:
    memory = dataclasses.replace(config.settings.memory, ocr_idle_unload=seconds)
    settings = dataclasses.replace(config.settings, memory=memory)
    monkeypatch.setattr(config, "settings", settings)
    monkeypatch.setattr(module, "settings", settings)


def _lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name.startswith("app")]


# --- I1 ---------------------------------------------------------------------------------------------


def test_spec_addon_232_i1_the_idle_tick_runs_release_freed_memory_once_after_the_drop_with_the_lock_free(ocr, release_stub):  # noqa: F811
    ocr.load()
    ocr.go_stale()
    release_stub.probe = ocr.probe

    ocr.module.check_idle_unload()

    assert release_stub.events == [("release", {"engine_dropped": True, "lock_free": True})]


def test_spec_addon_232_i1_unload_engine_runs_release_freed_memory_once_after_the_drop_with_the_lock_free(ocr, release_stub):  # noqa: F811
    ocr.load()
    release_stub.probe = ocr.probe

    ocr.module.unload_engine()

    assert release_stub.events == [("release", {"engine_dropped": True, "lock_free": True})]


def test_spec_addon_232_i1_the_tick_collects_then_trims_after_the_engine_is_gone_and_its_lock_is_free(ocr, trace):  # noqa: F811
    ref = ocr.load()
    ocr.go_stale()
    trace.probe = ocr.probe

    ocr.module.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert trace.seen("gc") == [{"engine_dropped": True, "lock_free": True}]
    assert trace.seen("trim") == [{"engine_dropped": True, "lock_free": True}]
    assert ref() is None


def test_spec_addon_232_i1_unload_engine_collects_then_trims_after_the_engine_is_gone(ocr, trace):  # noqa: F811
    ref = ocr.load()
    trace.probe = ocr.probe

    ocr.module.unload_engine()

    assert trace.names == ["gc", "trim"]
    assert trace.seen("gc") == [{"engine_dropped": True, "lock_free": True}]
    assert ref() is None


# --- I6 ---------------------------------------------------------------------------------------------


def test_spec_addon_232_i6_after_a_release_the_engine_is_unreachable_the_failed_flag_is_unchanged_and_the_next_use_builds_again(ocr, trace):  # noqa: F811
    ref = ocr.load()
    ocr.go_stale()

    ocr.module.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert ref() is None
    assert ocr.module._engine is None
    assert ocr.module._engine_failed is False
    assert len(ocr.built) == 1

    again = ocr.module._get_engine()

    assert again is not None
    assert len(ocr.built) == 2
    assert ocr.module._engine is again
    assert trace.names == ["gc", "trim"], "building the engine again does not collect or trim"


def test_spec_addon_232_i6_a_released_engine_that_is_loaded_again_is_released_again_with_its_own_trim(ocr, trace):  # noqa: F811
    ocr.load()
    ocr.go_stale()
    ocr.module.check_idle_unload()
    ocr.load()
    ocr.go_stale()

    ocr.module.check_idle_unload()

    assert trace.names == ["gc", "trim", "gc", "trim"]


# --- I7 ---------------------------------------------------------------------------------------------


def test_spec_addon_232_i7_an_idle_release_logs_exactly_one_line_with_the_documented_text(ocr, trace, caplog):  # noqa: F811
    caplog.set_level(logging.INFO)
    ocr.load()
    ocr.go_stale()
    caplog.clear()

    ocr.module.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert _lines(caplog) == [IDLE_LINE]


def test_spec_addon_232_i7_an_explicit_unload_logs_nothing(ocr, trace, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    ocr.load()
    caplog.clear()

    ocr.module.unload_engine()

    assert trace.names == ["gc", "trim"]
    assert _lines(caplog) == []


# --- I5 ---------------------------------------------------------------------------------------------


def test_spec_addon_232_i5_nothing_loaded_releases_nothing_and_a_later_release_still_trims(ocr, trace):  # noqa: F811
    ocr.module.unload_engine()
    ocr.go_stale()
    ocr.module.check_idle_unload()
    assert trace.names == []
    assert ocr.module._engine is None

    ocr.load()
    ocr.module.unload_engine()
    assert trace.names == ["gc", "trim"]

    ocr.module.unload_engine()
    ocr.module.check_idle_unload()
    assert trace.names == ["gc", "trim"], "a part that is already released does not collect or trim again"


def test_spec_addon_232_i5_a_failed_engine_releases_nothing_and_stays_failed(ocr, trace):  # noqa: F811
    ocr.module._engine_failed = True
    ocr.go_stale()

    ocr.module.check_idle_unload()
    ocr.module.unload_engine()

    assert trace.names == []
    assert ocr.module._engine is None
    assert ocr.module._engine_failed is True

    ocr.module._engine_failed = False
    ocr.load()
    ocr.module.unload_engine()
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i5_a_timeout_of_zero_never_releases_on_the_tick(ocr, trace, monkeypatch):  # noqa: F811
    set_timeout(monkeypatch, ocr.module, 0)
    ocr.load()
    ocr.go_stale()

    ocr.module.check_idle_unload()

    assert trace.names == []
    assert ocr.module._engine is not None

    ocr.module.unload_engine()
    assert trace.names == ["gc", "trim"], "an explicit unload does not depend on the timeout"


def test_spec_addon_232_i5_an_engine_inside_its_idle_window_is_kept(ocr, trace):  # noqa: F811
    ocr.load()

    ocr.module.check_idle_unload()

    assert trace.names == []
    assert ocr.module._engine is not None

    ocr.go_stale()
    ocr.module.check_idle_unload()
    assert trace.names == ["gc", "trim"]


# --- I9 ---------------------------------------------------------------------------------------------


def test_spec_addon_232_i9_a_fetch_restarts_the_idle_clock(ocr, trace):  # noqa: F811
    ocr.load()
    ocr.go_stale()
    ocr.module._get_engine()

    ocr.module.check_idle_unload()

    assert trace.names == []
    assert ocr.module._engine is not None

    ocr.go_stale()
    ocr.module.check_idle_unload()
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i9_the_tick_releases_an_engine_a_job_still_holds_and_trims_nothing_later_for_it(ocr, trace):  # noqa: F811
    held = ocr.module._get_engine()
    ref = weakref.ref(held)
    ocr.go_stale()

    ocr.module.check_idle_unload()

    assert ocr.module._engine is None
    assert trace.names == ["gc", "trim"]
    assert ref() is held, "the job's own reference keeps the engine alive; nothing is returned for it"

    ocr.module.check_idle_unload()
    ocr.module.unload_engine()
    assert trace.names == ["gc", "trim"], "nothing trims later for that engine"

    del held
    assert ref() is None
    assert trace.names == ["gc", "trim"], "dropping the job's reference does not trigger a trim"


# --- failures ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("failing", ["gc_error", "trim_error", "both"])
def test_spec_addon_232_i4_a_collector_or_trim_that_raises_does_not_undo_the_release_or_fail_the_tick(ocr, trace, caplog, failing):  # noqa: F811
    caplog.set_level(logging.INFO)
    ocr.load()
    ocr.go_stale()
    caplog.clear()
    if failing in ("gc_error", "both"):
        trace.gc_error = RuntimeError("collector failed")
    if failing in ("trim_error", "both"):
        trace.trim_error = OSError("no glibc")

    ocr.module.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert ocr.module._engine is None
    assert _lines(caplog) == [IDLE_LINE]

    again = ocr.module._get_engine()
    assert again is not None
    assert len(ocr.built) == 2


def test_spec_addon_232_i4_an_explicit_unload_survives_a_collector_that_raises(ocr, trace):  # noqa: F811
    ocr.load()
    trace.gc_error = RuntimeError("collector failed")

    ocr.module.unload_engine()

    assert trace.names == ["gc", "trim"]
    assert ocr.module._engine is None
