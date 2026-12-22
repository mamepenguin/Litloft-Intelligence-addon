"""SPEC-ADDON-232 I2, I3, I5, I6, I7 and I9 for the image encoder: the ONNX vision session
(a real session path through the SigLIP doubles) and the torch SigLIP full model.

Every test ends on a release that must give a collect and a trim, so a test that asserts
"nothing was released" also fails when the release does not return the pages."""

from __future__ import annotations

import dataclasses
import logging
import time
import weakref
from types import SimpleNamespace

import pytest

import app.config as config
from tests.ocr_fixtures import pillow_real  # noqa: F401 - fixture
from tests.onnx_siglip_doubles import (
    _patch_settings,
    configure,
    image_call,
    ready_siglip,
    sig,  # noqa: F401 - fixture
    some_image,
    world,  # noqa: F401 - fixture
)
from tests.spec_addon_232_doubles import (  # noqa: F401 - fixtures
    held_elsewhere,
    lock_is_free,
    release_stub,
    trace,
)

STALE = 10_000
ONNX_LINE = "Releasing SigLIP vision session (idle timeout)"
TORCH_LINE = "Releasing SigLIP full model (idle timeout)"


def _clip():
    from app.workers import clip

    return clip


def _lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name.startswith("app")]


class _TorchModel:
    pass


# --- the ONNX session ---------------------------------------------------------------------------------


class Onnx:
    def __init__(self, w):
        self.w = w
        self.clip = _clip()

    def go_stale(self) -> None:
        self.w.monkeypatch.setattr(self.clip, "_onnx_image_last_used", time.monotonic() - STALE)

    def set_timeout(self, seconds: int) -> None:
        memory = dataclasses.replace(config.settings.memory, clip_image_idle_unload=seconds)
        settings = dataclasses.replace(config.settings, memory=memory)
        self.w.monkeypatch.setattr(config, "settings", settings)
        _patch_settings(self.w.monkeypatch, settings)

    def probe(self) -> dict:
        return {
            "session_dropped": self.clip._onnx_image_session is None,
            "encoder_lock_free": lock_is_free(self.clip._clip_image_encoder_lock),
            "clip_lock_free": lock_is_free(self.clip._lock),
        }

    def sessions_built(self) -> int:
        return self.w.ort.created_files().count("vision.onnx")


@pytest.fixture()
def onnx(pillow_real, sig):  # noqa: F811
    w = sig
    configure(w, idle=600)
    ready_siglip(w)
    path, _ = image_call(w, some_image(1))
    assert path == "onnx"
    assert _clip()._onnx_image_session is not None
    return Onnx(w)


def test_spec_addon_232_i2_the_idle_tick_runs_release_freed_memory_once_after_the_drop_with_the_locks_free(onnx, release_stub):  # noqa: F811
    onnx.go_stale()
    release_stub.probe = onnx.probe

    onnx.clip.check_idle_unload()

    assert release_stub.events == [
        ("release", {"session_dropped": True, "encoder_lock_free": True, "clip_lock_free": True})
    ]


def test_spec_addon_232_i2_the_tick_collects_then_trims_after_the_session_is_gone_and_unreachable(onnx, trace):  # noqa: F811
    ref = weakref.ref(onnx.clip._onnx_image_session)
    onnx.go_stale()
    trace.probe = onnx.probe

    onnx.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert trace.seen("gc") == [{"session_dropped": True, "encoder_lock_free": True, "clip_lock_free": True}]
    assert ref() is None


def test_spec_addon_232_i6_after_the_release_the_backend_state_is_unchanged_and_the_next_use_builds_the_session_again(onnx, trace):  # noqa: F811
    state_before = dict(onnx.clip._clip_image_encoder_state)
    assert onnx.sessions_built() == 1
    onnx.go_stale()

    onnx.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert onnx.clip._onnx_image_session is None
    assert onnx.clip._clip_image_encoder_state == state_before

    path, _ = image_call(onnx.w, some_image(2))

    assert path == "onnx"
    assert onnx.sessions_built() == 2
    assert onnx.clip._onnx_image_session is not None
    assert trace.names == ["gc", "trim"], "building the session again does not collect or trim"


def test_spec_addon_232_i7_an_idle_release_of_the_session_logs_exactly_one_line_with_the_documented_text(onnx, trace, caplog):  # noqa: F811
    caplog.set_level(logging.INFO)
    onnx.go_stale()
    caplog.clear()

    onnx.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert _lines(caplog) == [ONNX_LINE]


def test_spec_addon_232_i5_a_call_in_flight_blocks_the_release_and_the_collect(onnx, trace, monkeypatch):  # noqa: F811
    onnx.go_stale()
    monkeypatch.setattr(onnx.clip, "_onnx_image_calls", 1)

    onnx.clip.check_idle_unload()

    assert trace.names == []
    assert onnx.clip._onnx_image_session is not None

    monkeypatch.setattr(onnx.clip, "_onnx_image_calls", 0)
    onnx.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]
    assert onnx.clip._onnx_image_session is None


def test_spec_addon_232_i5_a_held_encoder_lock_blocks_the_release_and_the_collect(onnx, trace):  # noqa: F811
    onnx.go_stale()

    with held_elsewhere(onnx.clip._clip_image_encoder_lock):
        onnx.clip.check_idle_unload()

    assert trace.names == []
    assert onnx.clip._onnx_image_session is not None

    onnx.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]
    assert onnx.clip._onnx_image_session is None


def test_spec_addon_232_i5_a_timeout_of_zero_never_releases_the_session_on_the_tick(onnx, trace):  # noqa: F811
    onnx.set_timeout(0)
    onnx.go_stale()

    onnx.clip.check_idle_unload()

    assert trace.names == []
    assert onnx.clip._onnx_image_session is not None

    onnx.set_timeout(600)
    onnx.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i5_a_session_inside_its_idle_window_is_kept(onnx, trace):  # noqa: F811
    onnx.clip.check_idle_unload()

    assert trace.names == []
    assert onnx.clip._onnx_image_session is not None

    onnx.go_stale()
    onnx.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i5_a_tick_with_no_session_loaded_collects_nothing(onnx, trace):  # noqa: F811
    onnx.go_stale()
    onnx.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]

    onnx.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"], "a part that is already released does not collect or trim again"


def test_spec_addon_232_i9_the_session_is_released_whatever_the_torch_model_is_doing(onnx, trace, monkeypatch):  # noqa: F811
    torch_model = _TorchModel()
    monkeypatch.setattr(onnx.clip, "_siglip_full_model", torch_model)
    monkeypatch.setattr(onnx.clip, "_siglip_full_loaded", True)
    monkeypatch.setattr(onnx.clip, "_siglip_image_calls", 2)
    monkeypatch.setattr(onnx.clip, "_siglip_full_last_used", time.monotonic() - STALE)
    onnx.go_stale()

    onnx.clip.check_idle_unload()

    assert onnx.clip._onnx_image_session is None
    assert onnx.clip._siglip_full_model is torch_model, "its own call is in flight"
    assert trace.names == ["gc", "trim"]


@pytest.mark.parametrize("failing", ["gc_error", "trim_error", "both"])
def test_spec_addon_232_i4_a_collector_or_trim_that_raises_does_not_undo_the_session_release_or_fail_the_tick(onnx, trace, caplog, failing):  # noqa: F811
    caplog.set_level(logging.INFO)
    onnx.go_stale()
    caplog.clear()
    if failing in ("gc_error", "both"):
        trace.gc_error = RuntimeError("collector failed")
    if failing in ("trim_error", "both"):
        trace.trim_error = OSError("no glibc")

    onnx.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert onnx.clip._onnx_image_session is None
    assert _lines(caplog) == [ONNX_LINE]
    assert image_call(onnx.w, some_image(3))[0] == "onnx"


def test_spec_addon_232_i4_a_failing_collector_on_the_session_release_does_not_stop_the_torch_check_after_it(onnx, trace, monkeypatch):  # noqa: F811
    torch_model = _TorchModel()
    monkeypatch.setattr(onnx.clip, "_siglip_full_model", torch_model)
    monkeypatch.setattr(onnx.clip, "_siglip_full_loaded", True)
    monkeypatch.setattr(onnx.clip, "_siglip_image_calls", 0)
    monkeypatch.setattr(onnx.clip, "_siglip_full_last_used", time.monotonic() - STALE)
    onnx.go_stale()
    trace.gc_error = RuntimeError("collector failed")

    onnx.clip.check_idle_unload()

    assert onnx.clip._onnx_image_session is None
    assert onnx.clip._siglip_full_model is None
    assert trace.names == ["gc", "trim", "gc", "trim"]


def test_spec_addon_232_i2_i3_a_tick_that_finds_both_loaded_releases_both_with_one_collect_and_trim_per_release(onnx, trace, monkeypatch):  # noqa: F811
    monkeypatch.setattr(onnx.clip, "_siglip_full_model", _TorchModel())
    monkeypatch.setattr(onnx.clip, "_siglip_full_loaded", True)
    monkeypatch.setattr(onnx.clip, "_siglip_image_calls", 0)
    monkeypatch.setattr(onnx.clip, "_siglip_full_last_used", time.monotonic() - STALE)
    onnx.go_stale()
    trace.probe = lambda: {
        "session_dropped": onnx.clip._onnx_image_session is None,
        "model_dropped": onnx.clip._siglip_full_model is None,
    }

    onnx.clip.check_idle_unload()

    assert onnx.clip._onnx_image_session is None
    assert onnx.clip._siglip_full_model is None
    assert trace.names == ["gc", "trim", "gc", "trim"]
    assert trace.events[-1][1] == {"session_dropped": True, "model_dropped": True}


# --- the torch full model -------------------------------------------------------------------------------


class Torch:
    def __init__(self, monkeypatch, timeout: int = 600):
        self.mp = monkeypatch
        self.clip = _clip()
        self.model = _TorchModel()
        self.ref = weakref.ref(self.model)
        self.set_timeout(timeout)
        monkeypatch.setattr(self.clip, "_is_siglip_model", lambda _name: True)
        monkeypatch.setattr(self.clip, "_onnx_image_session", None)
        monkeypatch.setattr(self.clip, "_onnx_image_calls", 0)
        monkeypatch.setattr(self.clip, "_siglip_full_model", self.model)
        monkeypatch.setattr(self.clip, "_siglip_full_loaded", True)
        monkeypatch.setattr(self.clip, "_siglip_image_calls", 0)
        monkeypatch.setattr(self.clip, "_siglip_full_last_used", time.monotonic())
        del self.model

    def set_timeout(self, seconds: int) -> None:
        self.mp.setattr(
            self.clip,
            "settings",
            SimpleNamespace(
                models=SimpleNamespace(clip="google/siglip2-base-patch16-256", onnx_encoders=False),
                memory=SimpleNamespace(clip_image_idle_unload=seconds),
            ),
        )

    def go_stale(self) -> None:
        self.mp.setattr(self.clip, "_siglip_full_last_used", time.monotonic() - STALE)

    def probe(self) -> dict:
        return {
            "model_dropped": self.clip._siglip_full_model is None,
            "clip_lock_free": lock_is_free(self.clip._lock),
        }


@pytest.fixture()
def torch_model(monkeypatch) -> Torch:
    return Torch(monkeypatch)


def test_spec_addon_232_i3_the_idle_tick_runs_release_freed_memory_once_after_the_drop_with_the_lock_free(torch_model, release_stub):  # noqa: F811
    torch_model.go_stale()
    release_stub.probe = torch_model.probe

    torch_model.clip.check_idle_unload()

    assert release_stub.events == [("release", {"model_dropped": True, "clip_lock_free": True})]


def test_spec_addon_232_i3_unload_full_model_returning_true_runs_release_freed_memory_once_after_the_drop(torch_model, release_stub):  # noqa: F811
    release_stub.probe = torch_model.probe

    released = torch_model.clip.unload_full_model()

    assert released is True
    assert release_stub.events == [("release", {"model_dropped": True, "clip_lock_free": True})]


def test_spec_addon_232_i3_the_tick_collects_then_trims_after_the_model_is_gone_and_unreachable(torch_model, trace):  # noqa: F811
    torch_model.go_stale()
    trace.probe = torch_model.probe

    torch_model.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert trace.seen("gc") == [{"model_dropped": True, "clip_lock_free": True}]
    assert torch_model.ref() is None


def test_spec_addon_232_i3_unload_full_model_collects_then_trims_after_the_model_is_gone(torch_model, trace):  # noqa: F811
    trace.probe = torch_model.probe

    released = torch_model.clip.unload_full_model()

    assert released is True
    assert trace.names == ["gc", "trim"]
    assert trace.seen("gc") == [{"model_dropped": True, "clip_lock_free": True}]
    assert torch_model.ref() is None


def test_spec_addon_232_i5_unload_full_model_with_nothing_loaded_returns_false_and_collects_nothing(torch_model, trace):  # noqa: F811
    assert torch_model.clip.unload_full_model() is True
    assert trace.names == ["gc", "trim"]

    released = torch_model.clip.unload_full_model()

    assert not released
    assert trace.names == ["gc", "trim"], "a part that is already released does not collect or trim again"


def test_spec_addon_232_i5_a_torch_call_in_flight_blocks_the_release_and_the_collect(torch_model, trace, monkeypatch):  # noqa: F811
    torch_model.go_stale()
    monkeypatch.setattr(torch_model.clip, "_siglip_image_calls", 1)

    torch_model.clip.check_idle_unload()

    assert trace.names == []
    assert torch_model.clip._siglip_full_model is not None

    monkeypatch.setattr(torch_model.clip, "_siglip_image_calls", 0)
    torch_model.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]
    assert torch_model.clip._siglip_full_model is None


def test_spec_addon_232_i5_unload_full_model_with_a_call_in_flight_returns_false_and_keeps_the_model(torch_model, trace, monkeypatch):  # noqa: F811
    monkeypatch.setattr(torch_model.clip, "_siglip_image_calls", 1)

    assert torch_model.clip.unload_full_model() is False

    assert trace.names == []
    assert torch_model.clip._siglip_full_model is not None

    monkeypatch.setattr(torch_model.clip, "_siglip_image_calls", 0)
    assert torch_model.clip.unload_full_model() is True
    assert trace.names == ["gc", "trim"]
    assert torch_model.clip._siglip_full_model is None


def test_spec_addon_232_i9_a_held_encoder_lock_keeps_a_stale_torch_model_and_collects_nothing(torch_model, trace):  # noqa: F811
    torch_model.go_stale()

    with held_elsewhere(torch_model.clip._clip_image_encoder_lock):
        torch_model.clip.check_idle_unload()

    assert trace.names == []
    assert torch_model.clip._siglip_full_model is not None

    torch_model.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]
    assert torch_model.clip._siglip_full_model is None


def test_spec_addon_232_i5_a_timeout_of_zero_never_releases_the_torch_model_on_the_tick(torch_model, trace):  # noqa: F811
    torch_model.set_timeout(0)
    torch_model.go_stale()

    torch_model.clip.check_idle_unload()

    assert trace.names == []
    assert torch_model.clip._siglip_full_model is not None

    torch_model.set_timeout(600)
    torch_model.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i5_a_torch_model_inside_its_idle_window_is_kept(torch_model, trace):  # noqa: F811
    torch_model.clip.check_idle_unload()

    assert trace.names == []
    assert torch_model.clip._siglip_full_model is not None

    torch_model.go_stale()
    torch_model.clip.check_idle_unload()
    assert trace.names == ["gc", "trim"]


def test_spec_addon_232_i6_after_the_torch_release_the_backend_state_is_unchanged(torch_model, trace, monkeypatch):  # noqa: F811
    monkeypatch.setitem(torch_model.clip._clip_image_encoder_state, "google/siglip2-base-patch16-256", "torch")
    state_before = dict(torch_model.clip._clip_image_encoder_state)
    torch_model.go_stale()

    torch_model.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert torch_model.clip._siglip_full_model is None
    assert torch_model.clip._clip_image_encoder_state == state_before


def test_spec_addon_232_i7_an_idle_release_of_the_torch_model_logs_exactly_one_line_with_the_documented_text(torch_model, trace, caplog):  # noqa: F811
    caplog.set_level(logging.INFO)
    torch_model.go_stale()
    caplog.clear()

    torch_model.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert _lines(caplog) == [TORCH_LINE]


def test_spec_addon_232_i7_unload_full_model_logs_nothing(torch_model, trace, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    caplog.clear()

    torch_model.clip.unload_full_model()

    assert trace.names == ["gc", "trim"]
    assert _lines(caplog) == []


def test_spec_addon_232_i9_the_torch_model_is_released_whatever_the_onnx_call_count_is(torch_model, trace, monkeypatch):  # noqa: F811
    torch_model.go_stale()
    monkeypatch.setattr(torch_model.clip, "_onnx_image_calls", 3)

    torch_model.clip.check_idle_unload()

    assert torch_model.clip._siglip_full_model is None
    assert trace.names == ["gc", "trim"]


@pytest.mark.parametrize("failing", ["gc_error", "trim_error", "both"])
def test_spec_addon_232_i4_a_collector_or_trim_that_raises_does_not_undo_the_torch_release_or_fail_the_tick(torch_model, trace, caplog, failing):  # noqa: F811
    caplog.set_level(logging.INFO)
    torch_model.go_stale()
    caplog.clear()
    if failing in ("gc_error", "both"):
        trace.gc_error = RuntimeError("collector failed")
    if failing in ("trim_error", "both"):
        trace.trim_error = OSError("no glibc")

    torch_model.clip.check_idle_unload()

    assert trace.names == ["gc", "trim"]
    assert torch_model.clip._siglip_full_model is None
    assert _lines(caplog) == [TORCH_LINE]


def test_spec_addon_232_i4_unload_full_model_survives_a_trim_that_raises_and_still_returns_true(torch_model, trace):  # noqa: F811
    trace.trim_error = OSError("no glibc")

    released = torch_model.clip.unload_full_model()

    assert released is True
    assert trace.names == ["gc", "trim"]
    assert torch_model.clip._siglip_full_model is None
