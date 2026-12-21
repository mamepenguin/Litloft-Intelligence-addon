"""Guards for what the first SPEC-ADDON-222 review found: a non-finite vector must not pass the
cosine gate, the idle tick must not wait for a load, and the two lists of SigLIP ids agree."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np

import app.encoders.probes as probes
import app.encoders.store as store
import app.workers.clip as clip


def test_spec_addon_222_i1_a_vector_that_is_not_finite_scores_below_the_gate():
    good = np.ones(8, dtype=np.float32)
    for bad in (np.full(8, np.nan, dtype=np.float32), np.full(8, np.inf, dtype=np.float32)):
        assert probes.cosine(good, bad) < probes.COSINE_THRESHOLD
        assert probes.cosine(bad, good) < probes.COSINE_THRESHOLD
    assert probes.lowest_cosine([good, good], [good, np.full(8, np.nan, dtype=np.float32)]) < probes.COSINE_THRESHOLD
    assert probes.cosine(good, good) >= 0.9999999


def test_spec_addon_222_item12_the_idle_tick_does_not_wait_for_the_image_encoder_lock(monkeypatch):
    monkeypatch.setattr(
        clip,
        "settings",
        SimpleNamespace(
            models=SimpleNamespace(clip="google/siglip2-base-patch16-256", onnx_encoders=True),
            memory=SimpleNamespace(clip_image_idle_unload=60),
        ),
    )
    monkeypatch.setattr(clip, "_onnx_image_session", object())
    monkeypatch.setattr(clip, "_onnx_image_calls", 0)
    monkeypatch.setattr(clip, "_onnx_image_last_used", time.monotonic() - 10_000)
    monkeypatch.setattr(clip, "_siglip_full_model", None)
    finished = threading.Event()

    def tick():
        clip.check_idle_unload()
        finished.set()

    with clip._clip_image_encoder_lock:
        worker = threading.Thread(target=tick, daemon=True)
        worker.start()
        assert finished.wait(2), "the idle tick waited for the lock a load holds"
        assert clip._onnx_image_session is not None
    worker.join(2)

    clip.check_idle_unload()
    assert clip._onnx_image_session is None


def test_spec_addon_222_the_runner_and_the_loaders_support_the_same_siglip_ids():
    in_clip = {name for name in clip._CLIP_DIMS if "siglip" in name}
    assert set(store.SIGLIP_MODEL_DIMS) == in_clip
