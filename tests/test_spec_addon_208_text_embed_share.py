"""SPEC-ADDON-208 item 1.1, I6 and the embedding failure case: concurrent
``embed_text_clip`` calls for one text run the model once and get the same array.

The SigLIP text path is taken with the encoder marked loaded and the model call
(``_embed_text_siglip``) replaced, so it can be held, counted and made to fail.
Every test embeds texts of its own, so the LRU cache never carries a vector
between tests.
"""

from __future__ import annotations

import hashlib
import threading
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

import app.workers.clip as clip
from tests.frame_knn_gate import Call, arrive, hold_here

DIM = 16


def _vector(text: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


class Model:
    def __init__(self):
        self._lock = threading.Lock()
        self.calls: list[str] = []
        self._entered: dict[str, threading.Event] = {}
        self._release: dict[str, threading.Event] = {}
        self._fail: set[str] = set()

    def hold(self, text: str, *, fail: bool = False) -> None:
        self._entered[text] = threading.Event()
        self._release[text] = threading.Event()
        if fail:
            self._fail.add(text)

    def entered(self, text: str) -> None:
        assert self._entered[text].wait(10), f"the model never ran for {text!r}"

    def release(self, text: str) -> None:
        self._release[text].set()

    def ran(self, text: str) -> int:
        with self._lock:
            return self.calls.count(text)

    def close(self) -> None:
        for released in self._release.values():
            released.set()

    def __call__(self, text, *_args, **_kwargs):
        with self._lock:
            self.calls.append(text)
            first = self.calls.count(text) == 1
        if first and text in self._entered:
            self._entered[text].set()
            hold_here(self._release[text])
            if text in self._fail:
                raise RuntimeError("model failed (injected)")
        return _vector(text)


@pytest.fixture()
def model(monkeypatch):
    m = Model()
    monkeypatch.setattr(clip, "_is_siglip_model", lambda _name: True)
    monkeypatch.setattr(clip, "settings", SimpleNamespace(
        models=SimpleNamespace(clip="google/siglip2-base-patch16-256"),
        memory=SimpleNamespace(clip_image_idle_unload=600),
    ))
    monkeypatch.setattr(clip, "_siglip_text_model", object())
    monkeypatch.setattr(clip, "_siglip_text_loaded", True)
    monkeypatch.setattr(clip, "_embed_text_siglip", m)
    try:
        yield m
    finally:
        m.close()


def _text() -> str:
    return f"query {uuid.uuid4().hex}"


def _embed(text: str) -> Call:
    return Call(lambda: clip.embed_text_clip(text))


def _computing(model, text, *, fail=False) -> Call:
    model.hold(text, fail=fail)
    first = _embed(text)
    first.start()
    model.entered(text)
    return first


def _waiting(model, text) -> Call:
    waiter = _embed(text)
    arrive(waiter, lambda: model.ran(text))
    assert waiter.is_alive(), "a call for a text being embedded returned before it finished"
    assert model.ran(text) == 1, "a call for a text being embedded ran the model again"
    return waiter


def test_spec_addon_208_i6_concurrent_calls_for_one_text_run_the_model_once_and_get_identical_read_only_arrays(
    model,
):
    text = _text()

    first = _computing(model, text)
    second = _waiting(model, text)
    model.release(text)

    a = first.outcome()
    b = second.outcome()
    assert a.tobytes() == b.tobytes()
    assert not a.flags.writeable
    assert not b.flags.writeable
    assert model.ran(text) == 1

    later = clip.embed_text_clip(text)
    assert later.tobytes() == a.tobytes()
    assert model.ran(text) == 1


def test_spec_addon_208_i6_a_call_for_another_text_does_not_wait_for_an_embedding_in_progress(
    model,
):
    text, other = _text(), _text()

    first = _computing(model, text)
    second = _waiting(model, text)
    unrelated = _embed(other)
    arrive(unrelated, lambda: model.ran(other))
    unrelated.outcome()
    assert model.ran(other) == 1
    assert first.is_alive()
    model.release(text)

    assert first.outcome().tobytes() == second.outcome().tobytes()
    assert model.ran(text) == 1


def test_spec_addon_208_item_2_a_failed_embedding_reaches_its_caller_and_each_waiter_computes_its_own(
    model,
):
    text = _text()

    first = _computing(model, text, fail=True)
    second = _waiting(model, text)
    model.release(text)

    with pytest.raises(Exception, match="injected"):
        first.outcome()
    got = second.outcome()
    assert isinstance(got, np.ndarray) and got.shape == (DIM,)
    assert model.ran(text) == 2

    assert clip.embed_text_clip(text).tobytes() == got.tobytes()
    assert model.ran(text) == 2
