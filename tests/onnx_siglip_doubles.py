"""Doubles and a world for the SPEC-ADDON-222 tests (SigLIP 2 on ONNX Runtime).

Built on ``tests.onnx_encoder_doubles`` without changing what it gives the 221 tests.
The spec fixes file names, ``meta.json`` keys, the part names of the build child and the
public functions of ``app.workers.clip``; it does not fix the names of ONNX inputs, so the
fake sessions here are told what they are by the file they were created from
(``text_body.onnx``, ``vision.onnx``) and pick their arrays out of the feed by rank:

* the text body session takes the looked-up token vectors, a float array of shape
  ``(rows, 64, TABLE_WIDTH)``, and returns ``(rows, dim)``;
* the vision session takes the preprocessed picture, a float array of shape
  ``(1, 3, IMAGE_SIZE, IMAGE_SIZE)``, and returns ``(1, dim)``.

Rows 0 and 1 of the fake token table are zero, so whichever of the two ids the encoder pads
with contributes nothing, and every other id is a distinct random row.

``transformers`` is replaced by a recorder: every ``X.from_pretrained(...)`` is logged and
returns a ``MagicMock``. A call is on the torch path when it made such a load (or finds the
torch model already in the module global), and on the ONNX path when a fake session ran.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import functools
import gc
import importlib
import json
import os
import pkgutil
import platform
import sys
import threading
import types
import weakref
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.onnx_encoder_doubles import (
    GIB,
    SNAPSHOT,
    UNSUPPORTED_CLIP,
    VOCAB,
    FakeOrt,
    FakeTokenizers,
    _snapshot_module,
    _use_fresh_import_values,
    child_writes_outcome,
    dir_name,
    served,  # noqa: F401
    world,  # noqa: F401
)

SIG = "llm-jp/waon-siglip2-base-patch16-256"
SIG_B = "google/siglip2-base-patch16-256"
UNLISTED_SIGLIP = "google/siglip2-so400m-patch14-384"
TEXT_OFF = "sentence-transformers/all-MiniLM-L6-v2"
OPEN_CLIP = UNSUPPORTED_CLIP

TABLE_WIDTH = 16
MAX_LENGTH = 64
IMAGE_SIZE = 64
RESAMPLE = 2
MEAN = (0.5, 0.4, 0.3)
STD = (0.5, 0.25, 0.2)
SIGLIP_FILES = ("text_body.onnx", "tokens.npy", "vision.onnx", "tokenizer.json")
SIGLIP_DIR_LISTING = ["meta.json", "text_body.onnx", "tokenizer.json", "tokens.npy", "vision.onnx"]
TEXT_PART = "siglip-text"
VISION_PART = "siglip-vision"
CLIP_GATE_MEMORY = int(3.5 * GIB)


def clip_dim(model: str = SIG) -> int:
    from app.workers import clip

    return clip._CLIP_DIMS[model]


# --------------------------------------------------------------------------------------
# The numeric model the fakes share, and independent references built from it.
# --------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _table() -> np.ndarray:
    table = np.random.default_rng(11).standard_normal((VOCAB, TABLE_WIDTH)).astype(np.float32)
    table[:2] = 0.0
    return table


def token_table() -> np.ndarray:
    return _table().copy()


@functools.lru_cache(maxsize=4)
def _projection(kind: str, dim: int) -> np.ndarray:
    rows = TABLE_WIDTH if kind == "text" else 48
    seed = 21 if kind == "text" else 22
    return np.random.default_rng(seed).standard_normal((rows, dim)).astype(np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return (v / np.linalg.norm(v)).astype(np.float32)


def body_features(embedded: np.ndarray, dim: int) -> np.ndarray:
    """What the fake text body session returns for ``(rows, 64, TABLE_WIDTH)``."""
    weights = 1.0 / (np.arange(embedded.shape[1], dtype=np.float32) + 1.0)
    pooled = (embedded * weights[None, :, None]).sum(1)
    return (pooled @ _projection("text", dim)).astype(np.float32)


def text_reference_from_ids(ids: list[int], dim: int) -> np.ndarray:
    """The vector one query must come out as, given the ids the tokenizer returned for it."""
    row = np.zeros(MAX_LENGTH, dtype=np.int64)
    row[: len(ids[:MAX_LENGTH])] = ids[:MAX_LENGTH]
    return _unit(body_features(_table()[row][None], dim)[0])


def avg_pool_4(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, 4, h // 4, 4, w // 4).mean((3, 5)).reshape(n, c * 16)


def vision_features(x: np.ndarray, dim: int) -> np.ndarray:
    """What the fake vision session returns for ``(1, 3, S, S)``."""
    return (avg_pool_4(x.astype(np.float32)) @ _projection("vision", dim)).astype(np.float32)


def preprocess(image, *, size=IMAGE_SIZE, resample=RESAMPLE, mean=MEAN, std=STD) -> np.ndarray:
    """RGB, resize to ``size`` with ``resample``, scale to 0..1, normalise, channels first."""
    rgb = image.convert("RGB").resize((size, size), resample)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


def image_reference(image, dim: int, **kw) -> np.ndarray:
    return _unit(vision_features(preprocess(image, **kw), dim)[0])


PROBE_NAMES = (
    "rgb 640x360", "rgba half transparent", "palette", "grayscale", "cmyk", "8x8", "2000x50", "256x256",
)


def probe_images() -> dict:
    """The eight picture probes of the spec: random content from the seed 20261220."""
    from PIL import Image

    rng = np.random.default_rng(20261220)

    def noise(*shape):
        return rng.integers(0, 256, shape, dtype=np.uint8)

    gradient = np.linspace(0, 255, 640, dtype=np.float32)[None, :, None] * np.ones((360, 1, 3), np.float32)
    rgb = np.clip(gradient + rng.normal(0, 12, (360, 640, 3)), 0, 255).astype(np.uint8)
    rgba = noise(100, 120, 4)
    rgba[:, 60:, 3] = 0
    return {
        "rgb 640x360": Image.fromarray(rgb),
        "rgba half transparent": Image.fromarray(rgba),
        "palette": Image.fromarray(noise(100, 100, 3)).convert("P"),
        "grayscale": Image.fromarray(noise(200, 300)),
        "cmyk": Image.fromarray(noise(128, 128, 3)).convert("CMYK"),
        "8x8": Image.fromarray(noise(8, 8, 3)),
        "2000x50": Image.fromarray(noise(50, 2000, 3)),
        "256x256": Image.fromarray(noise(256, 256, 3)),
    }


def some_image(seed: int = 3, size: tuple[int, int] = (96, 72)):
    from PIL import Image

    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


def at_score(query: np.ndarray, score: float, axis: int) -> np.ndarray:
    """A unit vector whose dot product with the unit vector ``query`` is ``score``."""
    q = np.asarray(query, dtype=np.float64)
    pick = np.zeros_like(q)
    pick[axis % len(q)] = 1.0
    orth = pick - (pick @ q) * q
    orth /= np.linalg.norm(orth)
    return (score * q + np.sqrt(max(0.0, 1.0 - score * score)) * orth).astype(np.float32)


# --------------------------------------------------------------------------------------
# onnxruntime and tokenizers
# --------------------------------------------------------------------------------------


class SigOrt(FakeOrt):
    """``onnxruntime`` with SigLIP sessions: the role is read from the file the session
    was created from, so ``model.onnx`` of the text phase behaves as before."""

    def __init__(self):
        super().__init__()
        owner = self
        base = self.InferenceSession
        self.live = weakref.WeakSet()
        self.fail_create_for: dict[str, Exception] = {}
        self.create_gate: dict[str, tuple[threading.Event, threading.Event]] = {}
        self.run_gate: dict[str, tuple[threading.Event, threading.Event]] = {}
        self.body_inputs: list[np.ndarray] = []
        self.vision_inputs: list[np.ndarray] = []

        class Session(base):
            def __init__(self, path_or_bytes, sess_options=None, providers=None, *a, **kw):
                name = Path(os.fspath(path_or_bytes)).name
                gate = owner.create_gate.get(name)
                if gate is not None:
                    gate[0].set()
                    assert gate[1].wait(20)
                failure = owner.fail_create_for.get(name)
                if failure is not None:
                    with owner._lock:
                        owner.attempts += 1
                    raise failure
                super().__init__(path_or_bytes, sess_options, providers, *a, **kw)
                data = json.loads(Path(os.fspath(path_or_bytes)).read_bytes())
                self.role = data.get("role", "text")
                self.dim = data.get("dim")
                owner.live.add(self)

            def get_inputs(self):
                if self.role == "siglip_text_body":
                    return [types.SimpleNamespace(name="inputs_embeds")]
                if self.role == "siglip_vision":
                    return [types.SimpleNamespace(name="pixel_values")]
                return super().get_inputs()

            def get_outputs(self):
                if self.role in ("siglip_text_body", "siglip_vision"):
                    return [types.SimpleNamespace(name="embedding")]
                return super().get_outputs()

            def run(self, output_names, feed, run_options=None):
                if self.role == "text":
                    return super().run(output_names, feed, run_options)
                arrays = [np.asarray(v) for v in feed.values()]
                wanted = 3 if self.role == "siglip_text_body" else 4
                found = [a for a in arrays if a.ndim == wanted and a.dtype.kind == "f"]
                assert found, f"the {self.role} session was fed no float array of rank {wanted}: {[a.shape for a in arrays]}"
                x = np.array(found[0], copy=True)
                gate = owner.run_gate.get(self.role)
                if gate is not None:
                    gate[0].set()
                    assert gate[1].wait(20)
                if owner.fail_run is not None:
                    raise owner.fail_run
                with owner._lock:
                    (owner.body_inputs if self.role == "siglip_text_body" else owner.vision_inputs).append(x)
                if owner.delay:
                    import time

                    time.sleep(owner.delay)
                if self.role == "siglip_text_body":
                    return [body_features(x, self.dim)]
                return [vision_features(x, self.dim)]

        self.InferenceSession = Session

    def live_count(self) -> int:
        gc.collect()
        return len(self.live)

    def live_roles(self) -> list[str]:
        gc.collect()
        return sorted(s.role for s in self.live)

    def created_files(self) -> list[str]:
        return [c["path"].name for c in self.created]

    def reset(self) -> None:
        self.body_inputs.clear()
        self.vision_inputs.clear()


class SigTokenizers(FakeTokenizers):
    """``tokenizers`` whose ``Tokenizer`` honours truncation and padding the way the library
    does, and remembers the ids it returned."""

    def __init__(self):
        super().__init__()
        owner = self
        self.returned: list[list[int]] = []
        base = self.Tokenizer

        class Tokenizer(base):
            def __init__(self):
                super().__init__()
                self.pad = None

            def enable_padding(self, direction="right", pad_id=0, pad_type_id=0, pad_token="[PAD]", length=None, pad_to_multiple_of=None):
                super().enable_padding(direction=direction, pad_id=pad_id, pad_token=pad_token, length=length)
                self.pad = {"pad_id": pad_id, "length": length}

            def no_padding(self):
                super().no_padding()
                self.pad = None

            @property
            def padding(self):
                return None if self.pad is None else {"direction": "right", **self.pad}

            @property
            def truncation(self):
                return None if self.max_length is None else {"max_length": self.max_length}

            def token_to_id(self, token):
                return 0

            def id_to_token(self, ident):
                return str(ident)

            def get_vocab_size(self, with_added_tokens=True):
                return VOCAB

            def _padded(self, encodings):
                if self.pad is None:
                    return encodings
                target = self.pad["length"] or max(len(e.ids) for e in encodings)
                for e in encodings:
                    missing = max(0, target - len(e.ids))
                    e.attention_mask = [1] * len(e.ids) + [0] * missing
                    e.type_ids = [0] * (len(e.ids) + missing)
                    e.ids = e.ids + [self.pad["pad_id"]] * missing
                return encodings

            def encode(self, sequence, pair=None, is_pretokenized=False, add_special_tokens=True):
                enc = self._padded([super().encode(sequence, pair, is_pretokenized, add_special_tokens)])[0]
                owner.returned.append(list(enc.ids))
                return enc

            def encode_batch(self, inputs, is_pretokenized=False, add_special_tokens=True):
                encs = self._padded(super().encode_batch(inputs, is_pretokenized, add_special_tokens))
                owner.returned.extend(list(e.ids) for e in encs)
                return encs

        self.Tokenizer = Tokenizer


class FakeTransformers(types.ModuleType):
    """``transformers``: ``X.from_pretrained(...)`` is recorded and returns a MagicMock."""

    def __init__(self):
        super().__init__("transformers")
        self.loads: list[tuple[str, tuple, dict]] = []
        self.entered: threading.Event | None = None
        self.block: threading.Event | None = None
        self.fail: Exception | None = None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        owner = self

        class Loader:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                owner.loads.append((name, args, kwargs))
                if owner.entered is not None:
                    owner.entered.set()
                if owner.block is not None:
                    assert owner.block.wait(20)
                if owner.fail is not None:
                    raise owner.fail
                return MagicMock(name=f"{name}.from_pretrained")

        return Loader


# --------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------


def write_text_files(directory: Path, dim: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "text_body.onnx").write_bytes(
        json.dumps({"hidden": TABLE_WIDTH, "role": "siglip_text_body", "dim": dim}).encode()
    )
    np.save(directory / "tokens.npy", token_table())
    (directory / "tokenizer.json").write_bytes(b'{"fake": true}')


def write_vision_files(directory: Path, dim: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "vision.onnx").write_bytes(
        json.dumps({"hidden": TABLE_WIDTH, "role": "siglip_vision", "dim": dim}).encode()
    )


def siglip_meta(
    w,
    model: str,
    directory: Path,
    *,
    snapshot: str = SNAPSHOT,
    build_seconds: float = 12.0,
    lowest_cosine: float = 1.0,
    meta: dict | None = None,
    drop: tuple[str, ...] = (),
) -> dict:
    body = {
        "format": 1,
        "kind": "siglip",
        "model": model,
        "snapshot": snapshot,
        "onnxruntime": w.versions["onnxruntime"],
        "machine": platform.machine(),
        "files": {n: (directory / n).stat().st_size for n in SIGLIP_FILES},
        "dim": clip_dim(model),
        "build_seconds": build_seconds,
        "lowest_cosine": lowest_cosine,
        "max_length": MAX_LENGTH,
        "image_size": IMAGE_SIZE,
        "resample": RESAMPLE,
        "mean": list(MEAN),
        "std": list(STD),
        **(meta or {}),
    }
    for key in drop:
        body.pop(key, None)
    return body


def write_siglip_artifact(w, model: str = SIG, **kw) -> Path:
    d = w.artifact_dir(model)
    write_text_files(d, clip_dim(model))
    write_vision_files(d, clip_dim(model))
    (d / "meta.json").write_text(json.dumps(siglip_meta(w, model, d, **kw)))
    return d


def ready_siglip(w, model: str = SIG, **kw) -> Path:
    w.add_hf_model(model)
    return write_siglip_artifact(w, model, **kw)


# --------------------------------------------------------------------------------------
# The build child
# --------------------------------------------------------------------------------------


def siglip_part_fields(model: str, part: str, **over) -> dict:
    fields = {
        "outcome": "ok",
        "reason": "",
        "lowest_cosine": 1.0,
        "seconds": 7.0,
        "snapshot": SNAPSHOT,
        "dim": clip_dim(model),
    }
    if part == TEXT_PART:
        fields["max_length"] = MAX_LENGTH
    else:
        fields.update(image_size=IMAGE_SIZE, resample=RESAMPLE, mean=list(MEAN), std=list(STD))
    return {**fields, **over}


def siglip_child(outcome: str = "ok", *, files: bool = True, exit_code: int = 0, **over):
    """A child that builds one part of a SigLIP artifact, whichever part it is asked for."""

    def behave(call, proc):
        call.out.mkdir(parents=True, exist_ok=True)
        fields = siglip_part_fields(call.model, call.part, outcome=outcome, **over)
        if files:
            if call.part == TEXT_PART:
                write_text_files(call.out, fields["dim"])
            else:
                write_vision_files(call.out, fields["dim"])
        (call.out / f"part-{call.part}.json").write_text(json.dumps(fields))
        proc.finish(exit_code, (json.dumps(fields) + "\n").encode())

    return behave


def by_part(parts: dict, default=None):
    """One behaviour per ``--part``; ``default`` (the SigLIP child, else) for the rest."""

    def behave(call, proc):
        chosen = parts.get(call.part)
        if chosen is None:
            chosen = default or (siglip_child() if call.part in (TEXT_PART, VISION_PART) else child_writes_outcome())
        chosen(call, proc)

    return behave


def observed(w, behaviour):
    """Wraps ``behaviour`` so each spawn records what the world looked like when it started."""

    def behave(call, proc):
        call.previous_done = all(c.proc.returncode is not None for c in w.spawned[:-1])
        call.dir_existed = w.artifact_dir(call.model).exists() if call.model else None
        call.tmp_before = sorted(p.name for p in call.out.parent.glob(".tmp-*")) if call.flags.get("--out") else []
        call.tmp_files_before = sorted(p.name for p in call.out.iterdir()) if call.out.is_dir() else []
        behaviour(call, proc)

    return behave


# --------------------------------------------------------------------------------------
# The world
# --------------------------------------------------------------------------------------


def _patch_settings(monkeypatch, settings) -> None:
    for name, module in list(sys.modules.items()):
        if module is None or not (name == "app.workers.clip" or name.startswith("app.encoders")):
            continue
        if "settings" in getattr(module, "__dict__", {}):
            monkeypatch.setattr(module, "settings", settings)


def configure(w, *, clip: str = SIG, model: str = TEXT_OFF, idle: int | None = None, **models) -> None:
    """``World.configure`` plus the modules that hold their own reference to the settings."""
    import app.config as config

    w.configure(model=model, clip=clip, **models)
    settings = config.settings
    if idle is not None:
        try:
            memory = dataclasses.replace(settings.memory, clip_image_idle_unload=idle)
        except TypeError:
            memory = copy.copy(settings.memory)
            memory.clip_image_idle_unload = idle
        settings = dataclasses.replace(settings, memory=memory)
        w.monkeypatch.setattr(config, "settings", settings)
    _patch_settings(w.monkeypatch, settings)


def prepare(w, *, clip: str = SIG, hf: bool = True, **kw) -> None:
    configure(w, clip=clip, **kw)
    if hf:
        w.add_hf_model(clip)


def restart(w, **kw) -> None:
    """A second start of the server: process state back to a fresh import, then configured."""
    from app.workers import clip as clip_module

    w.restart_process()
    w.ort.reset()
    w.hf.loads.clear()
    w.tok_log.clear()
    cache_clear = getattr(clip_module.embed_text_clip, "cache_clear", None)
    if cache_clear:
        cache_clear()
    configure(w, **kw)


@pytest.fixture()
def sig(world):  # noqa: F811
    """``world`` with SigLIP-capable fakes, ``app.workers.clip`` and every ``app.encoders``
    module in the process state it snapshots, and the torch libraries recorded."""
    from app.workers import clip as clip_module

    w = world
    mp = w.monkeypatch

    w.ort = SigOrt()
    w.tokenizers = SigTokenizers()
    w.tok_log = w.tokenizers.returned
    w.hf = FakeTransformers()
    mp.setitem(sys.modules, "onnxruntime", w.ort)
    mp.setitem(sys.modules, "tokenizers", w.tokenizers)
    mp.setitem(sys.modules, "transformers", w.hf)
    w.behaviour = by_part({})

    import app.encoders as encoders_pkg

    for info in pkgutil.iter_modules(encoders_pkg.__path__):
        importlib.import_module(f"app.encoders.{info.name}")
    extra = [clip_module] + [
        sys.modules[n] for n in sorted(sys.modules) if n.startswith("app.encoders.") and sys.modules[n] is not None
    ]
    for mod in extra:
        if any(mod is known for known in w.process_modules):
            continue
        snap = _snapshot_module(mod)
        _use_fresh_import_values(mod, snap)
        w.process_modules.append(mod)
        w.snapshots.append(snap)

    def clear_cache():
        cache_clear = getattr(clip_module.embed_text_clip, "cache_clear", None)
        if cache_clear:
            cache_clear()

    clear_cache()
    configure(w)
    try:
        yield w
    finally:
        clear_cache()


@pytest.fixture()
def served_sig(sig, search_index):  # noqa: F811
    return sig


# -- calls and what answered them ------------------------------------------------------------


def _clip():
    from app.workers import clip

    return clip


def text_call(w, query: str) -> tuple[str, object]:
    """``embed_text_clip(query)``: (which path answered, the vector or the exception)."""
    clip = _clip()
    runs, loads = len(w.ort.body_inputs), len(w.hf.loads)
    try:
        out = clip.embed_text_clip(query)
    except Exception as exc:  # noqa: BLE001 - the torch path runs on MagicMocks here
        out = exc
    if len(w.ort.body_inputs) > runs:
        return "onnx", out
    if len(w.hf.loads) > loads or getattr(clip, "_siglip_text_model", None) is not None:
        return "torch", out
    return "none", out


def image_call(w, image) -> tuple[str, object]:
    clip = _clip()
    runs, loads = len(w.ort.vision_inputs), len(w.hf.loads)
    try:
        out = clip.embed_image(image)
    except Exception as exc:  # noqa: BLE001
        out = exc
    if len(w.ort.vision_inputs) > runs:
        return "onnx", out
    if len(w.hf.loads) > loads or getattr(clip, "_siglip_full_model", None) is not None:
        return "torch", out
    return "none", out


_counter = iter(range(10**9))


def fresh_query(prefix: str = "q") -> str:
    """A query no earlier call used, because ``embed_text_clip`` sits behind an LRU cache."""
    return f"{prefix} number {next(_counter)} on the shore"


def text_vector_is_reference(w, query: str, vector, dim: int | None = None) -> float:
    """The cosine between ``vector`` and the reference built from the ids the tokenizer
    returned for the most recent encode of ``query`` by the fake library."""
    ids = w.tok_log[-1]
    ref = text_reference_from_ids(ids, dim or clip_dim())
    v = np.asarray(vector, dtype=np.float64)
    return float(v @ ref / (np.linalg.norm(v) * np.linalg.norm(ref)))


def maps_of_this_process() -> str:
    return Path("/proc/self/maps").read_text()


async def pass_done(w, extra=lambda: True) -> None:
    """The startup task has taken the lock, and the pass has ended and released it."""
    assert await w.until(lambda: (w.root / ".lock").exists()), "the startup task never created onnx/1/.lock"
    assert await w.until(
        lambda: w.lock_is_free() and all(c.proc.returncode is not None for c in w.spawned) and extra()
    ), "the lock was not released, a child is still running, or the extra condition never held"
    await asyncio.sleep(0.15)
    assert w.lock_is_free()


async def run_pass(w, **kw) -> None:
    async with w.running():
        await pass_done(w, **kw)


# --------------------------------------------------------------------------------------
# What makes a directory not valid (item 4)
# --------------------------------------------------------------------------------------

META_KEYS = (
    "format", "kind", "model", "snapshot", "onnxruntime", "machine", "files", "dim",
    "build_seconds", "lowest_cosine", "max_length", "image_size", "resample", "mean", "std",
)


def _edit_meta(directory: Path, **changes) -> None:
    path = directory / "meta.json"
    body = json.loads(path.read_text())
    body.update(changes)
    path.write_text(json.dumps(body))


def _drop_key(directory: Path, key: str) -> None:
    path = directory / "meta.json"
    body = json.loads(path.read_text())
    body.pop(key)
    path.write_text(json.dumps(body))


def _grow(directory: Path, name: str) -> None:
    with open(directory / name, "ab") as fh:
        fh.write(b"\0" * 7)


BREAKAGES = {
    "meta.json missing": lambda d: (d / "meta.json").unlink(),
    "meta.json torn": lambda d: (d / "meta.json").write_text('{"format": 1, "kind": "sig'),
    "meta.json empty": lambda d: (d / "meta.json").write_text(""),
    "format is 2": lambda d: _edit_meta(d, format=2),
    "kind is one no phase builds": lambda d: _edit_meta(d, kind="gguf"),
    "built for another model": lambda d: _edit_meta(d, model=SIG_B),
    "built from another snapshot": lambda d: _edit_meta(d, snapshot="f" * 40),
    "built by another onnxruntime": lambda d: _edit_meta(d, onnxruntime="0.0.1"),
    "built on another machine": lambda d: _edit_meta(d, machine="not-" + platform.machine()),
    "dim differs from the static table": lambda d: _edit_meta(d, dim=clip_dim() + 1),
    **{f"key {key} is missing": (lambda d, key=key: _drop_key(d, key)) for key in META_KEYS},
    **{f"listed file {name} is missing": (lambda d, name=name: (d / name).unlink()) for name in SIGLIP_FILES},
    **{f"listed file {name} has another size": (lambda d, name=name: _grow(d, name)) for name in SIGLIP_FILES},
}
