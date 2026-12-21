"""Doubles and a world fixture for the SPEC-ADDON-221 tests.

The spec fixes the module, file and data names but not the function names inside them,
so the tests drive the feature through
``app.workers.embedder``, ``app.config``, ``app.main.lifespan``, the files under
``<model_cache_dir>/onnx/1/`` and the log, and replace only the boundaries the spec names:

* ``onnxruntime`` and ``tokenizers`` (modules put into ``sys.modules``),
* ``sentence_transformers.SentenceTransformer`` (the torch path),
* ``asyncio.create_subprocess_exec`` (the build child, ``python -m app.encoders.build``),
* ``/proc/meminfo``, the cgroup files and ``os.statvfs`` (the gate's readers),
* ``importlib.metadata`` distributions on ``sys.path`` (the library versions),
* ``platform.machine``.

Process state (the module globals of ``app.workers.embedder`` and of every
``app.encoders`` module, including containers) is snapshotted when the ``world`` fixture
starts and restored when it ends; ``World.restart_process()`` does the same mid-test, which
is what a second start of the server is.
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import dataclasses
import functools
import importlib
import io
import json
import logging
import os
import platform
import signal
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

GIB = 1024**3

GRANITE_97M = "ibm-granite/granite-embedding-97m-multilingual-r2"
GRANITE_311M = "ibm-granite/granite-embedding-311m-multilingual-r2"
RURI_30M = "cl-nagoya/ruri-v3-30m"
RURI_130M = "cl-nagoya/ruri-v3-130m"
RURI_310M = "cl-nagoya/ruri-v3-310m"
DEFAULT_CLIP = "llm-jp/waon-siglip2-base-patch16-256"
# The clip model ``World.configure`` installs unless a test names one: an open_clip id, which
# no phase builds, so the 221 tests see ``models.clip`` skipped by name before and after the
# SigLIP phase lands.
UNSUPPORTED_CLIP = "openai/clip-vit-b-32"

DIMS = {
    GRANITE_97M: 384,
    GRANITE_311M: 768,
    RURI_30M: 256,
    RURI_130M: 768,
    RURI_310M: 1024,
}
POOLING = {
    GRANITE_97M: "cls",
    GRANITE_311M: "cls",
    RURI_30M: "mean",
    RURI_130M: "mean",
    RURI_310M: "mean",
}
RURI_QUERY_PREFIX = "検索クエリ: "
RURI_PASSAGE_PREFIX = "検索文書: "
SNAPSHOT = "0123456789abcdef0123456789abcdef01234567"
ORT_VERSION = "1.21.0"
DEFAULT_VERSIONS = {
    "onnxruntime": ORT_VERSION,
    "torch": "2.7.0",
    "transformers": "4.51.0",
    "sentence-transformers": "5.0.0",
    "onnx": "1.17.0",
}
VERSION_KEYS = ("onnxruntime", "torch", "transformers", "sentence_transformers", "onnx")
THRESHOLD = 0.99999

CLS_ID, SEP_ID, CHAR_BASE, VOCAB = 2, 3, 100, 6000


def dir_name(model: str) -> str:
    return model.replace("/", "--")


def hf_folder(model: str) -> str:
    return "models--" + model.replace("/", "--")


# --------------------------------------------------------------------------------------
# The numeric model the fakes share, and an independent reference built from it.
# --------------------------------------------------------------------------------------


def fake_ids(text: str, max_length: int | None, special: bool = True) -> list[int]:
    body = [CHAR_BASE + (ord(c) % 5000) for c in text]
    if not special:
        return body[:max_length] if max_length else body
    if max_length is not None and len(body) + 2 > max_length:
        body = body[: max_length - 2]
    return [CLS_ID, *body, SEP_ID]


@functools.lru_cache(maxsize=8)
def _table(hidden: int) -> np.ndarray:
    return np.random.default_rng(7).standard_normal((VOCAB, hidden)).astype(np.float32)


def hidden_states(ids: np.ndarray, mask: np.ndarray, hidden: int) -> np.ndarray:
    """Per-token output that depends on the token and on the masked context only, and is
    non-zero at padded positions so a pooling that ignores the mask is visible."""
    tok = _table(hidden)[ids % VOCAB]
    m = mask.astype(np.float32)[..., None]
    ctx = (tok * m).sum(1) / np.maximum(m.sum(1), 1.0)
    return (tok + 0.5 * ctx[:, None, :]).astype(np.float32)


def reference_vector(text: str, *, hidden: int, pooling: str, max_length: int = 512) -> np.ndarray:
    """The vector one text must come out as: stripped, tokenised alone, no padding."""
    ids = np.asarray([fake_ids(text.strip(), max_length)], dtype=np.int64)
    mask = np.ones_like(ids)
    out = hidden_states(ids, mask, hidden)
    vec = out[0, 0] if pooling == "cls" else out[0].mean(0)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


TORCH_AXIS = 7


def torch_vector(dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[TORCH_AXIS] = 1.0
    return v


# --------------------------------------------------------------------------------------
# onnxruntime, tokenizers, SentenceTransformer
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class RunCall:
    rows: int
    width: int
    ids: np.ndarray
    mask: np.ndarray

    @property
    def lengths(self) -> list[int]:
        return [int(n) for n in self.mask.sum(1)]


class FakeOrt(types.ModuleType):
    """``onnxruntime``: a session is a numpy function of its inputs."""

    def __init__(self):
        super().__init__("onnxruntime")
        self.__version__ = ORT_VERSION
        self.created: list[dict] = []
        self.runs: list[RunCall] = []
        self.fail_create: Exception | None = None
        self.fail_run: Exception | None = None
        self.attempts = 0
        self.delay = 0.0
        self._lock = threading.Lock()
        owner = self

        class SessionOptions:
            def __init__(self):
                self.enable_cpu_mem_arena = True
                self.enable_mem_pattern = True
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0

        class InferenceSession:
            def __init__(self, path_or_bytes, sess_options=None, providers=None, *a, **kw):
                with owner._lock:
                    owner.attempts += 1
                if owner.fail_create is not None:
                    raise owner.fail_create
                path = Path(os.fspath(path_or_bytes))
                options = sess_options if sess_options is not None else SessionOptions()
                with owner._lock:
                    owner.created.append(
                        {
                            "path": path,
                            "arena": options.enable_cpu_mem_arena,
                            "pattern": options.enable_mem_pattern,
                            "threads": options.intra_op_num_threads,
                        }
                    )
                self.hidden = json.loads(path.read_bytes())["hidden"]

            def get_inputs(self):
                return [types.SimpleNamespace(name="input_ids"), types.SimpleNamespace(name="attention_mask")]

            def get_outputs(self):
                return [types.SimpleNamespace(name="token_embeddings")]

            def run(self, output_names, feed, run_options=None):
                ids = np.asarray(feed["input_ids"])
                mask = np.asarray(feed["attention_mask"])
                assert ids.ndim == 2 and ids.shape == mask.shape
                if owner.fail_run is not None:
                    raise owner.fail_run
                with owner._lock:
                    owner.runs.append(RunCall(ids.shape[0], ids.shape[1], ids.copy(), mask.copy()))
                if owner.delay:
                    time.sleep(owner.delay)
                return [hidden_states(ids, mask, self.hidden)]

        self.SessionOptions = SessionOptions
        self.InferenceSession = InferenceSession
        self.GraphOptimizationLevel = MagicMock()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock()

    def get_available_providers(self):
        return ["CPUExecutionProvider"]


class _Encoding:
    def __init__(self, ids):
        self.ids = list(ids)
        self.attention_mask = [1] * len(ids)
        self.type_ids = [0] * len(ids)
        self.tokens = [str(i) for i in ids]


class FakeTokenizers(types.ModuleType):
    """``tokenizers``: characters to ids, no stripping, truncation that keeps the specials.
    Every configuration call is logged with whether an encode had already happened."""

    def __init__(self):
        super().__init__("tokenizers")
        self.loaded: list[str] = []
        self.config_calls: list[tuple[str, dict, bool]] = []
        self.encoded = False
        owner = self

        class Tokenizer:
            def __init__(self):
                self.max_length = None

            @classmethod
            def from_file(cls, path):
                owner.loaded.append(os.fspath(path))
                return cls()

            def enable_truncation(self, max_length, **kw):
                owner.config_calls.append(("enable_truncation", {"max_length": max_length, **kw}, owner.encoded))
                self.max_length = max_length

            def no_truncation(self):
                owner.config_calls.append(("no_truncation", {}, owner.encoded))
                self.max_length = None

            def enable_padding(self, **kw):
                owner.config_calls.append(("enable_padding", kw, owner.encoded))

            def no_padding(self):
                owner.config_calls.append(("no_padding", {}, owner.encoded))

            def encode(self, sequence, pair=None, is_pretokenized=False, add_special_tokens=True):
                owner.encoded = True
                return _Encoding(fake_ids(sequence, self.max_length, add_special_tokens))

            def encode_batch(self, inputs, is_pretokenized=False, add_special_tokens=True):
                owner.encoded = True
                return [_Encoding(fake_ids(t, self.max_length, add_special_tokens)) for t in inputs]

        self.Tokenizer = Tokenizer

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock()

    @property
    def truncation_calls(self):
        return [c for c in self.config_calls if c[0] == "enable_truncation"]

    @property
    def late_or_padding_calls(self):
        return [c for c in self.config_calls if c[2] or c[0] == "enable_padding"]


class FakeTorchModel:
    """``SentenceTransformer``: every row is the unit vector on ``TORCH_AXIS``."""

    constructed: list[tuple] = []
    encoded: list[list[str]] = []
    block_ctor: threading.Event | None = None
    ctor_entered: threading.Event | None = None
    block_encode: threading.Event | None = None
    encode_entered: threading.Event | None = None

    def __init__(self, name, *args, **kwargs):
        cls = type(self)
        if cls.ctor_entered is not None:
            cls.ctor_entered.set()
        if cls.block_ctor is not None:
            assert cls.block_ctor.wait(20)
        cls.constructed.append((name, args, kwargs))
        self.dim = DIMS.get(name, 384)

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, normalize_embeddings=False, show_progress_bar=False, **kw):
        cls = type(self)
        cls.encoded.append(list(texts))
        if cls.encode_entered is not None:
            cls.encode_entered.set()
        if cls.block_encode is not None:
            assert cls.block_encode.wait(20)
        return np.tile(torch_vector(self.dim), (len(texts), 1))


# --------------------------------------------------------------------------------------
# The build child
# --------------------------------------------------------------------------------------


class Proc:
    def __init__(self, pid: int):
        self.pid = pid
        self.returncode: int | None = None
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self._done = asyncio.Event()
        self.terminated = False
        self.killed = False

    def finish(self, code: int, out: bytes = b"") -> None:
        if self._done.is_set():
            return
        if out:
            self.stdout.feed_data(out)
        self.stdout.feed_eof()
        self.stderr.feed_eof()
        self.returncode = code
        self._done.set()

    async def wait(self):
        await self._done.wait()
        return self.returncode

    async def communicate(self, input=None):
        await self._done.wait()
        return await self.stdout.read(), await self.stderr.read()

    def terminate(self):
        self.terminated = True
        self.finish(-signal.SIGTERM)

    def kill(self):
        self.killed = True
        self.finish(-signal.SIGKILL)

    def send_signal(self, sig):
        (self.kill if sig == signal.SIGKILL else self.terminate)()

    @property
    def stopped_by_runner(self) -> bool:
        return self.terminated or self.killed


class Spawn:
    def __init__(self, args, kwargs):
        self.args = [os.fspath(a) for a in args]
        self.kwargs = kwargs
        self.proc: Proc | None = None
        self.status_at_spawn: dict | None = None
        self.out_existed = False
        try:
            at = self.args.index("-m")
        except ValueError:
            at = -1
        self.module = self.args[at + 1] if at >= 0 else None
        flags = self.args[at + 2 :] if at >= 0 else []
        self.flags = dict(zip(flags[0::2], flags[1::2]))

    @property
    def part(self):
        return self.flags.get("--part")

    @property
    def model(self):
        return self.flags.get("--model")

    @property
    def out(self) -> Path:
        return Path(self.flags["--out"])

    @property
    def env(self) -> dict:
        return self.kwargs.get("env") or {}


def part_fields(model: str, **over) -> dict:
    return {
        "outcome": "ok",
        "reason": "",
        "lowest_cosine": 1.0,
        "seconds": 9.5,
        "snapshot": SNAPSHOT,
        "dim": DIMS.get(model, 384),
        "pooling": POOLING.get(model, "mean"),
        "normalize": True,
        "max_seq_length": 512,
        **over,
    }


def child_writes_outcome(outcome="ok", *, files=True, exit_code=0, **over):
    def behave(call: Spawn, proc: Proc):
        call.out.mkdir(parents=True, exist_ok=True)
        fields = part_fields(call.model, outcome=outcome, **over)
        if files:
            hidden = fields["dim"]
            (call.out / "model.onnx").write_bytes(json.dumps({"hidden": hidden}).encode())
            (call.out / "tokenizer.json").write_bytes(b'{"fake": true}')
        (call.out / f"part-{call.part}.json").write_text(json.dumps(fields))
        proc.finish(exit_code, (json.dumps(fields) + "\n").encode())

    return behave


def child_exits(code: int, out: bytes = b""):
    def behave(call: Spawn, proc: Proc):
        call.out.mkdir(parents=True, exist_ok=True)
        (call.out / "model.onnx").write_bytes(b"half written")
        proc.finish(code, out)

    return behave


def child_hangs(call: Spawn, proc: Proc) -> None:
    call.out.mkdir(parents=True, exist_ok=True)
    (call.out / "model.onnx").write_bytes(b"half written")


def child_gated(gate: threading.Event, then):
    """Holds the child until ``gate`` is set from the test thread, then behaves as ``then``."""

    def behave(call: Spawn, proc: Proc):
        call.out.mkdir(parents=True, exist_ok=True)

        async def later():
            while not gate.is_set():
                await asyncio.sleep(0.01)
            if not proc.stopped_by_runner:
                then(call, proc)

        asyncio.get_running_loop().create_task(later())

    return behave


# --------------------------------------------------------------------------------------
# The world
# --------------------------------------------------------------------------------------


def _is_container(value) -> bool:
    return isinstance(value, (dict, list, set))


def _snapshot_module(mod) -> dict:
    snap = {}
    for key, value in vars(mod).items():
        if key.startswith("__"):
            continue
        snap[key] = (value, type(value)(value)) if _is_container(value) else (value, None)
    return snap


_PLAIN = (bool, int, float, str, bytes, tuple, frozenset, type(None))


def _use_fresh_import_values(mod, snap: dict) -> None:
    """Make the state a restart returns to the one a fresh import of the module has.

    Earlier tests in the same run start the service, which leaves per-process records in
    the module globals; snapshotting those as they stand would carry them into every test.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"{mod.__name__}__fresh", mod.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    for key, value in vars(fresh).items():
        if key.startswith("__") or key not in snap:
            continue
        current = snap[key][0]
        if _is_container(value) and type(current) is type(value):
            snap[key] = (current, type(value)(value))
        elif isinstance(value, _PLAIN) and isinstance(current, _PLAIN):
            snap[key] = (value, None)


def _restore_module(mod, snap: dict) -> None:
    for key in list(vars(mod)):
        if key not in snap and not key.startswith("__"):
            delattr(mod, key)
    for key, (value, copy) in snap.items():
        if copy is not None:
            value.clear()
            if isinstance(value, list):
                value.extend(copy)
            else:
                value.update(copy)
        if vars(mod).get(key, object()) is not value:
            setattr(mod, key, value)


_ENCODER_MODULES = (
    "app.encoders.store",
    "app.encoders.text",
    "app.encoders.probes",
    "app.encoders.runner",
    "app.encoders.build",
    "app.encoders._real",
)


def _loaded_process_modules() -> list:
    mods = [importlib.import_module("app.workers.embedder")]
    for name in ("app.encoders", *_ENCODER_MODULES):
        try:
            mods.append(importlib.import_module(name))
        except ModuleNotFoundError as exc:
            if exc.name not in (name, "app.encoders"):
                raise
    return mods


class World:
    def __init__(self, tmp_path: Path, monkeypatch, caplog):
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.caplog = caplog
        self.cache = tmp_path / "models"
        self.cache.mkdir()
        self.root = self.cache / "onnx" / "1"
        self.ort = FakeOrt()
        self.tokenizers = FakeTokenizers()
        self.spawned: list[Spawn] = []
        self.spawn_error: Exception | None = None
        self.behaviour = child_writes_outcome()
        self.files: dict[str, str] = {}
        self.disk_free = 100 * GIB
        self.versions = dict(DEFAULT_VERSIONS)
        self._distinfo = 0
        self.timeouts: list[float] = []
        self.process_modules: list = []
        self.snapshots: list[dict] = []

    # -- process state ------------------------------------------------------------------
    def snapshot_process(self) -> None:
        self.process_modules = _loaded_process_modules()
        self.snapshots = [_snapshot_module(m) for m in self.process_modules]
        embedder = self.process_modules[0]
        embedder.embed_query.cache_clear()
        for mod, snap in zip(self.process_modules, self.snapshots):
            _use_fresh_import_values(mod, snap)

    def restart_process(self) -> None:
        for mod, snap in zip(self.process_modules, self.snapshots):
            _restore_module(mod, snap)
        self.process_modules[0].embed_query.cache_clear()
        FakeTorchModel.constructed.clear()
        FakeTorchModel.encoded.clear()
        self.ort.created.clear()
        self.ort.runs.clear()
        self.ort.attempts = 0
        self.tokenizers.loaded.clear()
        self.tokenizers.config_calls.clear()
        self.tokenizers.encoded = False
        self.caplog.clear()

    # -- settings -----------------------------------------------------------------------
    def configure(self, *, model: str = GRANITE_97M, clip: str = UNSUPPORTED_CLIP, **models) -> None:
        import app.config as config

        models = {"text_embedding": model, "clip": clip, **models}
        settings = dataclasses.replace(
            config.settings,
            model_cache_dir=self.cache,
            models=config.ModelConfig(**models),
        )
        self.monkeypatch.setattr(config, "settings", settings)
        embedder = self.process_modules[0]
        self.monkeypatch.setattr(embedder, "EMBEDDING_DIM", 384)

    # -- library versions ---------------------------------------------------------------
    def set_versions(self, **changes) -> None:
        self.versions.update({k.replace("_", "-"): v for k, v in changes.items()})
        self._distinfo += 1
        root = self.tmp / f"distinfo-{self._distinfo}"
        for name, version in self.versions.items():
            info = root / f"{name.replace('-', '_')}-{version}.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        self.monkeypatch.syspath_prepend(str(root))
        importlib.invalidate_caches()
        self.ort.__version__ = self.versions["onnxruntime"]

    def current_versions(self) -> dict:
        return {k: self.versions[k.replace("_", "-")] for k in VERSION_KEYS}

    # -- gate readers -------------------------------------------------------------------
    def set_memory(self, available=64 * GIB, *, total=256 * GIB, cgroup2=None, cgroup1=None):
        """``cgroup2`` / ``cgroup1`` are ``(limit, in_use)``; a limit of ``None`` writes ``max``."""
        files: dict[str, str] = {}
        lines = [f"MemTotal: {total // 1024} kB"]
        if available is not None:
            lines.append(f"MemAvailable: {available // 1024} kB")
        files["/proc/meminfo"] = "\n".join(lines) + "\n"
        if cgroup2 is not None:
            limit, anon = cgroup2
            files["/sys/fs/cgroup/memory.max"] = ("max" if limit is None else str(limit)) + "\n"
            if anon is not None:
                files["/sys/fs/cgroup/memory.stat"] = f"anon {anon}\nfile 4096\n"
            else:
                files["/sys/fs/cgroup/memory.stat"] = "file 4096\n"
        if cgroup1 is not None:
            limit, rss = cgroup1
            files["/sys/fs/cgroup/memory/memory.limit_in_bytes"] = f"{limit}\n"
            files["/sys/fs/cgroup/memory/memory.stat"] = f"cache 4096\nrss {rss}\n"
        self.files = files

    def set_disk(self, free: int) -> None:
        self.disk_free = free

    # -- Hugging Face cache and artifacts -----------------------------------------------
    def add_hf_model(self, model: str, *, snapshot=SNAPSHOT, refs=True, weights=None) -> Path:
        """``weights`` maps weight file name to its size in bytes (sparse)."""
        folder = self.cache / hf_folder(model)
        snap = folder / "snapshots" / snapshot
        snap.mkdir(parents=True, exist_ok=True)
        if refs:
            (folder / "refs").mkdir(exist_ok=True)
            (folder / "refs" / "main").write_text(snapshot)
        for fname, size in (weights or {}).items():
            with open(snap / fname, "wb") as fh:
                fh.truncate(size)
        return folder

    def artifact_dir(self, model: str) -> Path:
        return self.root / dir_name(model)

    def status_path(self, model: str) -> Path:
        return self.root / f"{dir_name(model)}.status.json"

    def write_artifact(
        self,
        model: str = GRANITE_97M,
        *,
        pooling: str | None = None,
        max_seq_length: int = 512,
        snapshot: str = SNAPSHOT,
        build_seconds: float = 12.0,
        lowest_cosine: float = 1.0,
        meta: dict | None = None,
        drop: tuple[str, ...] = (),
    ) -> Path:
        d = self.artifact_dir(model)
        d.mkdir(parents=True, exist_ok=True)
        dim = DIMS.get(model, 384)
        (d / "model.onnx").write_bytes(json.dumps({"hidden": dim}).encode())
        (d / "tokenizer.json").write_bytes(b'{"fake": true}')
        body = {
            "format": 1,
            "kind": "text",
            "model": model,
            "snapshot": snapshot,
            "onnxruntime": self.versions["onnxruntime"],
            "machine": platform.machine(),
            "files": {n: (d / n).stat().st_size for n in ("model.onnx", "tokenizer.json")},
            "dim": dim,
            "build_seconds": build_seconds,
            "lowest_cosine": lowest_cosine,
            "pooling": pooling or POOLING.get(model, "mean"),
            "normalize": True,
            "max_seq_length": max_seq_length,
            **(meta or {}),
        }
        for key in drop:
            body.pop(key, None)
        (d / "meta.json").write_text(json.dumps(body))
        return d

    def ready_model(self, model: str = GRANITE_97M, **kw) -> Path:
        self.add_hf_model(model)
        return self.write_artifact(model, **kw)

    def write_status(
        self, model: str, state: str, attempts: int, *, versions: dict | None = None, reason="earlier", lowest=None
    ) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.status_path(model)
        path.write_text(
            json.dumps(
                {
                    "state": state,
                    "reason": reason,
                    "lowest_cosine": lowest,
                    "started": "2026-12-01T00:00:00+00:00",
                    "attempts": attempts,
                    "versions": versions if versions is not None else self.current_versions(),
                }
            )
        )
        return path

    def read_status(self, model: str) -> dict | None:
        path = self.status_path(model)
        return json.loads(path.read_text()) if path.exists() else None

    def tree(self, base: Path | None = None) -> dict[str, tuple]:
        """Every file and directory under ``base`` with its size and mtime."""
        base = base or self.cache
        out = {}
        for p in sorted(base.rglob("*")):
            st = p.lstat()
            out[str(p.relative_to(base))] = (st.st_size, st.st_mtime_ns, p.is_dir())
        return out

    # -- logs ---------------------------------------------------------------------------
    def logged(self, level: int, *needles: str) -> list[logging.LogRecord]:
        return [
            r
            for r in self.caplog.records
            if r.levelno == level and all(n in r.getMessage() for n in needles)
        ]

    # -- calls on the encoders ----------------------------------------------------------
    def embedder(self):
        return self.process_modules[0]

    def backend_of_call(self, texts=("probe",)) -> str:
        """``onnx`` when the fake session answered, ``torch`` when the fake model did."""
        before_runs = len(self.ort.runs)
        before_torch = len(FakeTorchModel.encoded)
        self.embedder().embed_texts(list(texts))
        ran_onnx = len(self.ort.runs) > before_runs
        ran_torch = len(FakeTorchModel.encoded) > before_torch
        assert ran_onnx != ran_torch, "a call must be answered by exactly one path"
        return "onnx" if ran_onnx else "torch"

    # -- the server ---------------------------------------------------------------------
    @contextlib.asynccontextmanager
    async def running(self):
        from app import main

        self.monkeypatch.setattr(main, "init_litloft_db", lambda: None)
        async with main.lifespan(main.app):
            yield self

    async def until(self, predicate, timeout: float = 6.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            await asyncio.sleep(0.02)
        return predicate()

    def lock_is_free(self) -> bool:
        import fcntl

        path = self.root / ".lock"
        if not path.exists():
            return True
        with open(path, "rb") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False
            fcntl.flock(fh, fcntl.LOCK_UN)
            return True

    @contextlib.contextmanager
    def holding_lock(self):
        import fcntl

        self.root.mkdir(parents=True, exist_ok=True)
        fh = open(self.root / ".lock", "wb")
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()

    def leftovers(self) -> list[str]:
        return sorted(p.name for p in self.root.glob(".tmp-*")) if self.root.exists() else []

    def shrink_timeouts(self) -> None:
        """Every asyncio timeout above 300 s becomes 50 ms and is recorded."""
        recorded = self.timeouts

        def shrink(t):
            if t is not None and t > 300:
                recorded.append(t)
                return 0.05
            return t

        real_wait_for, real_timeout, real_wait = asyncio.wait_for, asyncio.timeout, asyncio.wait

        async def wait_for(fut, timeout=None):
            return await real_wait_for(fut, shrink(timeout))

        def timeout(delay):
            return real_timeout(shrink(delay))

        async def wait(fs, *, timeout=None, return_when=asyncio.ALL_COMPLETED):
            return await real_wait(fs, timeout=shrink(timeout), return_when=return_when)

        self.monkeypatch.setattr(asyncio, "wait_for", wait_for)
        self.monkeypatch.setattr(asyncio, "timeout", timeout)
        self.monkeypatch.setattr(asyncio, "wait", wait)


@pytest.fixture()
def world(tmp_path, monkeypatch, caplog):
    w = World(tmp_path, monkeypatch, caplog)
    caplog.set_level(logging.DEBUG)

    w.snapshot_process()
    embedder = w.embedder()
    monkeypatch.setattr(embedder, "_model", None)
    monkeypatch.setattr(embedder, "_loaded", False)

    monkeypatch.setitem(sys.modules, "onnxruntime", w.ort)
    monkeypatch.setitem(sys.modules, "tokenizers", w.tokenizers)
    monkeypatch.setattr(sys.modules["sentence_transformers"], "SentenceTransformer", FakeTorchModel, raising=False)
    for attr in ("constructed", "encoded"):
        getattr(FakeTorchModel, attr).clear()
    for attr in ("block_ctor", "ctor_entered", "block_encode", "encode_entered"):
        monkeypatch.setattr(FakeTorchModel, attr, None)

    w.set_versions()
    w.set_memory()

    async def fake_exec(*args, **kwargs):
        call = Spawn(args, kwargs)
        w.spawned.append(call)
        if w.spawn_error is not None:
            raise w.spawn_error
        proc = Proc(pid=40000 + len(w.spawned))
        call.proc = proc
        if call.model is not None:
            call.status_at_spawn = w.read_status(call.model)
        w.behaviour(call, proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    real_open = builtins.open

    def gated_open(file, mode="r", *a, **kw):
        try:
            p = os.fspath(file)
        except TypeError:
            return real_open(file, mode, *a, **kw)
        if isinstance(p, str) and (p == "/proc/meminfo" or p.startswith("/sys/fs/cgroup") or p == "/proc/self/cgroup"):
            if p not in w.files:
                raise FileNotFoundError(p)
            return io.BytesIO(w.files[p].encode()) if "b" in mode else io.StringIO(w.files[p])
        return real_open(file, mode, *a, **kw)

    monkeypatch.setattr(builtins, "open", gated_open)
    monkeypatch.setattr(io, "open", gated_open)

    def fake_statvfs(path):
        frsize = 4096
        blocks = (w.disk_free // frsize) + 1000
        return os.statvfs_result((frsize, frsize, blocks, w.disk_free // frsize, w.disk_free // frsize, 1000, 500, 500, 0, 255))

    monkeypatch.setattr(os, "statvfs", fake_statvfs)

    w.configure()
    try:
        yield w
    finally:
        for mod, snap in zip(w.process_modules, w.snapshots):
            _restore_module(mod, snap)
        w.embedder().embed_query.cache_clear()


@pytest.fixture()
def served(world, search_index):
    return world
