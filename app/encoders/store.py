"""Paths, artifact validity, status files, the build lock and the resource gate."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import platform
import shutil
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

THREADS = 2
FORMAT = 1
GIB = 1024**3
MIN_DISK_BYTES = 4 * GIB
SMALL_MEMORY_BYTES = int(3.5 * GIB)
LARGE_BASE_MEMORY_BYTES = 3 * GIB

TEXT_MODEL_DIMS: dict[str, int] = {
    "ibm-granite/granite-embedding-97m-multilingual-r2": 384,
    "ibm-granite/granite-embedding-311m-multilingual-r2": 768,
    "cl-nagoya/ruri-v3-30m": 256,
    "cl-nagoya/ruri-v3-130m": 768,
    "cl-nagoya/ruri-v3-310m": 1024,
}

TEXT_MODEL_POOLING: dict[str, str] = {
    "ibm-granite/granite-embedding-97m-multilingual-r2": "cls",
    "ibm-granite/granite-embedding-311m-multilingual-r2": "cls",
    "cl-nagoya/ruri-v3-30m": "mean",
    "cl-nagoya/ruri-v3-130m": "mean",
    "cl-nagoya/ruri-v3-310m": "mean",
}

SIGLIP_MODEL_DIMS: dict[str, int] = {
    "llm-jp/waon-siglip2-base-patch16-256": 768,
    "google/siglip2-base-patch16-256": 768,
    "google/siglip2-base-patch16-384": 768,
    "google/siglip2-base-patch16-224": 768,
}

LARGE_TEXT_MODELS = frozenset(
    {
        "ibm-granite/granite-embedding-311m-multilingual-r2",
        "cl-nagoya/ruri-v3-130m",
        "cl-nagoya/ruri-v3-310m",
    }
)

VERSION_KEYS = (
    "onnxruntime",
    "torch",
    "transformers",
    "sentence_transformers",
    "onnx",
)

_META_COMMON_KEYS = frozenset(
    {
        "format",
        "kind",
        "model",
        "snapshot",
        "onnxruntime",
        "machine",
        "files",
        "dim",
        "build_seconds",
        "lowest_cosine",
    }
)
_META_KIND_KEYS = {
    "text": frozenset({"pooling", "normalize", "max_seq_length"}),
    "siglip": frozenset({"max_length", "image_size", "resample", "mean", "std"}),
}


def dir_name(model: str) -> str:
    return model.replace("/", "--")


def hf_folder(model: str) -> str:
    return "models--" + model.replace("/", "--")


def onnx_root() -> Path:
    import app.config as config

    return Path(config.settings.model_cache_dir) / "onnx" / "1"


def artifact_dir(model: str, root: Path | None = None) -> Path:
    return (root or onnx_root()) / dir_name(model)


def status_path(model: str, root: Path | None = None) -> Path:
    return (root or onnx_root()) / f"{dir_name(model)}.status.json"


def lock_path(root: Path | None = None) -> Path:
    return (root or onnx_root()) / ".lock"


def acquire_lock(root: Path | None = None):
    root = root or onnx_root()
    root.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path(root), "a+b")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def release_lock(fh) -> None:
    if fh is None:
        return
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(temp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(temp, path)
    except BaseException:
        try:
            temp.unlink()
        except OSError:
            pass
        raise


def read_json(path: Path) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def read_status(model: str, root: Path | None = None) -> dict | None:
    data = read_json(status_path(model, root))
    return data if isinstance(data, dict) else None


def write_status(model: str, status: dict, root: Path | None = None) -> None:
    write_json_atomic(status_path(model, root), status)


def delete_status(model: str, root: Path | None = None) -> None:
    try:
        status_path(model, root).unlink()
    except FileNotFoundError:
        pass


def _cache_refs_snapshot(model: str) -> str | None:
    import app.config as config

    folder = Path(config.settings.model_cache_dir) / hf_folder(model)
    try:
        with open(folder / "refs" / "main", "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def cache_weight_size(model: str) -> int | None:
    import app.config as config

    snapshot = _cache_refs_snapshot(model)
    if snapshot is None:
        return None
    folder = Path(config.settings.model_cache_dir) / hf_folder(model) / "snapshots" / snapshot
    for name in ("model.safetensors", "pytorch_model.bin"):
        try:
            return (folder / name).stat().st_size
        except OSError:
            continue
    return None


def normalize_versions(versions: dict[str, Any]) -> dict[str, Any]:
    return {str(key).replace("-", "_"): value for key, value in versions.items()}


def status_versions_match(status: dict, current_versions: dict[str, Any]) -> bool:
    stored = status.get("versions")
    if not isinstance(stored, dict):
        return False
    return normalize_versions(stored) == normalize_versions(current_versions)


def _current_versions() -> dict[str, Any]:
    from app.encoders import runner

    return runner.library_versions()


def _meta_dim(model: str, kind: str) -> int | None:
    if kind == "siglip":
        return SIGLIP_MODEL_DIMS.get(model)
    return TEXT_MODEL_DIMS.get(model)


def valid_meta(
    model: str,
    kind: str = "text",
    *,
    versions: dict[str, Any] | None = None,
    machine: str | None = None,
) -> dict | None:
    if kind not in _META_KIND_KEYS:
        return None
    directory = artifact_dir(model)
    if not directory.is_dir():
        return None
    meta = read_json(directory / "meta.json")
    if not isinstance(meta, dict):
        return None
    required = _META_COMMON_KEYS | _META_KIND_KEYS[kind]
    if not required <= set(meta):
        return None
    if meta.get("format") != FORMAT:
        return None
    if meta.get("kind") != kind or kind not in _META_KIND_KEYS:
        return None
    if meta.get("model") != model:
        return None
    current_versions = versions if versions is not None else _current_versions()
    if meta.get("onnxruntime") != current_versions.get("onnxruntime"):
        return None
    current_machine = machine if machine is not None else platform.machine()
    if meta.get("machine") != current_machine:
        return None
    expected_dim = _meta_dim(model, kind)
    if expected_dim is None or meta.get("dim") != expected_dim:
        return None
    snapshot = _cache_refs_snapshot(model)
    if snapshot is not None and meta.get("snapshot") != snapshot:
        return None
    files = meta.get("files")
    if not isinstance(files, dict):
        return None
    for name, size in files.items():
        if not isinstance(name, str):
            return None
        try:
            actual = (directory / name).stat().st_size
        except OSError:
            return None
        if actual != size:
            return None
    return meta


def required_memory_bytes(model: str, weight_size: int | None) -> int:
    if model in LARGE_TEXT_MODELS and weight_size is not None:
        return LARGE_BASE_MEMORY_BYTES + 2 * weight_size
    return SMALL_MEMORY_BYTES


def gate_failure(
    model: str,
    weight_size: int | None,
    *,
    free_disk: int,
    memory_available: int | None,
) -> str | None:
    if free_disk < MIN_DISK_BYTES:
        return (
            f"disk free {free_disk} bytes ({free_disk / GIB:.2f} GiB) is below "
            f"{MIN_DISK_BYTES} bytes ({MIN_DISK_BYTES / GIB:.2f} GiB)"
        )
    required = required_memory_bytes(model, weight_size)
    if memory_available is None:
        return (
            "memory available could not be determined "
            f"(needs {required} bytes / {required / GIB:.2f} GiB)"
        )
    if memory_available < required:
        return (
            f"memory available {memory_available} bytes "
            f"({memory_available / GIB:.2f} GiB) is below {required} bytes "
            f"({required / GIB:.2f} GiB)"
        )
    return None


def remove_artifact_dir(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
