"""The startup task that builds ONNX artifacts, one child per part."""

from __future__ import annotations

import asyncio
import datetime
import importlib.metadata
import json
import logging
import os
import platform
import sys
from pathlib import Path

import app.encoders.probes as probes
import app.encoders.store as store

logger = logging.getLogger(__name__)

CHILD_TIMEOUT = 600
OUTPUT_LINES_LOGGED = 200
SIGLIP_PARTS = ("siglip-text", "siglip-vision")
SIGLIP_FILES = ("text_body.onnx", "tokens.npy", "vision.onnx", "tokenizer.json")


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def free_disk_bytes(path) -> int:
    info = os.statvfs(path)
    return int(info.f_bavail * info.f_frsize)


def _read_text(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError):
        return None


def _parse_int(text: str | None) -> int | None:
    if text is None:
        return None
    value = text.strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_stat_key(text: str | None, key: str) -> int | None:
    if text is None:
        return None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == key:
            return _parse_int(parts[1])
    return None


def _parse_meminfo(text: str | None) -> tuple[int | None, int | None]:
    total = None
    available = None
    if text is None:
        return total, available
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                value = _parse_int(parts[1])
                if value is not None:
                    total = value * 1024
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                value = _parse_int(parts[1])
                if value is not None:
                    available = value * 1024
    return total, available


def _cgroup_limit(text: str | None, host_total: int | None) -> int | None:
    if text is None:
        return None
    stripped = text.strip()
    if not stripped or stripped == "max":
        return None
    limit = _parse_int(stripped)
    if limit is None or limit < 0:
        return None
    if host_total is not None and limit > host_total:
        return None
    return limit


def memory_available_bytes() -> int | None:
    total, available = _parse_meminfo(_read_text("/proc/meminfo"))
    candidates: list[int] = []
    if available is not None:
        candidates.append(available)

    v2_limit = _cgroup_limit(
        _read_text("/sys/fs/cgroup/memory.max"),
        total,
    )
    if v2_limit is not None:
        used = _parse_stat_key(_read_text("/sys/fs/cgroup/memory.stat"), "anon")
        if used is not None:
            candidates.append(v2_limit - used)

    v1_limit = _cgroup_limit(
        _read_text("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        total,
    )
    if v1_limit is not None:
        used = _parse_stat_key(_read_text("/sys/fs/cgroup/memory/memory.stat"), "rss")
        if used is not None:
            candidates.append(v1_limit - used)

    if not candidates:
        return None
    return min(candidates)


def library_versions() -> dict:
    distributions = {
        "onnxruntime": "onnxruntime",
        "torch": "torch",
        "transformers": "transformers",
        "sentence_transformers": "sentence-transformers",
        "onnx": "onnx",
    }
    versions = {}
    for key, distribution in distributions.items():
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
            if key == "onnxruntime":
                try:
                    import onnxruntime

                    versions[key] = getattr(onnxruntime, "__version__", None)
                except Exception:
                    pass
    return versions


async def spawn_child(command: list[str], env: dict[str, str]):
    return await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )


async def stop_child(proc) -> None:
    if proc is None or proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    except ProcessLookupError:
        pass


def _log_child_output(stdout, stderr) -> None:
    def as_text(value) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    lines = (as_text(stdout) + as_text(stderr)).splitlines()[-OUTPUT_LINES_LOGGED:]
    for line in lines:
        logger.debug("ONNX build child: %s", line)


def _parse_outcome(stdout, out_dir: Path, part: str) -> dict | None:
    if stdout:
        text = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else str(stdout)
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except ValueError:
                continue
            if isinstance(parsed, dict) and "outcome" in parsed:
                return parsed
    data = store.read_json(out_dir / f"part-{part}.json")
    if isinstance(data, dict) and "outcome" in data:
        return data
    return None


def _remove_path(path: Path | None) -> None:
    if path is None:
        return
    try:
        store.remove_artifact_dir(path)
    except OSError:
        pass


def _restore_status(model: str, previous: dict | None, root: Path) -> None:
    if previous is None:
        store.delete_status(model, root)
    else:
        store.write_status(model, previous, root)


def _cleanup_leftover_tmp(root: Path) -> None:
    if not root.is_dir():
        return
    for path in root.glob(".tmp-*"):
        store.remove_artifact_dir(path)


async def _run_child(model: str, part: str, out_dir: Path, ctx: dict) -> dict | None:
    command = [
        sys.executable,
        "-m",
        "app.encoders.build",
        "--part",
        part,
        "--model",
        model,
        "--out",
        str(out_dir),
    ]
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    proc = await spawn_child(command, env)
    ctx["proc"] = proc
    timed_out = False
    stdout = b""
    stderr = b""
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=CHILD_TIMEOUT)
    except asyncio.TimeoutError:
        timed_out = True
        await stop_child(proc)
        stdout = b""
        stderr = b""
    finally:
        _log_child_output(stdout, stderr)
    if timed_out:
        return {"outcome": "failed", "reason": "timeout", "lowest_cosine": None}
    if proc.returncode is None:
        try:
            await proc.wait()
        except Exception:
            pass
    outcome = _parse_outcome(stdout, out_dir, part)
    if outcome is not None:
        return outcome
    code = proc.returncode
    if code is None:
        return {"outcome": "failed", "reason": "no readable outcome", "lowest_cosine": None}
    if code < 0:
        return {"outcome": "failed", "reason": f"signal {-code}", "lowest_cosine": None}
    if code > 0:
        return {"outcome": "failed", "reason": f"exit {code}", "lowest_cosine": None}
    return {"outcome": "failed", "reason": "no readable outcome", "lowest_cosine": None}


def _number(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _rejected_reason(outcome: dict, lowest) -> str:
    reason = str(outcome.get("reason") or "").strip()
    if outcome.get("outcome") == "ok" or not reason:
        detail = f"lowest cosine {lowest} below {probes.COSINE_THRESHOLD}"
        return f"{reason}; {detail}" if reason else detail
    return reason


def _install(
    model: str,
    out_dir: Path,
    directory: Path,
    outcome: dict,
    versions: dict,
    root: Path,
) -> None:
    lowest = float(outcome["lowest_cosine"])
    seconds = _number(outcome.get("seconds"))
    build_seconds = seconds if seconds is not None else 0.0
    file_names = ["model.onnx", "tokenizer.json"]
    for extra in ("model.onnx.data", "model.onnx_data"):
        try:
            (out_dir / extra).stat()
        except OSError:
            continue
        file_names.append(extra)
    files = {}
    for name in file_names:
        files[name] = (out_dir / name).stat().st_size
    meta = {
        "format": store.FORMAT,
        "kind": "text",
        "model": model,
        "snapshot": outcome.get("snapshot", ""),
        "onnxruntime": versions.get("onnxruntime"),
        "machine": platform.machine(),
        "files": files,
        "dim": outcome.get("dim"),
        "build_seconds": build_seconds,
        "lowest_cosine": lowest,
        "pooling": outcome.get("pooling"),
        "normalize": outcome.get("normalize", True),
        "max_seq_length": outcome.get("max_seq_length"),
    }
    try:
        (out_dir / "part-text.json").unlink()
    except FileNotFoundError:
        pass
    store.write_json_atomic(out_dir / "meta.json", meta)
    os.replace(out_dir, directory)
    store.delete_status(model, root)
    from app.workers import embedder

    embedder.mark_onnx_ready(model)
    logger.info(
        "ONNX encoder installed for %s: outcome=ok build_seconds=%s lowest_cosine=%s",
        model,
        build_seconds,
        lowest,
    )


def _install_siglip(
    model: str,
    out_dir: Path,
    directory: Path,
    outcomes: dict[str, dict],
    versions: dict,
    root: Path,
) -> None:
    text_outcome = outcomes["siglip-text"]
    vision_outcome = outcomes["siglip-vision"]
    lowest = min(
        float(outcome["lowest_cosine"]) for outcome in outcomes.values()
    )
    build_seconds = 0.0
    for outcome in outcomes.values():
        seconds = _number(outcome.get("seconds"))
        if seconds is not None:
            build_seconds += seconds
    files = {}
    for name in SIGLIP_FILES:
        files[name] = (out_dir / name).stat().st_size
    meta = {
        "format": store.FORMAT,
        "kind": "siglip",
        "model": model,
        "snapshot": text_outcome.get("snapshot")
        or vision_outcome.get("snapshot", ""),
        "onnxruntime": versions.get("onnxruntime"),
        "machine": platform.machine(),
        "files": files,
        "dim": text_outcome.get("dim")
        if text_outcome.get("dim") is not None
        else vision_outcome.get("dim"),
        "build_seconds": build_seconds,
        "lowest_cosine": lowest,
        "max_length": text_outcome.get("max_length"),
        "image_size": vision_outcome.get("image_size"),
        "resample": vision_outcome.get("resample"),
        "mean": list(vision_outcome.get("mean") or []),
        "std": list(vision_outcome.get("std") or []),
    }
    for part in SIGLIP_PARTS:
        try:
            (out_dir / f"part-{part}.json").unlink()
        except FileNotFoundError:
            pass
    store.write_json_atomic(out_dir / "meta.json", meta)
    os.replace(out_dir, directory)
    store.delete_status(model, root)
    from app.workers import clip

    clip.mark_onnx_ready(model)
    logger.info(
        "ONNX encoder installed for %s: outcome=ok build_seconds=%s lowest_cosine=%s",
        model,
        build_seconds,
        lowest,
    )


def _write_outcome_status(
    model: str,
    root: Path,
    state: str,
    reason: str,
    lowest_value: float | None,
    attempts: int,
    versions: dict,
) -> None:
    status = {
        "state": state,
        "reason": reason,
        "lowest_cosine": lowest_value,
        "started": now_iso(),
        "attempts": attempts,
        "versions": versions,
    }
    store.write_status(model, status, root)
    logger.warning("ONNX encoder build %s for %s: %s", state, model, reason)


async def _process_text_model(model: str, root: Path, ctx: dict) -> None:
    if model not in store.TEXT_MODEL_DIMS:
        logger.info("ONNX encoder: unsupported model %s, skipping", model)
        return

    directory = store.artifact_dir(model, root)
    if store.valid_meta(model, "text") is not None:
        store.delete_status(model, root)
        return

    versions = library_versions()
    previous = store.read_status(model, root)
    usable_previous = None
    base_attempts = 0
    if previous is not None and store.status_versions_match(previous, versions):
        state = previous.get("state")
        attempts_value = previous.get("attempts")
        attempts = (
            attempts_value
            if isinstance(attempts_value, int) and not isinstance(attempts_value, bool)
            else 0
        )
        if state == "rejected" or (state in ("failed", "building") and attempts >= 3):
            logger.warning(
                "ONNX encoder for %s will not be retried (state=%s attempts=%s); "
                "delete %s to try again",
                model,
                state,
                attempts,
                store.status_path(model, root),
            )
            return
        if state in ("failed", "building"):
            base_attempts = attempts
            usable_previous = previous

    weight_size = None
    if model in store.LARGE_TEXT_MODELS:
        weight_size = store.cache_weight_size(model)
        if weight_size is None:
            logger.warning("ONNX encoder model %s is not cached: weight file missing", model)
            return

    failure = store.gate_failure(
        model,
        weight_size,
        free_disk=free_disk_bytes(root),
        memory_available=memory_available_bytes(),
    )
    if failure is not None:
        logger.warning("ONNX encoder build for %s skipped by the gate: %s", model, failure)
        return

    store.remove_artifact_dir(directory)
    attempts = base_attempts + 1
    building = {
        "state": "building",
        "reason": "",
        "lowest_cosine": None,
        "started": now_iso(),
        "attempts": attempts,
        "versions": versions,
    }
    out_dir = root / f".tmp-{store.dir_name(model)}-{os.getpid()}"
    ctx["model"] = model
    ctx["root"] = root
    ctx["out"] = out_dir
    ctx["previous"] = usable_previous
    ctx["proc"] = None
    ctx["active"] = True
    store.write_status(model, building, root)

    outcome = await _run_child(model, "text", out_dir, ctx)
    ctx["proc"] = None

    kind = outcome.get("outcome")
    if kind == "not_cached":
        _remove_path(out_dir)
        ctx["out"] = None
        _restore_status(model, usable_previous, root)
        ctx["active"] = False
        logger.warning(
            "ONNX encoder build for %s is not cached: %s",
            model,
            outcome.get("reason", ""),
        )
        return

    lowest = _number(outcome.get("lowest_cosine"))
    if kind == "ok" and lowest is not None and lowest >= probes.COSINE_THRESHOLD:
        _install(model, out_dir, directory, outcome, versions, root)
        ctx["out"] = None
        ctx["active"] = False
        return

    _remove_path(out_dir)
    ctx["out"] = None
    ctx["active"] = False
    if kind == "failed":
        reason = str(outcome.get("reason") or "failed")
        _write_outcome_status(model, root, "failed", reason, lowest, attempts, versions)
        return
    if kind in ("ok", "rejected"):
        reason = _rejected_reason(outcome, outcome.get("lowest_cosine"))
        _write_outcome_status(model, root, "rejected", reason, lowest, attempts, versions)
        return
    reason = f"unknown outcome {kind!r}: {outcome.get('reason', '')}"
    _write_outcome_status(model, root, "failed", reason, lowest, attempts, versions)


async def _process_siglip_model(model: str, root: Path, ctx: dict) -> None:
    if model not in store.SIGLIP_MODEL_DIMS:
        logger.info("ONNX encoder: unsupported model %s, skipping", model)
        return

    directory = store.artifact_dir(model, root)
    if store.valid_meta(model, "siglip") is not None:
        store.delete_status(model, root)
        return

    versions = library_versions()
    previous = store.read_status(model, root)
    usable_previous = None
    base_attempts = 0
    if previous is not None and store.status_versions_match(previous, versions):
        state = previous.get("state")
        attempts_value = previous.get("attempts")
        attempts = (
            attempts_value
            if isinstance(attempts_value, int)
            and not isinstance(attempts_value, bool)
            else 0
        )
        if state == "rejected" or (
            state in ("failed", "building") and attempts >= 3
        ):
            logger.warning(
                "ONNX encoder for %s will not be retried (state=%s attempts=%s); "
                "delete %s to try again",
                model,
                state,
                attempts,
                store.status_path(model, root),
            )
            return
        if state in ("failed", "building"):
            base_attempts = attempts
            usable_previous = previous

    failure = store.gate_failure(
        model,
        None,
        free_disk=free_disk_bytes(root),
        memory_available=memory_available_bytes(),
    )
    if failure is not None:
        logger.warning(
            "ONNX encoder build for %s skipped by the gate: %s", model, failure
        )
        return

    store.remove_artifact_dir(directory)
    attempts = base_attempts + 1
    building = {
        "state": "building",
        "reason": "",
        "lowest_cosine": None,
        "started": now_iso(),
        "attempts": attempts,
        "versions": versions,
    }
    out_dir = root / f".tmp-{store.dir_name(model)}-{os.getpid()}"
    ctx["model"] = model
    ctx["root"] = root
    ctx["out"] = out_dir
    ctx["previous"] = usable_previous
    ctx["proc"] = None
    ctx["active"] = True
    store.write_status(model, building, root)

    outcomes: dict[str, dict] = {}
    for part in SIGLIP_PARTS:
        outcome = await _run_child(model, part, out_dir, ctx)
        ctx["proc"] = None
        outcomes[part] = outcome
        kind = outcome.get("outcome")
        if kind == "not_cached":
            _remove_path(out_dir)
            ctx["out"] = None
            _restore_status(model, usable_previous, root)
            ctx["active"] = False
            logger.warning(
                "ONNX encoder build for %s is not cached: %s",
                model,
                outcome.get("reason", ""),
            )
            return
        lowest = _number(outcome.get("lowest_cosine"))
        if (
            kind == "ok"
            and lowest is not None
            and lowest >= probes.COSINE_THRESHOLD
        ):
            continue
        _remove_path(out_dir)
        ctx["out"] = None
        ctx["active"] = False
        if kind == "failed":
            reason = str(outcome.get("reason") or "failed")
            _write_outcome_status(
                model, root, "failed", reason, lowest, attempts, versions
            )
            return
        if kind in ("ok", "rejected"):
            reason = _rejected_reason(outcome, outcome.get("lowest_cosine"))
            _write_outcome_status(
                model, root, "rejected", reason, lowest, attempts, versions
            )
            return
        reason = f"unknown outcome {kind!r}: {outcome.get('reason', '')}"
        _write_outcome_status(
            model, root, "failed", reason, lowest, attempts, versions
        )
        return

    _install_siglip(model, out_dir, directory, outcomes, versions, root)
    ctx["out"] = None
    ctx["active"] = False


async def _cleanup_context(ctx: dict) -> None:
    proc = ctx.get("proc")
    if proc is not None:
        await stop_child(proc)
    ctx["proc"] = None
    out_dir = ctx.get("out")
    if out_dir is not None:
        _remove_path(out_dir)
        ctx["out"] = None
    if ctx.get("active"):
        model = ctx.get("model")
        root = ctx.get("root")
        if model is not None and root is not None:
            try:
                _restore_status(model, ctx.get("previous"), root)
            except OSError:
                logger.exception("Failed to restore ONNX build status for %s", model)
        ctx["active"] = False


async def run_startup() -> None:
    root = store.onnx_root()
    ctx: dict = {
        "model": None,
        "root": root,
        "out": None,
        "previous": None,
        "proc": None,
        "active": False,
    }
    lock = None
    try:
        lock = store.acquire_lock(root)
        if lock is None:
            logger.info("ONNX encoder build lock is held by another process; skipping this pass")
            return
        _cleanup_leftover_tmp(root)
        import app.config as config

        models = config.settings.models
        await _process_text_model(models.text_embedding, root, ctx)
        await _process_siglip_model(models.clip, root, ctx)
    except Exception:
        logger.exception("ONNX encoder build task failed")
    finally:
        await _cleanup_context(ctx)
        store.release_lock(lock)
