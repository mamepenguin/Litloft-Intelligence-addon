"""SPEC-ADDON-221 item 1 (build), item 2 (failures), item 3 (states) and I4 to I8 through
``main.lifespan``: the startup task, its build children (replaced at
``asyncio.create_subprocess_exec``), the files it leaves, and the paths calls take
afterwards."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import platform
import re
import sqlite3
import threading
import time

import numpy as np
import pytest

from tests.onnx_encoder_doubles import (
    DEFAULT_CLIP,
    DIMS,
    GIB,
    GRANITE_97M,
    GRANITE_311M,
    ORT_VERSION,
    RURI_30M,
    RURI_130M,
    RURI_310M,
    SNAPSHOT,
    VERSION_KEYS,
    FakeTorchModel,
    child_exits,
    child_gated,
    child_hangs,
    child_writes_outcome,
    cosine,
    dir_name,
    hf_folder,
    reference_vector,
    served,  # noqa: F401
    torch_vector,
    world,  # noqa: F401
)
from tests.vec_partition_db import search_index  # noqa: F401

MODEL = GRANITE_97M
NAME = dir_name(MODEL)


def _is_clip_note(record: logging.LogRecord) -> bool:
    msg = record.getMessage()
    return record.levelno == logging.INFO and (DEFAULT_CLIP in msg or "clip" in msg.lower())


async def _finished(world, *, extra=lambda: True) -> None:
    """The pass has reached ``models.clip`` (skipped in this phase) and released the lock."""
    assert await world.until(
        lambda: (world.root / ".lock").exists()
        and any(_is_clip_note(r) for r in world.caplog.records)
        and extra()
    ), "the pass never reached models.clip (no INFO about it, or no .lock under onnx/1)"
    assert await world.until(
        lambda: world.lock_is_free() and all(c.proc.returncode is not None for c in world.spawned)
    ), "the lock was not released or a child is still running"
    await asyncio.sleep(0.1)


async def _run_pass(world, **kw) -> None:
    async with world.running():
        await _finished(world, **kw)


def _prepare(world, model=MODEL, *, hf=True):
    world.configure(model=model)
    if hf:
        world.add_hf_model(model)


def _without_lock(tree: dict) -> dict:
    return {k: v for k, v in tree.items() if k != ".lock"}


def _only_lock(world) -> bool:
    return not world.root.exists() or sorted(p.name for p in world.root.iterdir()) in ([], [".lock"])


# --- build, the normal flow ---------------------------------------------------------------


async def test_spec_addon_221_item1_a_call_during_the_build_is_answered_by_torch_and_the_next_one_by_onnx(served):  # noqa: F811
    w = served
    _prepare(w)
    gate = threading.Event()
    w.behaviour = child_gated(gate, child_writes_outcome())

    async with w.running():
        assert await w.until(lambda: len(w.spawned) == 1)
        started = time.monotonic()
        assert await asyncio.to_thread(w.backend_of_call) == "torch"
        assert time.monotonic() - started < 5
        assert not w.artifact_dir(MODEL).exists()

        gate.set()
        assert await w.until(w.artifact_dir(MODEL).is_dir)
        deadline = time.monotonic() + 5
        backend = "torch"
        while backend != "onnx" and time.monotonic() < deadline:
            backend = await asyncio.to_thread(w.backend_of_call)
            await asyncio.sleep(0.05)
        assert backend == "onnx"
        await _finished(w)

    assert w.embedder()._model is None
    assert len(w.ort.created) == 1


async def test_spec_addon_221_item1_the_child_is_started_with_the_documented_command_and_environment(served):  # noqa: F811
    w = served
    _prepare(w)

    await _run_pass(w)

    assert len(w.spawned) == 1
    call = w.spawned[0]
    assert call.module == "app.encoders.build"
    assert call.flags["--part"] == "text"
    assert call.flags["--model"] == MODEL
    assert call.out.parent == w.root
    assert call.out.name.startswith(f".tmp-{NAME}-")
    assert call.env.get("HF_HUB_OFFLINE") == "1"


async def test_spec_addon_221_item1_the_status_is_building_with_the_next_attempt_while_the_child_runs(served):  # noqa: F811
    w = served
    _prepare(w)
    w.write_status(MODEL, "failed", 1)

    await _run_pass(w)

    status = w.spawned[0].status_at_spawn
    assert status["state"] == "building"
    assert status["attempts"] == 2
    assert {k.replace("-", "_"): v for k, v in status["versions"].items()} == w.current_versions()
    datetime.datetime.fromisoformat(status["started"])
    assert set(status) >= {"state", "reason", "lowest_cosine", "started", "attempts", "versions"}


async def test_spec_addon_221_item1_a_successful_build_installs_a_directory_with_the_merged_meta_json(served):  # noqa: F811
    w = served
    _prepare(w)
    w.behaviour = child_writes_outcome(lowest_cosine=0.999995)

    await _run_pass(w)

    directory = w.artifact_dir(MODEL)
    assert sorted(p.name for p in directory.iterdir()) == ["meta.json", "model.onnx", "tokenizer.json"]
    meta = json.loads((directory / "meta.json").read_text())
    assert meta["format"] == 1
    assert meta["kind"] == "text"
    assert meta["model"] == MODEL
    assert meta["snapshot"] == SNAPSHOT
    assert meta["onnxruntime"] == ORT_VERSION
    assert meta["machine"] == platform.machine()
    assert meta["dim"] == DIMS[MODEL]
    assert meta["pooling"] == "cls"
    assert meta["normalize"] is True
    assert meta["max_seq_length"] == 512
    assert meta["lowest_cosine"] == 0.999995
    assert isinstance(meta["build_seconds"], (int, float))
    assert {"model.onnx", "tokenizer.json"} <= set(meta["files"])
    for name, size in meta["files"].items():
        assert (directory / name).stat().st_size == size
    assert w.read_status(MODEL) is None
    assert w.leftovers() == []
    assert w.lock_is_free()


async def test_spec_addon_221_item1_the_installed_directory_is_what_the_encoders_then_read(served):  # noqa: F811
    w = served
    _prepare(w)

    await _run_pass(w)
    w.restart_process()
    w.configure(model=MODEL)

    out = w.embedder().embed_texts(["猫が走っている"])
    assert cosine(out[0], reference_vector("猫が走っている", hidden=DIMS[MODEL], pooling="cls")) >= 0.99999
    assert FakeTorchModel.constructed == []


async def test_spec_addon_221_item1_the_install_is_logged_once_with_the_outcome(served, caplog):  # noqa: F811
    w = served
    _prepare(w)
    w.behaviour = child_writes_outcome(lowest_cosine=0.999995)

    await _run_pass(w)

    notes = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO
        and (MODEL in r.getMessage() or NAME in r.getMessage())
        and "cosine" in r.getMessage().lower()
    ]
    assert len(notes) == 1


async def test_spec_addon_221_item1_leftover_tmp_directories_are_deleted_and_nothing_else_is_touched(served):  # noqa: F811
    w = served
    _prepare(w)
    w.root.mkdir(parents=True)
    (w.root / ".tmp-old-1").mkdir()
    (w.root / ".tmp-old-1" / "model.onnx").write_bytes(b"x")
    (w.root / ".tmp-other-2").mkdir()
    other = w.write_artifact(RURI_30M)
    w.write_status(RURI_130M, "rejected", 1)
    untouched = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in [*other.iterdir(), w.status_path(RURI_130M)]}
    hf_before = w.tree(w.cache / hf_folder(MODEL))

    await _run_pass(w)

    assert w.leftovers() == []
    assert w.artifact_dir(MODEL).is_dir()
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in untouched} == untouched
    assert w.tree(w.cache / hf_folder(MODEL)) == hf_before


async def test_spec_addon_221_item1_a_phase_with_text_only_starts_no_child_for_models_clip(served):  # noqa: F811
    w = served
    _prepare(w)

    await _run_pass(w)

    assert [c.part for c in w.spawned] == ["text"]
    assert any(_is_clip_note(r) for r in w.caplog.records)


# --- rule 2.1 and 2.2 ----------------------------------------------------------------------


async def test_spec_addon_221_rule_2_1_an_unsupported_model_is_skipped_by_name_with_nothing_written(served):  # noqa: F811
    w = served
    other = "sentence-transformers/all-MiniLM-L6-v2"
    w.configure(model=other)
    w.add_hf_model(other)

    async with w.running():
        assert await w.until(lambda: any(r.levelno == logging.INFO and other in r.getMessage() for r in w.caplog.records))
        await _finished(w)

    assert w.spawned == []
    assert _only_lock(w)


async def test_spec_addon_221_rule_2_2_a_ready_directory_is_left_alone_and_the_status_beside_it_is_deleted(served):  # noqa: F811
    w = served
    w.configure(model=MODEL)
    w.ready_model(MODEL)
    w.write_status(MODEL, "failed", 2)
    directory = w.artifact_dir(MODEL)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}
    inode = directory.stat().st_ino

    await _run_pass(w, extra=lambda: not w.status_path(MODEL).exists())

    assert w.spawned == []
    assert not w.status_path(MODEL).exists()
    assert directory.stat().st_ino == inode
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()} == before


async def test_spec_addon_221_i4_a_ready_artifact_leaves_the_same_tables_and_rows_as_the_setting_off(served, search_index):  # noqa: F811
    w = served
    w.configure(model=MODEL, onnx_encoders=False)
    w.ready_model(MODEL)
    vector = np.random.default_rng(5).standard_normal(search_index.dim("vec_text")).astype(np.float32)
    search_index.add_file("vid1")
    search_index.add_embedding("t0", "vid1", "whisper", "vec_text")
    search_index.put_vector("vec_text", "t0", vector)

    def dump():
        con = sqlite3.connect(f"file:{search_index.path}?mode=ro", uri=True)
        try:
            schema = sorted(con.execute("select type, name, sql from sqlite_master").fetchall(), key=str)
            counts = {}
            for (name,) in con.execute("select name from sqlite_master where type='table'").fetchall():
                if name.startswith(("vec_", "sqlite_")) or "_vec" in name:
                    continue
                try:
                    counts[name] = con.execute(f'select count(*) from "{name}"').fetchone()[0]
                except sqlite3.Error:
                    continue
        finally:
            con.close()
        return schema, counts, search_index.keyed("vec_text")

    async with w.running():
        await asyncio.sleep(0.3)
    off = dump()
    assert off[2].get("t0", (None,))[0] == "whisper"
    assert w.ort.created == []

    w.restart_process()
    w.configure(model=MODEL, onnx_encoders=True)
    async with w.running():
        await _finished(w)
        assert await asyncio.to_thread(w.backend_of_call) == "onnx"
    on = dump()

    assert on == off


# --- rule 2.3 -------------------------------------------------------------------------------


NO_RETRY = [("rejected", 1), ("rejected", 2), ("failed", 3), ("failed", 5), ("building", 3), ("building", 4)]


@pytest.mark.parametrize(("state", "attempts"), NO_RETRY)
async def test_spec_addon_221_rule_2_3_a_status_that_is_not_to_be_retried_stops_the_model_with_one_warning(  # noqa: F811
    served, state, attempts,
):
    w = served
    _prepare(w)
    path = w.write_status(MODEL, state, attempts)
    before = path.read_bytes()

    await _run_pass(w)

    warnings = [
        r.getMessage()
        for r in w.caplog.records
        if r.levelno == logging.WARNING and any(k in r.getMessage() for k in (MODEL, NAME, "status"))
    ]
    assert len(warnings) == 1
    assert "delete" in warnings[0].lower() or ".status.json" in warnings[0]
    assert w.spawned == []
    assert path.read_bytes() == before
    assert not w.artifact_dir(MODEL).exists()


RETRY = [("failed", 0), ("failed", 1), ("failed", 2), ("building", 1), ("building", 2)]


@pytest.mark.parametrize(("state", "attempts"), RETRY)
async def test_spec_addon_221_rule_2_3_a_failed_status_below_three_attempts_is_built_again_with_one_more(  # noqa: F811
    served, state, attempts,
):
    w = served
    _prepare(w)
    w.write_status(MODEL, state, attempts)

    await _run_pass(w)

    assert len(w.spawned) == 1
    assert w.spawned[0].status_at_spawn["attempts"] == attempts + 1
    assert w.artifact_dir(MODEL).is_dir()


@pytest.mark.parametrize("key", VERSION_KEYS)
async def test_spec_addon_221_i8_a_changed_library_version_reads_the_status_as_absent(served, key):  # noqa: F811
    w = served
    _prepare(w)
    w.write_status(MODEL, "rejected", 3)
    w.set_versions(**{key: "99.0.0"})

    await _run_pass(w)

    assert len(w.spawned) == 1
    assert w.spawned[0].status_at_spawn["attempts"] == 1
    assert w.artifact_dir(MODEL).is_dir()


async def test_spec_addon_221_item2_a_torn_status_file_is_read_as_absent(served):  # noqa: F811
    w = served
    _prepare(w)
    w.root.mkdir(parents=True)
    w.status_path(MODEL).write_text('{"state": "rejec')

    await _run_pass(w)

    assert len(w.spawned) == 1
    assert w.spawned[0].status_at_spawn["attempts"] == 1


async def test_spec_addon_221_i8_three_failed_starts_stop_the_retries_until_a_version_changes(served):  # noqa: F811
    w = served
    _prepare(w)
    w.behaviour = child_writes_outcome("failed", files=False, reason="export raised")

    for start in range(3):
        await _run_pass(w)
        assert len(w.spawned) == start + 1
        assert w.read_status(MODEL)["attempts"] == start + 1
        w.restart_process()
        w.configure(model=MODEL)

    await _run_pass(w)
    assert len(w.spawned) == 3
    assert w.read_status(MODEL)["state"] == "failed"

    w.restart_process()
    w.configure(model=MODEL)
    w.set_versions(transformers="9.9.9")
    w.behaviour = child_writes_outcome()
    await _run_pass(w)
    assert len(w.spawned) == 4
    assert w.artifact_dir(MODEL).is_dir()


# --- rule 2.5 ----------------------------------------------------------------------------------


async def test_spec_addon_221_rule_2_5_a_directory_that_is_not_valid_is_deleted_and_built_again(served):  # noqa: F811
    w = served
    w.configure(model=MODEL)
    old = w.ready_model(MODEL)
    (old / "meta.json").unlink()
    (old / "stale.bin").write_bytes(b"left over")

    await _run_pass(w)

    assert len(w.spawned) == 1
    assert w.spawned[0].status_at_spawn["attempts"] == 1
    assert not (w.artifact_dir(MODEL) / "stale.bin").exists()
    assert (w.artifact_dir(MODEL) / "meta.json").is_file()


# --- rule 2.4: the gate -------------------------------------------------------------------------


def _set_memory_available(w, value):
    w.set_memory(available=value)


GATE_REFUSED = {
    "memory below 3.5 GiB": lambda w: w.set_memory(available=int(3.5 * GIB) - 1024),
    "disk below 4 GiB": lambda w: w.set_disk(4 * GIB - 4096),
    "no MemAvailable and no cgroup": lambda w: w.set_memory(available=None),
    "cgroup v2 limit leaves too little": lambda w: w.set_memory(cgroup2=(8 * GIB, 5 * GIB)),
    "cgroup v2 limit leaves 1 KiB less than 3.5 GiB": lambda w: w.set_memory(
        cgroup2=(8 * GIB, int(4.5 * GIB) + 1024)
    ),
    "a cgroup limit of max does not lift a low MemAvailable": lambda w: w.set_memory(
        available=3 * GIB, cgroup2=(None, 0)
    ),
    "cgroup v1 limit leaves too little": lambda w: w.set_memory(cgroup1=(8 * GIB, 5 * GIB)),
}
GATE_ADMITTED = {
    "memory exactly 3.5 GiB": lambda w: w.set_memory(available=int(3.5 * GIB)),
    "disk exactly 4 GiB": lambda w: w.set_disk(4 * GIB),
    "cgroup v2 limit leaves exactly 3.5 GiB": lambda w: w.set_memory(cgroup2=(8 * GIB, int(4.5 * GIB))),
    "a cgroup limit of max is no limit": lambda w: w.set_memory(cgroup2=(None, 0)),
    "cgroup v2 without anon falls back to MemAvailable": lambda w: w.set_memory(cgroup2=(8 * GIB, None)),
    "cgroup v1 limit leaves exactly 3.5 GiB": lambda w: w.set_memory(cgroup1=(8 * GIB, int(4.5 * GIB))),
}


@pytest.mark.parametrize("case", list(GATE_REFUSED), ids=list(GATE_REFUSED))
async def test_spec_addon_221_rule_2_4_a_gate_that_fails_writes_nothing_and_the_next_start_tries_again(served, case):  # noqa: F811
    w = served
    _prepare(w)
    w.root.mkdir(parents=True)
    (w.root / ".tmp-old-1").mkdir()
    GATE_REFUSED[case](w)

    async with w.running():
        assert await w.until(lambda: any(r.levelno == logging.WARNING for r in w.caplog.records))
        await _finished(w)

    assert w.spawned == []
    assert sorted(p.name for p in w.root.iterdir() if p.name != ".lock") == []
    assert w.read_status(MODEL) is None

    w.restart_process()
    w.configure(model=MODEL)
    w.set_memory()
    w.set_disk(100 * GIB)
    await _run_pass(w)

    assert len(w.spawned) == 1
    assert w.artifact_dir(MODEL).is_dir()


@pytest.mark.parametrize("case", list(GATE_ADMITTED), ids=list(GATE_ADMITTED))
async def test_spec_addon_221_rule_2_4_a_gate_at_its_figure_admits_the_build(served, case):  # noqa: F811
    w = served
    _prepare(w)
    GATE_ADMITTED[case](w)

    await _run_pass(w)

    assert len(w.spawned) == 1
    assert w.artifact_dir(MODEL).is_dir()


@pytest.mark.parametrize("model", [RURI_130M, RURI_310M, GRANITE_311M])
async def test_spec_addon_221_item3_a_large_model_needs_3_gib_plus_twice_its_weight_file(served, model):  # noqa: F811
    w = served
    w.configure(model=model)
    w.add_hf_model(model, weights={"model.safetensors": GIB // 2})
    w.set_memory(available=4 * GIB - 1024)

    async with w.running():
        assert await w.until(lambda: any(r.levelno == logging.WARNING for r in w.caplog.records))
        await _finished(w)
    assert w.spawned == []
    assert w.read_status(model) is None

    w.restart_process()
    w.configure(model=model)
    w.set_memory(available=4 * GIB)
    await _run_pass(w)

    assert len(w.spawned) == 1
    assert w.artifact_dir(model).is_dir()


async def test_spec_addon_221_item3_the_weight_figure_is_the_safetensors_file_else_pytorch_model_bin(served):  # noqa: F811
    w = served
    w.configure(model=RURI_130M)
    w.add_hf_model(RURI_130M, weights={"model.safetensors": GIB // 2, "pytorch_model.bin": 4 * GIB})
    w.set_memory(available=4 * GIB)
    await _run_pass(w)
    assert len(w.spawned) == 1

    w.restart_process()
    w.spawned.clear()
    w.configure(model=RURI_310M)
    w.add_hf_model(RURI_310M, weights={"pytorch_model.bin": GIB // 4})
    w.set_memory(available=int(3.5 * GIB))
    await _run_pass(w)
    assert len(w.spawned) == 1


async def test_spec_addon_221_item1_a_large_model_whose_weight_file_is_not_cached_is_skipped_with_a_warning(served):  # noqa: F811
    w = served
    w.configure(model=RURI_130M)
    w.add_hf_model(RURI_130M)

    async with w.running():
        assert await w.until(lambda: any("not cached" in r.getMessage().lower() for r in w.caplog.records))
        await _finished(w)

    assert w.spawned == []
    assert _only_lock(w)
    warned = [r for r in w.caplog.records if "not cached" in r.getMessage().lower()]
    assert all(r.levelno == logging.WARNING for r in warned)


async def test_spec_addon_221_item1_a_small_model_is_built_without_a_weight_file_in_the_cache(served):  # noqa: F811
    w = served
    w.configure(model=MODEL)

    await _run_pass(w)

    assert len(w.spawned) == 1


# --- how a build ends -----------------------------------------------------------------------------

ENDINGS = {
    "failed outcome": (child_writes_outcome("failed", files=False, reason="export raised"), "failed", "export raised"),
    "rejected outcome": (
        child_writes_outcome("rejected", reason="probe 11 below", lowest_cosine=0.97),
        "rejected",
        "probe 11",
    ),
    "ok outcome with a probe below the line": (
        child_writes_outcome("ok", reason="probe 6", lowest_cosine=0.999989),
        "rejected",
        "",
    ),
    "exit code 3 without an outcome": (child_exits(3), "failed", "exit 3"),
    "killed by signal 9": (child_exits(-9), "failed", "signal 9"),
    "exit 0 without an outcome": (child_exits(0), "failed", "no readable outcome"),
}


@pytest.mark.parametrize("case", list(ENDINGS), ids=list(ENDINGS))
async def test_spec_addon_221_item1_a_build_that_does_not_end_ok_installs_nothing_and_writes_the_status(served, case):  # noqa: F811
    w = served
    _prepare(w)
    behaviour, state, reason = ENDINGS[case]
    w.behaviour = behaviour

    await _run_pass(w)

    assert not w.artifact_dir(MODEL).exists()
    assert w.leftovers() == []
    status = w.read_status(MODEL)
    assert status["state"] == state
    assert status["attempts"] == 1
    assert reason in status["reason"]
    if state == "rejected":
        assert status["lowest_cosine"] is not None and status["lowest_cosine"] < 0.99999
    warnings = [r.getMessage() for r in w.caplog.records if r.levelno == logging.WARNING]
    assert any(reason in m for m in warnings)
    assert w.lock_is_free()


async def test_spec_addon_221_item1_a_rejected_status_keeps_the_probe_cosine(served):  # noqa: F811
    w = served
    _prepare(w)
    w.behaviour = child_writes_outcome("rejected", reason="probe 3", lowest_cosine=0.97)

    await _run_pass(w)

    assert w.read_status(MODEL)["lowest_cosine"] == 0.97


@pytest.mark.parametrize(
    ("lowest", "installed"),
    [(0.99999, True), (1.0, True), (0.9999899, False), (0.0, False)],
)
async def test_spec_addon_221_i1_the_line_is_a_cosine_of_at_least_0_99999_whatever_the_child_says(served, lowest, installed):  # noqa: F811
    w = served
    _prepare(w)
    w.behaviour = child_writes_outcome("ok", lowest_cosine=lowest)

    await _run_pass(w)

    assert w.artifact_dir(MODEL).is_dir() is installed
    assert (w.read_status(MODEL) is None) is installed
    if not installed:
        assert w.read_status(MODEL)["state"] == "rejected"


async def test_spec_addon_221_item1_a_model_that_is_not_cached_is_not_counted_as_an_attempt(served):  # noqa: F811
    w = served
    _prepare(w, hf=False)
    w.behaviour = child_writes_outcome("not_cached", files=False, reason="offline load failed")

    await _run_pass(w)

    assert w.spawned[0].status_at_spawn["attempts"] == 1
    assert w.read_status(MODEL) is None
    assert w.leftovers() == []
    assert not w.artifact_dir(MODEL).exists()
    assert any(r.levelno == logging.WARNING for r in w.caplog.records)


async def test_spec_addon_221_item1_a_not_cached_build_restores_the_attempts_it_had(served):  # noqa: F811
    w = served
    _prepare(w, hf=False)
    w.write_status(MODEL, "failed", 2)
    w.behaviour = child_writes_outcome("not_cached", files=False, reason="offline load failed")

    await _run_pass(w)

    assert w.spawned[0].status_at_spawn["attempts"] == 3
    assert w.read_status(MODEL)["attempts"] == 2


async def test_spec_addon_221_item1_a_child_over_600_seconds_is_stopped_and_the_build_failed_with_timeout(served):  # noqa: F811
    w = served
    _prepare(w)
    w.shrink_timeouts()
    w.behaviour = child_hangs

    await _run_pass(w)

    assert w.timeouts
    assert all(300 < t <= 600 for t in w.timeouts)
    assert w.spawned[0].proc.stopped_by_runner
    assert w.read_status(MODEL)["state"] == "failed"
    assert "timeout" in w.read_status(MODEL)["reason"]
    assert w.leftovers() == []
    assert not w.artifact_dir(MODEL).exists()


# --- the setting and the lock -----------------------------------------------------------------------


async def test_spec_addon_221_item2_with_the_setting_off_there_is_no_task_and_calls_take_torch(served):  # noqa: F811
    w = served
    w.configure(model=MODEL, onnx_encoders=False)
    w.add_hf_model(MODEL)

    async with w.running():
        await asyncio.sleep(0.5)
        assert await asyncio.to_thread(w.backend_of_call) == "torch"

    assert w.spawned == []
    assert not w.root.exists()

    w.restart_process()
    w.configure(model=MODEL, onnx_encoders=True)
    await _run_pass(w)
    assert len(w.spawned) == 1


async def test_spec_addon_221_item1_a_process_that_cannot_take_the_lock_changes_nothing_and_uses_a_valid_directory(served):  # noqa: F811
    w = served
    w.configure(model=MODEL)
    w.ready_model(MODEL)
    (w.root / ".tmp-theirs-1").mkdir()
    status = w.write_status(RURI_30M, "failed", 1)
    before_status = status.read_bytes()

    with w.holding_lock():
        before = _without_lock(w.tree(w.root))
        async with w.running():
            await asyncio.sleep(0.6)
            assert await asyncio.to_thread(w.backend_of_call) == "onnx"

    lines = [
        r
        for r in w.caplog.records
        if r.levelno == logging.INFO and re.search(r"\block\b", r.getMessage().lower())
    ]
    assert len(lines) == 1
    assert w.spawned == []
    assert _without_lock(w.tree(w.root)) == before
    assert status.read_bytes() == before_status


async def test_spec_addon_221_item1_a_process_that_cannot_take_the_lock_stays_on_torch_for_a_model_without_a_directory(served):  # noqa: F811
    w = served
    _prepare(w)

    with w.holding_lock():
        async with w.running():
            await asyncio.sleep(0.6)
            assert await asyncio.to_thread(w.backend_of_call) == "torch"
    assert w.spawned == []
    assert not w.artifact_dir(MODEL).exists()

    async with w.running():
        await _finished(w)
    assert len(w.spawned) == 1


# --- shutdown and a task that raises (I7b) ---------------------------------------------------------------


async def test_spec_addon_221_i7b_a_clean_shutdown_stops_the_child_and_leaves_no_trace_of_the_attempt(served):  # noqa: F811
    w = served
    _prepare(w)
    w.behaviour = child_hangs

    async with w.running():
        assert await w.until(lambda: len(w.spawned) == 1)
        assert w.read_status(MODEL)["state"] == "building"

    proc = w.spawned[0].proc
    assert proc.stopped_by_runner
    assert w.leftovers() == []
    assert w.read_status(MODEL) is None
    assert not w.artifact_dir(MODEL).exists()
    assert w.lock_is_free()


async def test_spec_addon_221_i7b_a_clean_shutdown_restores_the_attempts_the_status_had(served):  # noqa: F811
    w = served
    _prepare(w)
    w.write_status(MODEL, "failed", 1)
    w.behaviour = child_hangs

    async with w.running():
        assert await w.until(lambda: len(w.spawned) == 1)
        assert w.read_status(MODEL)["attempts"] == 2

    status = w.read_status(MODEL)
    assert status["attempts"] == 1
    assert status["state"] == "failed"
    assert w.leftovers() == []
    assert w.lock_is_free()


async def test_spec_addon_221_i7b_a_task_that_raises_is_logged_with_a_traceback_and_leaves_nothing_behind(served):  # noqa: F811
    w = served
    _prepare(w)
    w.spawn_error = OSError("cannot spawn")

    async with w.running():
        assert await w.until(lambda: any(r.levelno == logging.ERROR and r.exc_info for r in w.caplog.records))
        assert await w.until(w.lock_is_free)
        assert await asyncio.to_thread(w.backend_of_call) == "torch"

    assert w.leftovers() == []
    assert w.read_status(MODEL) is None
    assert not w.artifact_dir(MODEL).exists()
    assert w.lock_is_free()


async def test_spec_addon_221_i6_startup_completes_and_the_loop_keeps_running_while_a_build_hangs(served):  # noqa: F811
    w = served
    _prepare(w)
    w.behaviour = child_hangs
    ticks: list[float] = []

    async def ticker():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.02)

    task = asyncio.create_task(ticker())
    try:
        async with w.running():
            assert await w.until(lambda: len(w.spawned) == 1)
            mark = len(ticks)
            await asyncio.sleep(0.5)
            assert len(ticks) - mark >= 10
            assert await asyncio.to_thread(w.backend_of_call) == "torch"
    finally:
        task.cancel()


# --- the switch (item 12, I9) -------------------------------------------------------------------------------


async def test_spec_addon_221_item12_the_switch_waits_for_a_torch_load_in_flight_and_no_torch_model_is_left(served):  # noqa: F811
    w = served
    _prepare(w)
    gate = threading.Event()
    w.behaviour = child_gated(gate, child_writes_outcome())
    FakeTorchModel.ctor_entered = threading.Event()
    FakeTorchModel.block_ctor = release = threading.Event()
    first: list = []
    second: list = []

    async with w.running():
        assert await w.until(lambda: len(w.spawned) == 1)
        loader = threading.Thread(target=lambda: first.append(w.embedder().embed_texts(["a"])))
        loader.start()
        assert await asyncio.to_thread(FakeTorchModel.ctor_entered.wait, 10)

        gate.set()
        assert await w.until(w.artifact_dir(MODEL).is_dir)
        await asyncio.sleep(0.3)
        switcher = threading.Thread(target=lambda: second.append(w.embedder().embed_texts(["b"])))
        switcher.start()
        await asyncio.sleep(0.5)
        assert second == []

        release.set()
        await asyncio.to_thread(loader.join, 10)
        await asyncio.to_thread(switcher.join, 10)
        await _finished(w)

    assert len(FakeTorchModel.constructed) == 1
    assert cosine(first[0][0], torch_vector(DIMS[MODEL])) > 0.999
    assert cosine(second[0][0], reference_vector("b", hidden=DIMS[MODEL], pooling="cls")) >= 0.99999
    assert w.embedder()._model is None
    assert len(w.ort.created) == 1


async def test_spec_addon_221_item12_a_torch_call_in_flight_finishes_when_the_encoder_switches(served):  # noqa: F811
    w = served
    _prepare(w)
    gate = threading.Event()
    w.behaviour = child_gated(gate, child_writes_outcome())
    first: list = []
    errors: list = []

    async with w.running():
        assert await w.until(lambda: len(w.spawned) == 1)
        assert await asyncio.to_thread(w.backend_of_call) == "torch"
        FakeTorchModel.encode_entered = threading.Event()
        FakeTorchModel.block_encode = release = threading.Event()

        def inflight():
            try:
                first.append(w.embedder().embed_texts(["slow"]))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        slow = threading.Thread(target=inflight)
        slow.start()
        assert await asyncio.to_thread(FakeTorchModel.encode_entered.wait, 10)

        gate.set()
        assert await w.until(w.artifact_dir(MODEL).is_dir)
        await asyncio.sleep(0.3)
        out = await asyncio.to_thread(w.embedder().embed_texts, ["fast"])
        assert cosine(out[0], reference_vector("fast", hidden=DIMS[MODEL], pooling="cls")) >= 0.99999
        assert w.embedder()._model is None

        release.set()
        await asyncio.to_thread(slow.join, 10)
        await _finished(w)

    assert errors == []
    assert cosine(first[0][0], torch_vector(DIMS[MODEL])) > 0.999
