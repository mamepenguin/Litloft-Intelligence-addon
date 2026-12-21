"""SPEC-ADDON-222 item 1 (the ``models.clip`` pass), item 2 (failures), item 3 (states) and
I1, I4 to I8 for the SigLIP artifact, through ``main.lifespan``: the startup task, its build
children (replaced at ``asyncio.create_subprocess_exec``), the files it leaves, and the path
calls take afterwards."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import platform
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from tests.onnx_encoder_doubles import (
    GIB,
    GRANITE_97M,
    ORT_VERSION,
    SNAPSHOT,
    VERSION_KEYS,
    child_exits,
    child_gated,
    child_hangs,
    cosine,
    dir_name,
    hf_folder,
)
from tests.onnx_siglip_doubles import (
    BREAKAGES,
    IMAGE_SIZE,
    MAX_LENGTH,
    MEAN,
    OPEN_CLIP,
    RESAMPLE,
    SIG,
    SIG_B,
    SIGLIP_DIR_LISTING,
    SIGLIP_FILES,
    STD,
    TEXT_PART,
    UNLISTED_SIGLIP,
    VISION_PART,
    by_part,
    clip_dim,
    configure,
    observed,
    pass_done,
    prepare,
    ready_siglip,
    restart,
    run_pass,
    served_sig,  # noqa: F401
    sig,  # noqa: F401
    siglip_child,
    text_call,
    text_vector_is_reference,
    write_siglip_artifact,
    world,  # noqa: F401
)
from tests.vec_partition_db import search_index  # noqa: F401

from app.workers import clip as _clip_module

SIGLIP_IDS = [m for m in _clip_module._CLIP_DIMS if "siglip" in m]
MODEL = SIG
NAME = dir_name(MODEL)
BOTH = [TEXT_PART, VISION_PART]


def _only_lock(w) -> bool:
    return not w.root.exists() or sorted(p.name for p in w.root.iterdir()) in ([], [".lock"])


def _without_lock(tree: dict) -> dict:
    return {k: v for k, v in tree.items() if k != ".lock"}


def _warnings(w, *needles) -> list[str]:
    return [m for m in (r.getMessage() for r in w.caplog.records if r.levelno == logging.WARNING) if all(n in m for n in needles)]


# --- item 1: the pass over models.clip --------------------------------------------------------


async def test_spec_addon_222_item1_models_clip_is_built_by_two_children_one_after_the_other_into_one_tmp(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = observed(w, by_part({}))

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    first, second = w.spawned
    for call in w.spawned:
        assert call.module == "app.encoders.build"
        assert call.flags["--model"] == MODEL
        assert call.out.parent == w.root
        assert call.out.name.startswith(f".tmp-{NAME}-")
        assert call.env.get("HF_HUB_OFFLINE") == "1"
        assert call.dir_existed is False
    assert first.out == second.out
    assert second.previous_done is True


@pytest.mark.parametrize(("earlier", "attempts"), [(None, 1), (("failed", 1), 2), (("building", 2), 3)])
async def test_spec_addon_222_item1_the_status_is_building_with_the_next_attempt_while_each_child_runs(served_sig, earlier, attempts):  # noqa: F811
    w = served_sig
    prepare(w)
    if earlier:
        w.write_status(MODEL, *earlier)

    await run_pass(w)

    assert len(w.spawned) == 2
    for call in w.spawned:
        status = call.status_at_spawn
        assert status["state"] == "building"
        assert status["attempts"] == attempts
        assert {k.replace("-", "_"): v for k, v in status["versions"].items()} == w.current_versions()
        datetime.datetime.fromisoformat(status["started"])
        assert set(status) >= {"state", "reason", "lowest_cosine", "started", "attempts", "versions"}


async def test_spec_addon_222_item1_a_successful_build_installs_a_directory_with_the_merged_meta_json(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = by_part(
        {TEXT_PART: siglip_child(lowest_cosine=0.999995, seconds=7.0), VISION_PART: siglip_child(lowest_cosine=0.9999999, seconds=6.0)}
    )

    await run_pass(w)

    directory = w.artifact_dir(MODEL)
    assert directory.is_dir(), "no directory was installed"
    assert sorted(p.name for p in directory.iterdir()) == SIGLIP_DIR_LISTING
    meta = json.loads((directory / "meta.json").read_text())
    assert meta["format"] == 1
    assert meta["kind"] == "siglip"
    assert meta["model"] == MODEL
    assert meta["snapshot"] == SNAPSHOT
    assert meta["onnxruntime"] == ORT_VERSION
    assert meta["machine"] == platform.machine()
    assert meta["dim"] == clip_dim()
    assert meta["max_length"] == MAX_LENGTH
    assert meta["image_size"] == IMAGE_SIZE
    assert meta["resample"] == RESAMPLE
    assert meta["mean"] == list(MEAN)
    assert meta["std"] == list(STD)
    assert meta["lowest_cosine"] == 0.999995
    assert isinstance(meta["build_seconds"], (int, float)) and meta["build_seconds"] > 0
    assert {"text_body.onnx", "tokens.npy", "vision.onnx"} <= set(meta["files"])
    for name, size in meta["files"].items():
        assert (directory / name).stat().st_size == size
    assert not list(directory.glob("part-*.json"))
    assert w.read_status(MODEL) is None
    assert w.leftovers() == []
    assert w.lock_is_free()


async def test_spec_addon_222_i7_the_build_writes_nothing_to_the_hugging_face_cache(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    before = w.tree(w.cache / hf_folder(MODEL))

    await run_pass(w)

    assert w.artifact_dir(MODEL).is_dir()
    assert w.tree(w.cache / hf_folder(MODEL)) == before


async def test_spec_addon_222_item1_the_directory_is_installed_by_one_os_replace_after_meta_json_is_written(served_sig, monkeypatch):  # noqa: F811
    w = served_sig
    prepare(w)
    calls: list[tuple[Path, Path, list[str], bool]] = []
    real = os.replace

    def spy(src, dst, *a, **kw):
        s, d = Path(src), Path(dst)
        calls.append((s, d, sorted(p.name for p in s.iterdir()) if s.is_dir() else [], d.exists()))
        return real(src, dst, *a, **kw)

    monkeypatch.setattr(os, "replace", spy)

    await run_pass(w)

    installs = [c for c in calls if c[1] == w.artifact_dir(MODEL)]
    assert len(installs) == 1
    src, _dst, listing, target_existed = installs[0]
    assert src.parent == w.root and src.name.startswith(f".tmp-{NAME}-")
    assert listing == SIGLIP_DIR_LISTING
    assert target_existed is False
    assert w.artifact_dir(MODEL).is_dir()


async def test_spec_addon_222_item1_the_installed_directory_is_what_the_encoder_then_reads(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)

    await run_pass(w)
    restart(w)

    query = "a dog on the beach"
    path, out = text_call(w, query)
    assert path == "onnx"
    assert text_vector_is_reference(w, query, out) >= 0.99999
    assert w.hf.loads == []


async def test_spec_addon_222_item1_the_install_is_logged_once_per_model_with_the_outcome(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = by_part({TEXT_PART: siglip_child(lowest_cosine=0.999995)})

    await run_pass(w)

    notes = [
        r
        for r in w.caplog.records
        if r.levelno == logging.INFO and (MODEL in r.getMessage() or NAME in r.getMessage()) and "cosine" in r.getMessage().lower()
    ]
    assert len(notes) == 1


async def test_spec_addon_222_item1_the_text_model_is_handled_first_then_models_clip_one_child_at_a_time(served_sig):  # noqa: F811
    w = served_sig
    prepare(w, model=GRANITE_97M)
    w.add_hf_model(GRANITE_97M)
    w.behaviour = observed(w, by_part({}))

    await run_pass(w)

    assert [c.part for c in w.spawned] == ["text", *BOTH]
    assert [c.model for c in w.spawned] == [GRANITE_97M, MODEL, MODEL]
    assert all(c.previous_done for c in w.spawned)
    assert w.artifact_dir(GRANITE_97M).is_dir() and w.artifact_dir(MODEL).is_dir()
    assert w.lock_is_free()


async def test_spec_addon_222_item1_a_failed_text_model_does_not_stop_models_clip(served_sig):  # noqa: F811
    w = served_sig
    prepare(w, model=GRANITE_97M)
    w.add_hf_model(GRANITE_97M)
    w.behaviour = by_part({"text": child_exits(3)})

    await run_pass(w)

    assert w.read_status(GRANITE_97M)["state"] == "failed"
    assert [c.part for c in w.spawned if c.model == MODEL] == BOTH
    assert w.artifact_dir(MODEL).is_dir()


@pytest.mark.parametrize("clip_model", [OPEN_CLIP, UNLISTED_SIGLIP], ids=["open_clip id", "a siglip id not in the table"])
async def test_spec_addon_222_rule_2_1_a_clip_model_outside_the_support_list_is_skipped_by_name_with_nothing_written(served_sig, clip_model):  # noqa: F811
    w = served_sig
    prepare(w, clip=clip_model)

    async with w.running():
        assert await w.until(lambda: any(r.levelno == logging.INFO and clip_model in r.getMessage() for r in w.caplog.records))
        await pass_done(w)

    assert w.spawned == []
    assert _only_lock(w)
    assert not w.artifact_dir(clip_model).exists()

    restart(w, clip=MODEL)
    w.add_hf_model(MODEL)
    await run_pass(w)
    assert [c.part for c in w.spawned] == BOTH


@pytest.mark.parametrize("model", SIGLIP_IDS)
async def test_spec_addon_222_rule_2_1_every_siglip_entry_of_the_table_is_built(served_sig, model):  # noqa: F811
    w = served_sig
    prepare(w, clip=model)

    await run_pass(w)

    assert [(c.part, c.model) for c in w.spawned] == [(TEXT_PART, model), (VISION_PART, model)]
    assert w.artifact_dir(model).is_dir()
    assert json.loads((w.artifact_dir(model) / "meta.json").read_text())["dim"] == clip_dim(model)


async def test_spec_addon_222_rule_2_2_a_ready_directory_is_left_alone_and_the_status_beside_it_is_deleted(served_sig):  # noqa: F811
    w = served_sig
    configure(w)
    directory = ready_siglip(w)
    w.write_status(MODEL, "failed", 2)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}
    inode = directory.stat().st_ino

    await run_pass(w, extra=lambda: not w.status_path(MODEL).exists())

    assert w.spawned == []
    assert not w.status_path(MODEL).exists()
    assert directory.stat().st_ino == inode
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()} == before


async def test_spec_addon_222_i6b_a_ready_directory_is_not_judged_by_the_gate(served_sig):  # noqa: F811
    w = served_sig
    configure(w)
    directory = ready_siglip(w)
    w.write_status(MODEL, "rejected", 3)
    w.set_memory(available=GIB)
    w.set_disk(GIB)

    await run_pass(w, extra=lambda: not w.status_path(MODEL).exists())

    assert w.spawned == []
    assert sorted(p.name for p in directory.iterdir()) == SIGLIP_DIR_LISTING
    assert _warnings(w, MODEL) == [] and _warnings(w, NAME) == []


# --- rule 2.3 --------------------------------------------------------------------------------------

NO_RETRY = [("rejected", 1), ("rejected", 2), ("failed", 3), ("failed", 5), ("building", 3), ("building", 4)]
RETRY = [("failed", 0), ("failed", 1), ("failed", 2), ("building", 1), ("building", 2)]


@pytest.mark.parametrize(("state", "attempts"), NO_RETRY)
async def test_spec_addon_222_rule_2_3_a_status_that_is_not_to_be_retried_stops_the_model_with_one_warning(served_sig, state, attempts):  # noqa: F811
    w = served_sig
    prepare(w)
    path = w.write_status(MODEL, state, attempts)
    before = path.read_bytes()

    await run_pass(w)

    warnings = [m for m in _warnings(w) if any(k in m for k in (MODEL, NAME, "status"))]
    assert len(warnings) == 1
    assert "delete" in warnings[0].lower() or ".status.json" in warnings[0]
    assert w.spawned == []
    assert path.read_bytes() == before
    assert not w.artifact_dir(MODEL).exists()


@pytest.mark.parametrize(("state", "attempts"), RETRY)
async def test_spec_addon_222_rule_2_3_a_failed_status_below_three_attempts_is_built_again_with_one_more(served_sig, state, attempts):  # noqa: F811
    w = served_sig
    prepare(w)
    w.write_status(MODEL, state, attempts)

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert w.spawned[0].status_at_spawn["attempts"] == attempts + 1
    assert w.artifact_dir(MODEL).is_dir()


@pytest.mark.parametrize("key", VERSION_KEYS)
async def test_spec_addon_222_i8_a_changed_library_version_reads_the_status_as_absent(served_sig, key):  # noqa: F811
    w = served_sig
    prepare(w)
    w.write_status(MODEL, "rejected", 3)
    w.set_versions(**{key: "99.0.0"})

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert w.spawned[0].status_at_spawn["attempts"] == 1
    assert w.artifact_dir(MODEL).is_dir()


async def test_spec_addon_222_item2_a_torn_status_file_is_read_as_absent(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.root.mkdir(parents=True)
    w.status_path(MODEL).write_text('{"state": "rejec')

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert w.spawned[0].status_at_spawn["attempts"] == 1


async def test_spec_addon_222_i8_three_failed_starts_stop_the_retries_until_a_version_changes(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = by_part({TEXT_PART: siglip_child("failed", files=False, reason="export raised")})

    for start in range(3):
        await run_pass(w)
        assert w.read_status(MODEL)["attempts"] == start + 1
        restart(w)
        w.add_hf_model(MODEL)
    started = len(w.spawned)
    assert started >= 3

    await run_pass(w)
    assert len(w.spawned) == started
    assert w.read_status(MODEL)["state"] == "failed"

    restart(w)
    w.add_hf_model(MODEL)
    w.set_versions(transformers="9.9.9")
    w.behaviour = by_part({})
    await run_pass(w)
    assert len(w.spawned) > started
    assert w.artifact_dir(MODEL).is_dir()


# --- rule 2.5 -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("breakage", list(BREAKAGES), ids=list(BREAKAGES))
async def test_spec_addon_222_rule_2_5_a_directory_that_is_not_valid_is_deleted_and_built_again(served_sig, breakage):  # noqa: F811
    w = served_sig
    configure(w)
    old = ready_siglip(w)
    (old / "stale.bin").write_bytes(b"left over")
    BREAKAGES[breakage](old)
    w.behaviour = observed(w, by_part({}))

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert w.spawned[0].dir_existed is False
    assert w.spawned[0].status_at_spawn["attempts"] == 1
    assert not (w.artifact_dir(MODEL) / "stale.bin").exists()
    assert sorted(p.name for p in w.artifact_dir(MODEL).iterdir()) == SIGLIP_DIR_LISTING


async def test_spec_addon_222_item4_a_cache_folder_without_refs_main_skips_only_the_snapshot_test(served_sig):  # noqa: F811
    w = served_sig
    configure(w)
    w.add_hf_model(MODEL, refs=False)
    write_siglip_artifact(w, snapshot="f" * 40)
    w.write_status(MODEL, "failed", 1)

    await run_pass(w, extra=lambda: not w.status_path(MODEL).exists())

    assert w.spawned == []
    assert w.artifact_dir(MODEL).is_dir()
    assert not w.status_path(MODEL).exists()


# --- rule 2.4: the gate ----------------------------------------------------------------------------------

GATE_REFUSED = {
    "memory below 3.5 GiB": lambda w: w.set_memory(available=int(3.5 * GIB) - 1024),
    "disk below 4 GiB": lambda w: w.set_disk(4 * GIB - 4096),
    "no MemAvailable and no cgroup": lambda w: w.set_memory(available=None),
    "cgroup v2 limit leaves too little": lambda w: w.set_memory(cgroup2=(8 * GIB, 5 * GIB)),
    "cgroup v1 limit leaves too little": lambda w: w.set_memory(cgroup1=(8 * GIB, 5 * GIB)),
    "a cgroup limit of max does not lift a low MemAvailable": lambda w: w.set_memory(available=3 * GIB, cgroup2=(None, 0)),
}
GATE_ADMITTED = {
    "memory exactly 3.5 GiB": lambda w: w.set_memory(available=int(3.5 * GIB)),
    "disk exactly 4 GiB": lambda w: w.set_disk(4 * GIB),
    "cgroup v2 limit leaves exactly 3.5 GiB": lambda w: w.set_memory(cgroup2=(8 * GIB, int(4.5 * GIB))),
    "a cgroup limit of max is no limit": lambda w: w.set_memory(cgroup2=(None, 0)),
}


@pytest.mark.parametrize("case", list(GATE_REFUSED), ids=list(GATE_REFUSED))
async def test_spec_addon_222_rule_2_4_a_gate_that_fails_writes_nothing_and_the_next_start_tries_again(served_sig, case):  # noqa: F811
    w = served_sig
    prepare(w)
    w.root.mkdir(parents=True)
    (w.root / ".tmp-old-1").mkdir()
    GATE_REFUSED[case](w)

    async with w.running():
        assert await w.until(lambda: any(r.levelno == logging.WARNING for r in w.caplog.records))
        await pass_done(w)

    assert w.spawned == []
    assert sorted(p.name for p in w.root.iterdir() if p.name != ".lock") == []
    assert w.read_status(MODEL) is None

    restart(w)
    w.add_hf_model(MODEL)
    w.set_memory()
    w.set_disk(100 * GIB)
    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert w.artifact_dir(MODEL).is_dir()


@pytest.mark.parametrize("case", list(GATE_ADMITTED), ids=list(GATE_ADMITTED))
async def test_spec_addon_222_rule_2_4_a_gate_at_its_figure_admits_the_build(served_sig, case):  # noqa: F811
    w = served_sig
    prepare(w)
    GATE_ADMITTED[case](w)

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert w.artifact_dir(MODEL).is_dir()


async def test_spec_addon_222_rule_2_4_the_gate_does_not_look_at_a_weight_file_for_siglip(served_sig):  # noqa: F811
    w = served_sig
    prepare(w, hf=False)
    w.add_hf_model(MODEL, weights={"model.safetensors": 8 * GIB})
    w.set_memory(available=int(3.5 * GIB))

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH


async def test_spec_addon_222_item1_a_failed_gate_for_the_text_model_does_not_stop_models_clip_when_its_own_gate_passes(served_sig):  # noqa: F811
    w = served_sig
    prepare(w, model="cl-nagoya/ruri-v3-130m")
    w.add_hf_model("cl-nagoya/ruri-v3-130m", weights={"model.safetensors": GIB})
    w.set_memory(available=int(3.5 * GIB))

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert w.artifact_dir(MODEL).is_dir()
    assert _warnings(w, "ruri-v3-130m") or _warnings(w, "cl-nagoya--ruri-v3-130m")


# --- how a build ends --------------------------------------------------------------------------------------


def _endings(part: str):
    return {
        "failed outcome": (siglip_child("failed", files=False, reason="export raised"), "failed", "export raised"),
        "rejected outcome": (siglip_child("rejected", reason="probe 11 below", lowest_cosine=0.97), "rejected", "probe 11"),
        "ok outcome with a probe below the line": (siglip_child("ok", reason="probe 6", lowest_cosine=0.999989), "rejected", ""),
        "exit code 3 without an outcome": (child_exits(3), "failed", "exit 3"),
        "killed by signal 9": (child_exits(-9), "failed", "signal 9"),
        "exit 0 without an outcome": (child_exits(0), "failed", "no readable outcome"),
    }


ENDING_CASES = [(part, case) for part in BOTH for case in _endings(TEXT_PART)]


@pytest.mark.parametrize(("part", "case"), ENDING_CASES, ids=[f"{p}: {c}" for p, c in ENDING_CASES])
async def test_spec_addon_222_item1_a_build_that_does_not_end_ok_installs_nothing_and_writes_the_status(served_sig, part, case):  # noqa: F811
    w = served_sig
    prepare(w)
    behaviour, state, reason = _endings(part)[case]
    w.behaviour = by_part({part: behaviour})

    await run_pass(w)

    assert not w.artifact_dir(MODEL).exists()
    assert w.leftovers() == []
    status = w.read_status(MODEL)
    assert status["state"] == state
    assert status["attempts"] == 1
    assert reason in status["reason"]
    if state == "rejected":
        assert status["lowest_cosine"] is not None and status["lowest_cosine"] < 0.99999
    assert any(reason in m for m in _warnings(w))
    assert w.lock_is_free()


@pytest.mark.parametrize("part", BOTH)
async def test_spec_addon_222_item1_a_rejected_status_keeps_the_probe_cosine_of_the_part_that_missed(served_sig, part):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = by_part({part: siglip_child("rejected", reason="probe 3", lowest_cosine=0.97)})

    await run_pass(w)

    assert w.read_status(MODEL)["lowest_cosine"] == 0.97


@pytest.mark.parametrize(
    ("lowest", "installed"),
    [(0.99999, True), (1.0, True), (0.9999899, False), (0.0, False)],
)
@pytest.mark.parametrize("part", BOTH)
async def test_spec_addon_222_i1_the_line_is_a_cosine_of_at_least_0_99999_for_each_part_whatever_the_child_says(served_sig, part, lowest, installed):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = by_part({part: siglip_child("ok", lowest_cosine=lowest)})

    await run_pass(w)

    assert w.artifact_dir(MODEL).is_dir() is installed
    assert (w.read_status(MODEL) is None) is installed
    if not installed:
        assert w.read_status(MODEL)["state"] == "rejected"
        assert w.leftovers() == []


@pytest.mark.parametrize("part", BOTH)
@pytest.mark.parametrize("earlier", [None, 2])
async def test_spec_addon_222_item1_a_model_that_is_not_cached_is_not_counted_as_an_attempt(served_sig, part, earlier):  # noqa: F811
    w = served_sig
    prepare(w, hf=False)
    if earlier:
        w.write_status(MODEL, "failed", earlier)
    w.behaviour = by_part({part: siglip_child("not_cached", files=False, reason="offline load failed")})

    await run_pass(w)

    assert w.spawned[0].status_at_spawn["attempts"] == (earlier or 0) + 1
    status = w.read_status(MODEL)
    if earlier:
        assert status["attempts"] == earlier
    else:
        assert status is None
    assert w.leftovers() == []
    assert not w.artifact_dir(MODEL).exists()
    assert any(r.levelno == logging.WARNING for r in w.caplog.records)


@pytest.mark.parametrize("part", BOTH)
async def test_spec_addon_222_item1_a_child_over_600_seconds_is_stopped_and_the_build_failed_with_timeout(served_sig, part):  # noqa: F811
    w = served_sig
    prepare(w)
    w.shrink_timeouts()
    w.behaviour = by_part({part: child_hangs})

    await run_pass(w)

    assert w.timeouts
    assert all(300 < t <= 600 for t in w.timeouts)
    hung = [c for c in w.spawned if c.part == part]
    assert len(hung) == 1 and hung[0].proc.stopped_by_runner
    status = w.read_status(MODEL)
    assert status["state"] == "failed" and "timeout" in status["reason"]
    assert w.leftovers() == []
    assert not w.artifact_dir(MODEL).exists()


# --- the setting and the lock ----------------------------------------------------------------------------------


async def test_spec_addon_222_item2_with_the_setting_off_there_is_no_task_and_calls_take_torch(served_sig):  # noqa: F811
    w = served_sig
    configure(w, onnx_encoders=False)
    ready_siglip(w)

    async with w.running():
        await asyncio.sleep(0.5)
        assert (await asyncio.to_thread(text_call, w, "setting off one"))[0] == "torch"

    assert w.spawned == []
    assert w.ort.created_files() == []
    assert w.hf.loads

    restart(w, onnx_encoders=True)
    async with w.running():
        await pass_done(w)
        assert (await asyncio.to_thread(text_call, w, "setting on one"))[0] == "onnx"


async def test_spec_addon_222_item2_with_the_setting_off_nothing_is_built(served_sig):  # noqa: F811
    w = served_sig
    prepare(w, onnx_encoders=False)

    async with w.running():
        await asyncio.sleep(0.5)

    assert w.spawned == []
    assert not w.root.exists()

    restart(w, onnx_encoders=True)
    w.add_hf_model(MODEL)
    await run_pass(w)
    assert [c.part for c in w.spawned] == BOTH


async def test_spec_addon_222_item1_a_process_that_cannot_take_the_lock_changes_nothing_and_uses_a_valid_directory(served_sig):  # noqa: F811
    w = served_sig
    configure(w)
    ready_siglip(w)
    (w.root / ".tmp-theirs-1").mkdir()
    status = w.write_status(SIG_B, "failed", 1)
    before_status = status.read_bytes()

    with w.holding_lock():
        before = _without_lock(w.tree(w.root))
        async with w.running():
            await asyncio.sleep(0.6)
            assert (await asyncio.to_thread(text_call, w, "lock lost one"))[0] == "onnx"

    lines = [r for r in w.caplog.records if r.levelno == logging.INFO and re.search(r"\block\b", r.getMessage().lower())]
    assert len(lines) == 1
    assert w.spawned == []
    assert _without_lock(w.tree(w.root)) == before
    assert status.read_bytes() == before_status


async def test_spec_addon_222_item1_a_process_that_cannot_take_the_lock_stays_on_torch_for_a_model_without_a_directory(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)

    with w.holding_lock():
        async with w.running():
            await asyncio.sleep(0.6)
            assert (await asyncio.to_thread(text_call, w, "no directory one"))[0] == "torch"
    assert w.spawned == []
    assert not w.artifact_dir(MODEL).exists()

    restart(w)
    w.add_hf_model(MODEL)
    await run_pass(w)
    assert [c.part for c in w.spawned] == BOTH


# --- shutdown and a task that raises (I7b) -------------------------------------------------------------------------


@pytest.mark.parametrize("part", BOTH)
async def test_spec_addon_222_i7b_a_clean_shutdown_stops_the_child_and_leaves_no_trace_of_the_attempt(served_sig, part):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = by_part({part: child_hangs})

    async with w.running():
        assert await w.until(lambda: any(c.part == part for c in w.spawned))
        assert w.read_status(MODEL)["state"] == "building"

    assert [c for c in w.spawned if c.part == part][0].proc.stopped_by_runner
    assert w.leftovers() == []
    assert w.read_status(MODEL) is None
    assert not w.artifact_dir(MODEL).exists()
    assert w.lock_is_free()


@pytest.mark.parametrize("part", BOTH)
async def test_spec_addon_222_i7b_a_clean_shutdown_restores_the_attempts_the_status_had(served_sig, part):  # noqa: F811
    w = served_sig
    prepare(w)
    w.write_status(MODEL, "failed", 1)
    w.behaviour = by_part({part: child_hangs})

    async with w.running():
        assert await w.until(lambda: any(c.part == part for c in w.spawned))
        assert w.read_status(MODEL)["attempts"] == 2

    status = w.read_status(MODEL)
    assert status["attempts"] == 1 and status["state"] == "failed"
    assert w.leftovers() == []
    assert w.lock_is_free()


async def test_spec_addon_222_i7b_a_task_that_raises_is_logged_with_a_traceback_and_leaves_nothing_behind(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.spawn_error = OSError("cannot spawn")

    async with w.running():
        assert await w.until(lambda: any(r.levelno == logging.ERROR and r.exc_info for r in w.caplog.records))
        assert await w.until(w.lock_is_free)
        assert (await asyncio.to_thread(text_call, w, "raise one"))[0] == "torch"

    assert w.leftovers() == []
    assert w.read_status(MODEL) is None
    assert not w.artifact_dir(MODEL).exists()
    assert w.lock_is_free()


async def test_spec_addon_222_item2_a_server_killed_mid_build_leaves_a_building_status_that_counts_as_an_attempt(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.root.mkdir(parents=True)
    leftover = w.root / ".tmp-old-1234"
    leftover.mkdir()
    (leftover / "text_body.onnx").write_bytes(b"half written")
    w.write_status(MODEL, "building", 2)
    w.behaviour = observed(w, by_part({}))

    await run_pass(w)

    assert [c.part for c in w.spawned] == BOTH
    assert ".tmp-old-1234" not in w.spawned[0].tmp_before
    assert w.spawned[0].status_at_spawn["attempts"] == 3
    assert w.leftovers() == []


# --- I6: no call waits for a build; the switch --------------------------------------------------------------------


async def test_spec_addon_222_i6_startup_completes_and_the_loop_keeps_running_while_a_build_hangs(served_sig):  # noqa: F811
    w = served_sig
    prepare(w)
    w.behaviour = by_part({TEXT_PART: child_hangs})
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
            started = time.monotonic()
            path, _ = await asyncio.to_thread(text_call, w, "during the build")
            assert path == "torch"
            assert time.monotonic() - started < 5
    finally:
        task.cancel()


async def test_spec_addon_222_item1_a_call_during_the_build_is_answered_by_torch_and_the_next_one_after_it_by_onnx(served_sig):  # noqa: F811
    from app.workers import clip

    w = served_sig
    prepare(w)
    gate = threading.Event()
    w.behaviour = child_gated(gate, siglip_child())

    async with w.running():
        assert await w.until(lambda: len(w.spawned) == 1)
        assert (await asyncio.to_thread(text_call, w, "while it builds"))[0] == "torch"
        assert not w.artifact_dir(MODEL).exists()

        gate.set()
        assert await w.until(w.artifact_dir(MODEL).is_dir)
        deadline = time.monotonic() + 5
        path = "torch"
        n = 0
        while path != "onnx" and time.monotonic() < deadline:
            n += 1
            path, _ = await asyncio.to_thread(text_call, w, f"after it built {n}")
            await asyncio.sleep(0.05)
        assert path == "onnx"
        await pass_done(w)

    assert clip._siglip_text_model is None
    assert w.ort.created_files().count("text_body.onnx") == 1


# --- I4 ------------------------------------------------------------------------------------------------------------


async def test_spec_addon_222_i4_a_ready_artifact_leaves_the_same_tables_and_rows_as_the_setting_off(served_sig, search_index):  # noqa: F811
    w = served_sig
    configure(w, onnx_encoders=False)
    ready_siglip(w)
    vector = np.random.default_rng(5).standard_normal(search_index.dim("vec_clip")).astype(np.float32)
    search_index.add_file("img1")
    search_index.add_embedding("c0", "img1", "clip_thumbnail", "vec_clip")
    search_index.put_vector("vec_clip", "c0", vector)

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
        return schema, counts, search_index.keyed("vec_clip")

    async with w.running():
        await asyncio.sleep(0.3)
    off = dump()
    assert w.ort.created == []

    restart(w, onnx_encoders=True)
    async with w.running():
        await pass_done(w)
        assert (await asyncio.to_thread(text_call, w, "tables stay the same"))[0] == "onnx"
    on = dump()

    assert on == off
    assert len(off[2]) == 1
