"""Review fixes for the BLIP caption helper (SPEC-ADDON-229; SPEC-ADDON-228 where it applies).

Covers the shutdown ordering and closed state of the lifespan (I13), the manager's ready and
stop logs, the backend ``prepare`` seam before ``loading``, and the failed-start and
unexpected-exit reporting of the numeric exit code and the last standard error line.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import types

import pytest

from tests.blip_helper_doubles import (
    ADDON_ROOT,
    env,  # noqa: F401
    expected_text,
    is_reaped,
    is_running,
    make_image,
    pillow_real,  # noqa: F401
    timed,
    wait_for,
)
from tests.onnx_encoder_doubles import served, world  # noqa: F401
from tests.vec_partition_db import search_index  # noqa: F401

_PREPARE_SLEEP = 2.5


@pytest.fixture(autouse=True)
def _reopen_blip_after_test():
    yield
    from app.workers import blip

    blip.reset()


def prepare() -> None:
    """Backend hook used by the entry-point test; the real backend imports torch here."""
    time.sleep(_PREPARE_SLEEP)


def load(model_id: str, cache_dir: str):
    return {"model": model_id, "cache_dir": cache_dir}


def caption(model, image, max_tokens: int, num_beams: int) -> str:
    return "prepared"


# --- F1: a lifespan shutdown with no manager closes the module --------------------------------


async def test_spec_addon_229_i13_a_shutdown_with_no_manager_still_closes_the_module_and_a_new_lifespan_reopens_it(env, served):  # noqa: F811
    from app.workers import blip

    env.monkeypatch.setattr(blip, "_manager", None, raising=False)
    built = []

    def fake_manager(*args, **kwargs):
        manager = env.manager(clock=None)
        built.append(manager)
        return manager

    env.monkeypatch.setattr(blip, "HelperManager", fake_manager)

    async with served.running():
        pass

    image = make_image(seed=1)
    result, elapsed = timed(env.caption, image)
    assert result is None
    assert elapsed < 0.5
    assert built == [], "a caption after shutdown built a new manager"
    assert env.starts() == [], "a helper started after the lifespan shut down"

    async with served.running():
        image = make_image(seed=2)
        result = await asyncio.to_thread(env.caption, image)
        assert result == expected_text(image)

    assert len(built) == 1
    assert len(env.starts()) == 1


# --- F2: shutdown stops CLIP work through the closed BLIP module, not the user pause -----------


async def test_spec_addon_229_a_closed_blip_holds_the_clip_worker_until_reset(monkeypatch):
    from app.indexer import IndexManager, IndexTask, TaskType
    from app.workers import blip

    manager = IndexManager()
    taken = []
    real_collect = manager._collect_batch

    async def spy_collect(task_type, max_size):
        taken.append("collect")
        return await real_collect(task_type, max_size)

    async def fake_index_clip(file_id):
        taken.append(file_id)
        return False

    monkeypatch.setattr(manager, "_collect_batch", spy_collect)
    monkeypatch.setattr("app.indexer.index_clip", fake_index_clip)
    await manager._enqueue(IndexTask(file_id="pic1", task_type=TaskType.CLIP))

    blip.reset()
    blip.shutdown()
    worker = asyncio.create_task(manager._clip_worker())
    try:
        await asyncio.sleep(0.3)
        assert taken == [], "the worker took a CLIP task while BLIP was closed"
        assert manager._queues[TaskType.CLIP].qsize() == 1

        await asyncio.sleep(1.2)
        assert taken == [], "the worker took a CLIP task while BLIP stayed closed"
        assert manager._queues[TaskType.CLIP].qsize() == 1
        assert blip.is_closed() is True

        blip.reset()
        assert blip.is_closed() is False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(taken) < 2:
            await asyncio.sleep(0.05)
        assert taken[:2] == ["collect", "pic1"]
        assert manager._queues[TaskType.CLIP].qsize() == 0
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def test_spec_addon_229_the_lifespan_shutdown_leaves_the_queue_unpaused(env, served):  # noqa: F811
    from app import dependencies

    env.start_blip(clock=None)
    pause_calls = []
    paused_seen = []
    stop_polling = threading.Event()

    async with served.running():
        index_manager = dependencies._index_manager
        real_pause = index_manager.pause

        def spy_pause():
            pause_calls.append("pause")
            real_pause()

        env.monkeypatch.setattr(index_manager, "pause", spy_pause)

        def poll():
            while not stop_polling.is_set():
                if index_manager.is_paused():
                    paused_seen.append(True)
                    return
                time.sleep(0.01)

        poller = threading.Thread(target=poll, daemon=True)
        poller.start()

    stop_polling.set()
    poller.join(timeout=2.0)
    assert not poller.is_alive(), "a worker polling is_paused would stay parked"
    assert pause_calls == [], "shutdown paused the user-facing queue"
    assert paused_seen == [], "shutdown paused the user-facing queue while a poller waited"
    assert index_manager.is_paused() is False


# --- F3: other shutdown steps run while the BLIP shutdown waits -------------------------------


async def test_spec_addon_229_item10_other_shutdown_steps_run_while_the_blip_shutdown_waits_out_its_grace(env, served):  # noqa: F811
    from app.workers.followup import FollowupWorker

    env.start_blip(clock=None)
    seen = {}
    left_at = 0.0
    real_stop = FollowupWorker.stop

    async def spy_stop(self):
        seen["stop_after"] = time.monotonic() - left_at
        seen["helper_running_at_followup_stop"] = any(
            is_running(pid) for pid in env.pids()
        )
        await real_stop(self)

    env.monkeypatch.setattr(FollowupWorker, "stop", spy_stop)

    async with served.running():
        env.settings(blip_idle_unload=300)
        env.directive(hang=True)
        call = env.caption_in_thread(make_image(seed=1))
        assert await served.until(lambda: env.events("request") != [], 15)
        pid = env.last_pid()
        left_at = time.monotonic()

    assert seen.get("stop_after", 99.0) < 1.5, (
        f"follow-up stop ran {seen.get('stop_after')}s after shutdown began, after the BLIP grace"
    )
    assert seen.get("helper_running_at_followup_stop") is True
    assert call.finished(5)
    assert call.result is None
    assert is_reaped(pid)


# --- F4: backend prepare runs before loading --------------------------------------------------


def test_spec_addon_229_loading_waits_for_the_backends_prepare(env):
    child_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    started = time.monotonic()
    proc = subprocess.Popen(
        env.entry_command(backend="tests.test_spec_addon_229_review_fixes"),
        cwd=ADDON_ROOT,
        env=child_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        start_new_session=True,
    )
    try:
        first = proc.stdout.readline()
        elapsed = time.monotonic() - started
        assert json.loads(first) == {"event": "loading"}
        assert elapsed >= 1.8, (
            f"loading was sent {elapsed:.2f}s after start, before prepare() returned"
        )
        second = proc.stdout.readline()
        assert json.loads(second) == {"event": "ready"}
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                stream.close()
            except Exception:
                pass


def test_spec_addon_229_the_model_backend_defines_prepare_with_lazy_imports_and_load_reuses_them(monkeypatch):
    from app.helpers import blip_model

    tree = ast.parse((ADDON_ROOT / "app" / "helpers" / "blip_model.py").read_text())
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert "prepare" in functions, "the model backend must define prepare()"
    imported = set()
    for node in ast.walk(functions["prepare"]):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert {"torch", "transformers"} <= imported
    top_heavy = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and (
            any(alias.name.split(".")[0] in {"torch", "transformers"} for alias in getattr(node, "names", []))
            or (getattr(node, "module", None) or "").split(".")[0] in {"torch", "transformers"}
        )
    ]
    assert top_heavy == []

    class FakeProcessor:
        @staticmethod
        def from_pretrained(model_id, cache_dir=None):
            return ("processor", model_id, cache_dir)

    class FakeModel:
        def __init__(self):
            self.evaluated = False

        def eval(self):
            self.evaluated = True
            return self

        @staticmethod
        def from_pretrained(model_id, cache_dir=None):
            return FakeModel()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.BlipProcessor = FakeProcessor
    fake_transformers.BlipForConditionalGeneration = FakeModel
    fake_torch = types.ModuleType("torch")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(blip_model, "_torch", None, raising=False)
    monkeypatch.setattr(blip_model, "_transformers", None, raising=False)

    blip_model.prepare()

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers"}:
            raise AssertionError("load() imported torch or transformers again after prepare()")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    model, processor = blip_model.load("fake/blip", "/cache")

    assert processor == ("processor", "fake/blip", "/cache")
    assert isinstance(model, FakeModel) and model.evaluated


# --- F5: the manager logs ready and normal stop at INFO ----------------------------------------


def test_spec_addon_229_the_manager_logs_at_info_when_the_helper_is_ready_and_when_it_stops(env):  # noqa: F811
    from app.workers import blip

    env.start_blip()
    env.directive(loading_sleep=1.0)
    call = env.caption_in_thread(make_image(seed=1))
    assert wait_for(lambda: env.events("loading") != [], 10)
    env.clock.advance(4.0)
    assert call.finished(15)
    assert call.result is not None
    pid = env.last_pid()

    ready = [
        r
        for r in env.records(minimum=logging.INFO, needle="blip")
        if "ready" in r.getMessage().lower()
    ]
    assert ready, "no INFO log when the helper reached ready"
    message = ready[-1].getMessage()
    assert ready[-1].levelno == logging.INFO
    assert str(pid) in message
    assert "4.0" in message

    env.directive()
    blip.unload_model()
    assert wait_for(lambda: is_reaped(pid), 10)
    stopped = [
        r
        for r in env.records(minimum=logging.INFO, needle="blip")
        if "stopped" in r.getMessage().lower()
    ]
    assert stopped, "no INFO log when the helper stopped normally"
    assert stopped[-1].levelno == logging.INFO
    assert "0" in stopped[-1].getMessage()


# --- F6: failed starts and unexpected exits report the numeric code and last stderr line -------


def test_spec_addon_229_a_failed_start_reaps_logs_the_numeric_code_and_includes_the_last_stderr_line(env):  # noqa: F811
    script = (
        "import os, sys, time\n"
        "for i in range(20):\n"
        "    sys.stderr.write(f'trace-{i}\\n')\n"
        "sys.stderr.write('RuntimeError: last stderr line\\n')\n"
        "sys.stderr.flush()\n"
        "os.close(1)\n"
        "time.sleep(0.5)\n"
        "sys.exit(17)\n"
    )
    env.start_blip(command=[sys.executable, "-c", script], clock=None)

    assert env.caption(make_image(seed=1)) is None

    failed = [
        r.getMessage()
        for r in env.records(minimum=logging.WARNING, needle="blip")
        if "failed to start" in r.getMessage().lower()
    ]
    assert failed, "the failed start was not logged"
    message = failed[-1]
    assert "None" not in message, message
    assert "17" in message, message
    assert "RuntimeError: last stderr line" in message, message


def test_spec_addon_229_an_unexpected_exit_reaps_before_logging_the_numeric_code(env):  # noqa: F811
    script = (
        "import os, sys, time\n"
        "sys.stdout.write('{\"event\": \"loading\"}\\n')\n"
        "sys.stdout.write('{\"event\": \"ready\"}\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stdin.readline()\n"
        "os.close(1)\n"
        "sys.stderr.write('RuntimeError: busy crash\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(0.5)\n"
        "sys.exit(23)\n"
    )
    env.start_blip(command=[sys.executable, "-c", script], clock=None)

    assert env.caption(make_image(seed=1)) is None

    busy_exit = [
        r.getMessage()
        for r in env.records(minimum=logging.WARNING, needle="blip")
        if "while serving" in r.getMessage().lower()
    ]
    assert busy_exit, "the unexpected exit was not logged"
    message = busy_exit[-1]
    assert "None" not in message, message
    assert "23" in message, message
