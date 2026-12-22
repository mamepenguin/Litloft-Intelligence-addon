"""Doubles and one adapter for the SPEC-ADDON-228 and SPEC-ADDON-229 acceptance tests.

The spec fixes some names (``generate_caption``, ``check_idle_unload``, ``unload_model``,
``is_enabled``, ``app/helpers/``, ``app/helpers/blip.py``, ``app/helpers/blip_model.py``, the
``command`` argument, ``--backend``/``--model``/``--cache-dir``, the JSON lines) and leaves
others open. Every open name the tests rely on is listed here, and nowhere else, so the
implementer matches them in one place:

ASSUMED NAMES
* ``app.helpers.manager.HelperManager``: the manager class. Built as
  ``HelperManager(command=[...], clock=callable)``; ``clock`` is optional (``time.monotonic``).
* ``clock``: a zero-argument callable returning float seconds (like ``time.monotonic``). It
  governs EVERY timer of the manager and of its supervisor thread: idle time (I4), the
  request deadline of 300 s, the ``loading`` (120 s) and ``ready`` (900 s) deadlines, the 10 s
  kill of a stopping helper, the 8 s shutdown grace and the 5 minute back-off. A thread that
  waits on a timer re-reads ``clock()`` at least every second. (The spec says the clock is
  injected for I4; it is silent about the other timers. See the report.)
* ``HelperManager.shutdown()``: what the lifespan calls: close the manager, 8 s grace, kill
  the group, reap. Idempotent. ``HelperManager.state``: one of the six state names of the
  spec's table (``absent``, ``starting``, ``idle``, ``busy``, ``stopping``, ``closed``).
* ``app.workers.blip._manager``: the module attribute holding the manager that
  ``generate_caption``, ``check_idle_unload``, ``unload_model`` and the lifespan use. Read at
  call time, so a test can replace it. ``None`` means "not built yet": the next use builds the
  manager with the default command (``app/helpers`` may not import ``app.config``, so it is
  ``app/workers/blip.py`` that knows the model id and the cache directory).
* ``app.workers.blip.settings`` (the object the existing test patches) or
  ``app.config.settings`` carries ``models.blip``, ``models.blip_max_tokens``,
  ``models.blip_num_beams``, ``memory.blip_idle_unload`` and ``model_cache_dir``. Both are
  patched together.
* The helper is started with ``subprocess.Popen`` looked up as ``subprocess.Popen`` (the
  tests that read the arguments of the start wrap that attribute).
* The backend module interface is in ``tests/blip_fake_backend.py``.
* Log wording the tests look for (logger name does not matter): a record whose message contains
  ``blip`` for every failure, dropped reply and ignored line; at WARNING or above for a failure and
  for every stderr line (the stderr text itself is in the message); ``timeout``/``timed out``/
  ``deadline`` (or ``loading``/``ready``) for a missed deadline; the exit code as a number for a
  helper that exited; the message text of an ``error`` reply.
* The entry point sends protocol lines on a private copy of file descriptor 1 and points
  file descriptor 1 and ``sys.stdout`` at standard error, so that a library (even a native one)
  that prints cannot write on the protocol stream.
* ``HelperManager.shutdown()`` has reaped the helper and killed its group when it returns.
* The threads of the manager are daemon threads: a server whose main thread returns exits.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.ocr_fixtures import pillow_real  # noqa: F401 - re-exported so `env` can depend on it

ADDON_ROOT = Path(__file__).resolve().parents[1]
FAKE_HELPER = Path(__file__).resolve().parent / "blip_fake_helper.py"
FAKE_BACKEND = "tests.blip_fake_backend"
MODEL = "fake/blip-model"
START_T = 1000.0


# --- the adapter: every product name lives here -----------------------------------------------


def manager_class():
    from app.helpers.manager import HelperManager

    return HelperManager


def blip_module():
    from app.workers import blip

    return blip


def state_of(manager) -> str:
    s = manager.state
    return str(getattr(s, "value", s)).lower()


# --- clock, processes, threads ----------------------------------------------------------------


class FakeClock:
    def __init__(self, start: float = START_T):
        self._t = start
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._t

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._t += seconds
            return self._t

    def set(self, t: float) -> None:
        with self._lock:
            self._t = t


def wait_for(predicate, timeout: float = 10.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def proc_state(pid: int) -> str | None:
    """The state letter of ``/proc/<pid>/stat``, or ``None`` when no such process exists."""
    try:
        data = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    return data[data.rindex(")") + 2]


def is_running(pid: int) -> bool:
    """Not exited. A zombie has exited (when pytest is PID 1 it never reaps an orphan)."""
    state = proc_state(pid)
    return state is not None and state != "Z"


def is_reaped(pid: int) -> bool:
    """No ``/proc`` entry at all: a zombie of ours would still have one."""
    return proc_state(pid) is None


def group_members(pgid: int) -> list[int]:
    out = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            data = (entry / "stat").read_text()
        except OSError:
            continue
        rest = data[data.rindex(")") + 2 :].split()
        if int(rest[2]) == pgid and rest[0] != "Z":
            out.append(int(entry.name))
    return out


class Call(threading.Thread):
    """``fn(*args)`` on a thread, with its result, its error and how long it took."""

    def __init__(self, fn, *args):
        super().__init__(daemon=True)
        self.fn, self.args = fn, args
        self.result = None
        self.error: BaseException | None = None
        self.elapsed = None
        self.started_at = None
        self.start()

    def run(self):
        self.started_at = time.monotonic()
        try:
            self.result = self.fn(*self.args)
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            self.error = exc
        self.elapsed = time.monotonic() - self.started_at

    @property
    def done(self) -> bool:
        return not self.is_alive()

    def finished(self, timeout: float = 10.0) -> bool:
        self.join(timeout)
        return self.done


def timed(fn, *args):
    t0 = time.monotonic()
    result = fn(*args)
    return result, time.monotonic() - t0


class AliveWatcher:
    """Samples every helper pid the fake has ever logged; records the most alive at once."""

    def __init__(self, env: "Env"):
        self.env = env
        self.max_alive = 0
        self.alive_at_max: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            pids = [p for p in self.env.pids() if is_running(p)]
            if len(pids) > self.max_alive:
                self.max_alive, self.alive_at_max = len(pids), pids
            time.sleep(0.005)

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(2)
        return self.max_alive


def expected_text(image, max_tokens: int = 50, num_beams: int = 1) -> str:
    """What ``tests/blip_fake_helper.py`` replies for ``image`` unless told otherwise."""
    digest = hashlib.sha1(image.tobytes()).hexdigest()
    return f"cap:{digest[:10]}:{image.size[0]}x{image.size[1]}:{image.mode}:{max_tokens}:{num_beams}"


def make_image(width: int = 5, height: int = 3, mode: str = "RGB", seed: int = 1):
    from PIL import Image

    channels = {"RGB": 3, "L": 1, "RGBA": 4}[mode]
    data = random.Random(seed).randbytes(width * height * channels)
    return Image.frombytes(mode, (width, height), data)


# --- the environment of one test ---------------------------------------------------------------


class Env:
    def __init__(self, tmp_path: Path, monkeypatch, caplog):
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.caplog = caplog
        self.state = tmp_path / "state"
        self.cache = tmp_path / "cache"
        self.state.mkdir()
        self.cache.mkdir()
        self.clock = FakeClock()
        self.managers: list = []
        self.popen_calls: list[tuple[tuple, dict]] = []
        self.watchers: list[AliveWatcher] = []
        self.settings(blip_idle_unload=300)

    # -- steering the fakes ------------------------------------------------------------------
    def directive(self, **kw) -> None:
        (self.state / "directive.json").write_text(json.dumps(kw))

    def backend(self, **kw) -> None:
        (self.cache / "backend.json").write_text(json.dumps(kw))

    def events(self, name: str | None = None) -> list[dict]:
        return _read_events(self.state / "events.jsonl", name)

    def backend_events(self, name: str | None = None) -> list[dict]:
        return _read_events(self.cache / "backend-events.jsonl", name)

    def starts(self) -> list[dict]:
        return self.events("start")

    def requests(self) -> list[dict]:
        return self.events("request")

    def pids(self) -> list[int]:
        return [e["pid"] for e in self.starts()]

    def last_pid(self) -> int:
        return self.starts()[-1]["pid"]

    def watch(self) -> AliveWatcher:
        w = AliveWatcher(self)
        self.watchers.append(w)
        return w

    # -- commands ----------------------------------------------------------------------------
    def command(self, leak_fd: int | None = None) -> list[str]:
        cmd = [sys.executable, str(FAKE_HELPER), "--state-dir", str(self.state)]
        if leak_fd is not None:
            cmd += ["--leak-fd", str(leak_fd)]
        return cmd

    def entry_command(self, *, model: str = MODEL, backend: str = FAKE_BACKEND) -> list[str]:
        return [
            sys.executable,
            "-m",
            "app.helpers.blip",
            "--model",
            model,
            "--cache-dir",
            str(self.cache),
            "--backend",
            backend,
        ]

    # -- the product -------------------------------------------------------------------------
    def settings(self, *, blip_idle_unload: int = 300, model: str = MODEL, max_tokens: int = 50, num_beams: int = 1):
        import app.config as config

        base = config.settings
        patched = config.Settings(
            intelligence_data_dir=base.intelligence_data_dir,
            litloft_db_path=base.litloft_db_path,
            model_cache_dir=self.cache,
            search_db_path=base.search_db_path,
            models=config.ModelConfig(blip=model, blip_max_tokens=max_tokens, blip_num_beams=num_beams),
            memory=config.MemoryConfig(whisper_idle_unload=300, blip_idle_unload=blip_idle_unload),
        )
        self.monkeypatch.setattr(config, "settings", patched)
        blip = blip_module()
        if hasattr(blip, "settings"):
            self.monkeypatch.setattr(blip, "settings", patched)

    def manager(self, command=None, clock="fake", **kw):
        kwargs = dict(kw)
        kwargs["command"] = command if command is not None else self.command()
        if clock == "fake":
            kwargs["clock"] = self.clock
        elif clock is not None:
            kwargs["clock"] = clock
        m = manager_class()(**kwargs)
        self.managers.append(m)
        return m

    def install(self, manager) -> None:
        self.monkeypatch.setattr(blip_module(), "_manager", manager, raising=False)

    def start_blip(self, command=None, clock="fake", **kw):
        """A manager over ``command`` (the fake script unless given), installed in blip."""
        m = self.manager(command, clock, **kw)
        self.install(m)
        return m

    def use_default_manager(self) -> None:
        """Let ``app.workers.blip`` build its own manager, with its default command, on first use."""
        self.monkeypatch.setattr(blip_module(), "_manager", None, raising=False)

    def caption(self, image):
        return blip_module().generate_caption(image)

    def caption_in_thread(self, image) -> Call:
        return Call(blip_module().generate_caption, image)

    def record_popen(self, *, fail: bool = False) -> None:
        real = subprocess.Popen
        calls = self.popen_calls

        class Recording(real):  # type: ignore[misc, valid-type]
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))
                if fail:
                    raise OSError("the test refuses to start a process")
                super().__init__(*args, **kwargs)

        self.monkeypatch.setattr(subprocess, "Popen", Recording)

    # -- logs ---------------------------------------------------------------------------------
    def records(self, minimum: int = logging.INFO, needle: str | None = None) -> list[logging.LogRecord]:
        out = []
        for r in self.caplog.records:
            if r.levelno < minimum:
                continue
            if needle is not None and needle.lower() not in r.getMessage().lower():
                continue
            out.append(r)
        return out

    # -- teardown -----------------------------------------------------------------------------
    def close(self) -> None:
        for w in self.watchers:
            w.stop()
        own_group = os.getpgid(0)
        for e in self.events("start") + self.events("grandchild"):
            pid = e.get("pid") if e["event"] == "start" else e.get("grandchild")
            pgid = e.get("pgid")
            try:
                if e["event"] == "start" and pgid not in (None, own_group) and pgid == pid:
                    os.killpg(pgid, signal.SIGKILL)
                elif pid:
                    os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for e in self.backend_events("load"):
            try:
                os.kill(e["pid"], signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        self.clock.advance(10**6)

        def _close_all():
            built = getattr(blip_module(), "_manager", None)
            for m in self.managers + ([built] if built is not None and built not in self.managers else []):
                try:
                    m.shutdown()
                except Exception:  # noqa: BLE001 - the manager may not exist yet
                    pass

        t = threading.Thread(target=_close_all, daemon=True)
        t.start()
        t.join(20)


def _read_events(path: Path, name: str | None) -> list[dict]:
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return []
    out = []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if name is None or rec["event"] == name:
            out.append(rec)
    return out


@pytest.fixture()
def env(tmp_path, monkeypatch, caplog, pillow_real):  # noqa: F811
    monkeypatch.chdir(ADDON_ROOT)
    caplog.set_level(logging.DEBUG)
    e = Env(tmp_path, monkeypatch, caplog)
    try:
        yield e
    finally:
        e.close()


# --- a client of the real helper entry point, with no manager ----------------------------------


class RawHelper:
    """``python -m app.helpers.blip`` over ``tests/blip_fake_backend.py``, spoken to directly.

    The child environment has no ``PYTHONUNBUFFERED``, so a protocol line the helper does not
    flush itself stays in its buffer and ``next_event`` times out.
    """

    def __init__(self, env: Env, *, model: str = MODEL):
        self.env = env
        child_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        self.proc = subprocess.Popen(
            env.entry_command(model=model),
            cwd=ADDON_ROOT,
            env=child_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
            start_new_session=True,
        )
        self.lines: queue.Queue = queue.Queue()
        self.seen: list[bytes] = []
        self.stderr = bytearray()
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()

    def _pump_out(self):
        for line in self.proc.stdout:
            self.seen.append(line)
            self.lines.put(line)
        self.lines.put(None)

    def _pump_err(self):
        for chunk in iter(lambda: self.proc.stderr.read1(4096), b""):
            self.stderr.extend(chunk)

    def next_line(self, timeout: float = 15.0) -> bytes | None:
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(f"no line on stdout within {timeout}s; stderr={bytes(self.stderr)[-2000:]!r}")

    def next_event(self, timeout: float = 15.0) -> dict:
        line = self.next_line(timeout)
        assert line is not None, f"stdout closed; stderr={bytes(self.stderr)[-2000:]!r}"
        return json.loads(line)

    def wait_ready(self) -> list[dict]:
        events = []
        while True:
            ev = self.next_event()
            events.append(ev)
            if ev.get("event") == "ready":
                return events

    def send(self, header: dict, payload: bytes = b"") -> None:
        self.proc.stdin.write(json.dumps(header).encode() + b"\n" + payload)
        self.proc.stdin.flush()

    def send_caption(self, request_id: int, image, *, mode=None, max_tokens=50, num_beams=1) -> None:
        raw = image.tobytes()
        self.send(
            {
                "op": "caption",
                "id": request_id,
                "width": image.size[0],
                "height": image.size[1],
                "mode": mode or image.mode,
                "bytes": len(raw),
                "max_tokens": max_tokens,
                "num_beams": num_beams,
            },
            raw,
        )

    def send_stop(self) -> None:
        self.proc.stdin.write(b'{"op":"stop"}\n')
        self.proc.stdin.flush()

    def close_stdin(self) -> None:
        self.proc.stdin.close()

    def exited(self, timeout: float) -> bool:
        try:
            self.proc.wait(timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    def kill(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            pass


@pytest.fixture()
def raw(env):
    made: list[RawHelper] = []

    def _make(**kw) -> RawHelper:
        h = RawHelper(env, **kw)
        made.append(h)
        return h

    yield _make
    for h in made:
        h.kill()
