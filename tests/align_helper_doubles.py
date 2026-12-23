"""Doubles and one adapter for the SPEC-ADDON-233 and SPEC-ADDON-234 acceptance tests.

The spec fixes some names (``aligner.load_waveform``, ``align_segment``, ``align_span``,
``is_loaded``, ``window_budget``, ``check_idle_unload``, ``AlignerUnavailable``, ``release_job``,
``release_all``, ``job_scope``, ``app/helpers/align.py``, ``app/helpers/align_model.py``,
``ml_imports.import_faster_whisper``, the ``--cache-dir``/``--backend`` arguments and the JSON
lines) and leaves others open. Every open name the tests rely on is listed here, and nowhere
else, so the implementer matches them in one place. The SPEC-ADDON-229 doubles
(``tests/blip_helper_doubles.py``) are the model; the clock, the process helpers and the
``Call`` thread are imported from there.

ASSUMED NAMES
* ``app.helpers.align_manager.AlignHelperManager``: the alignment helper's manager class, built as
  ``AlignHelperManager(command=[...], clock=callable)``; ``clock`` is optional (``time.monotonic``).
  The spec leaves the module and the class open ("a manager module for it"; whether it shares a
  base class with the BLIP manager is the implementation's choice). It has ``.state`` (one of
  ``absent``, ``starting``, ``idle``, ``busy``, ``stopping``, ``closed``, the table of
  SPEC-ADDON-229) and ``.shutdown()`` (close, 8 s grace, kill the group, reap; idempotent).
* ``clock``: a zero-argument callable returning float seconds. It governs EVERY timer of the
  manager and of its supervisor thread (the request deadlines of 300/900/120 s, the ``loading``
  (120 s) and ``ready`` (30 s) deadlines, the 10 s kill of a stopping helper, the 8 s shutdown
  grace, the 5 minute back-off) AND the aligner's own time stamps (the end of the last request, the
  exit of the last job, the 60 s linger, the window's 150 s budget and the 10 s wait for the
  request lock). A thread that waits on a timer re-reads ``clock()`` at least every second. The
  aligner reads the clock of the manager installed in ``aligner._manager``.
* ``app.workers.aligner._manager``: the module attribute holding the manager that
  ``load_waveform``, ``align_segment``, ``align_span``, ``is_loaded``, ``check_idle_unload``,
  ``release_job`` and the lifespan use. Read at call time, so a test can replace it. ``None``
  means "not built yet": the next use that may start a helper builds one with the default
  command (``--cache-dir`` is ``str(config.settings.model_cache_dir)``).
* ``aligner.reset()`` reopens the module for a new server lifespan and ``aligner.shutdown()``
  closes it and stops the manager (the lifespan calls them like ``blip.reset()`` and
  ``blip.shutdown()``). After ``shutdown()`` ``aligner._manager`` is ``None``.
* ``aligner.window_budget()``: a context manager; the calls of ``align_segment`` made inside one
  ``with`` block, on the thread that entered it, share the 150 s budget. A call made outside any
  block has a budget of its own (a fresh one).
* ``aligner.AlignerUnavailable``: an ``Exception`` subclass.
* The handle ``load_waveform`` returns has exactly three public attributes (the path, a float of
  seconds, an int helper number). The tests check that structurally, not by the names.
* The backend interface of ``app/helpers/align_model.py`` is the one of
  ``tests/align_fake_backend.py``; the spec says only that the helper owns the models and the
  waveforms and that the backend imports ``whisperx`` and aligns.
* ``ml_imports.import_faster_whisper(submodule=None)`` takes the bare submodule name (``"vad"``,
  not ``"faster_whisper.vad"``); it returns the module.
* The helper is started with ``subprocess.Popen`` looked up as ``subprocess.Popen`` (the tests that
  read the arguments of the start, or redirect the default command, wrap that attribute).
* Log wording the tests look for (logger name does not matter): a record containing ``align`` for a
  failure of the helper (WARNING or above); ``aligner busy`` / ``aligner gone`` (case-insensitive)
  for a skipped ``align_segment``; ``timeout``/``timed out``/``deadline`` for a missed deadline.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.blip_helper_doubles import (  # noqa: F401 - re-exported
    Call,
    FakeClock,
    group_members,
    is_reaped,
    is_running,
    proc_state,
    timed,
    wait_for,
)

ADDON_ROOT = Path(__file__).resolve().parents[1]
FAKE_HELPER = Path(__file__).resolve().parent / "align_fake_helper.py"
FAKE_BACKEND = "tests.align_fake_backend"
START_T = 1000.0


# --- the adapter: every product name lives here -----------------------------------------------


def manager_class():
    from app.helpers.align_manager import AlignHelperManager

    return AlignHelperManager


def aligner_module():
    from app.workers import aligner

    return aligner


def unavailable_error():
    return aligner_module().AlignerUnavailable


def state_of(manager) -> str:
    s = manager.state
    return str(getattr(s, "value", s)).lower()


def require_new_surface() -> None:
    """The names that exist only after the change: a test that needs a helper fails here first."""
    manager_class()
    mod = aligner_module()
    for name in ("AlignerUnavailable", "is_loaded", "window_budget", "check_idle_unload", "reset", "shutdown"):
        getattr(mod, name)


@pytest.fixture(autouse=True)
def reopen_aligner():
    """A lifespan that ended closes ``app.workers.aligner`` for the process; reopen it."""
    try:
        mod = aligner_module()
    except Exception:  # noqa: BLE001 - the module itself may not import yet
        yield
        return
    getattr(mod, "reset", lambda: None)()
    yield
    getattr(mod, "release_all", lambda: None)()
    getattr(mod, "reset", lambda: None)()


# --- fake media files --------------------------------------------------------------------------


def write_media(path: Path, seconds: float = 12.5, version: int = 1, unreadable: bool = False) -> str:
    path.write_text("unreadable" if unreadable else f"seconds={seconds} version={version}")
    return str(path)


# --- the environment of one test ---------------------------------------------------------------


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


class Env:
    def __init__(self, tmp_path: Path, monkeypatch, caplog, *, surface: bool = True):
        if surface:
            require_new_surface()
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.caplog = caplog
        self.state = tmp_path / "state"
        self.cache = tmp_path / "cache"
        self.media_dir = tmp_path / "media"
        for d in (self.state, self.cache, self.media_dir):
            d.mkdir()
        self.clock = FakeClock(START_T)
        self.managers: list = []
        self.popen_calls: list[tuple[tuple, dict]] = []
        self.watchers: list = []
        self.settings()

    # -- steering the fakes ------------------------------------------------------------------
    def directive(self, **kw) -> None:
        (self.state / "directive.json").write_text(json.dumps(kw))

    def backend(self, **kw) -> None:
        (self.cache / "backend.json").write_text(json.dumps(kw))

    def go(self, n: int) -> None:
        (self.state / f"go-{n}").write_text("1")

    def events(self, name: str | None = None) -> list[dict]:
        return _read_events(self.state / "events.jsonl", name)

    def backend_events(self, name: str | None = None) -> list[dict]:
        return _read_events(self.cache / "backend-events.jsonl", name)

    def starts(self) -> list[dict]:
        return self.events("start")

    def requests(self, op: str | None = None) -> list[dict]:
        reqs = self.events("request")
        return [r for r in reqs if op is None or r["op"] == op]

    def timeline(self) -> list[tuple[str, str | None]]:
        """(``request``/``reply``/``release``/``stop``, op or kind) in the order the fake saw them."""
        out = []
        for e in self.events():
            if e["event"] == "request":
                out.append(("request", e["op"]))
            elif e["event"] == "reply":
                out.append(("reply", e["kind"]))
            elif e["event"] in ("release", "stop", "start", "exit"):
                out.append((e["event"], None))
        return out

    def releases(self) -> list[dict]:
        return self.events("release")

    def pids(self) -> list[int]:
        return [e["pid"] for e in self.starts()]

    def last_pid(self) -> int:
        return self.starts()[-1]["pid"]

    def wait_request(self, n: int, timeout: float = 10.0) -> bool:
        return wait_for(lambda: len(self.requests()) >= n, timeout)

    # -- commands ----------------------------------------------------------------------------
    def command(self, leak_fd: int | None = None) -> list[str]:
        cmd = [sys.executable, str(FAKE_HELPER), "--state-dir", str(self.state)]
        if leak_fd is not None:
            cmd += ["--leak-fd", str(leak_fd)]
        return cmd

    def entry_command(self, *, backend: str = FAKE_BACKEND) -> list[str]:
        return [
            sys.executable,
            "-m",
            "app.helpers.align",
            "--cache-dir",
            str(self.cache),
            "--backend",
            backend,
        ]

    # -- the product -------------------------------------------------------------------------
    def settings(self):
        import app.config as config

        base = config.settings
        patched = config.Settings(
            intelligence_data_dir=base.intelligence_data_dir,
            litloft_db_path=base.litloft_db_path,
            model_cache_dir=self.cache,
            search_db_path=base.search_db_path,
            memory=config.MemoryConfig(whisper_idle_unload=300, blip_idle_unload=300),
        )
        self.monkeypatch.setattr(config, "settings", patched)
        try:
            mod = aligner_module()
        except Exception:  # noqa: BLE001
            return
        if hasattr(mod, "settings"):
            self.monkeypatch.setattr(mod, "settings", patched)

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
        self.monkeypatch.setattr(aligner_module(), "_manager", manager)

    def start_aligner(self, command=None, clock="fake", **kw):
        """A manager over ``command`` (the fake script unless given), installed in the aligner."""
        m = self.manager(command, clock, **kw)
        self.install(m)
        return m

    def use_default_manager(self) -> None:
        """Let ``app.workers.aligner`` build its own manager, with its default command, on first use."""
        self.monkeypatch.setattr(aligner_module(), "_manager", None)

    def record_popen(self, *, fail: bool = False, redirect: str | None = None) -> None:
        """Wrap ``subprocess.Popen``. ``redirect`` is ``"fake"`` (swap the whole command for the
        fake helper script) or ``"entry"`` (keep the command, swap ``--backend`` for the fake)."""
        real = subprocess.Popen
        calls = self.popen_calls
        env = self

        class Recording(real):  # type: ignore[misc, valid-type]
            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))
                if fail:
                    raise OSError("the test refuses to start a process")
                command = list(args[0] if args else kwargs["args"])
                if redirect and any("app.helpers.align" in str(part) for part in command):
                    if redirect == "fake":
                        command = env.command()
                    else:
                        command[command.index("--backend") + 1] = FAKE_BACKEND
                    args = (command, *args[1:]) if args else args
                    if not args:
                        kwargs = {**kwargs, "args": command}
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
        seen = {e["pid"] for e in self.backend_events()}
        for pid in seen:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        self.clock.advance(10**6)

        def _close_all():
            try:
                built = getattr(aligner_module(), "_manager", None)
            except Exception:  # noqa: BLE001
                built = None
            for m in self.managers + ([built] if built is not None and built not in self.managers else []):
                try:
                    m.shutdown()
                except Exception:  # noqa: BLE001 - the manager may not exist yet
                    pass

        t = threading.Thread(target=_close_all, daemon=True)
        t.start()
        t.join(20)


@pytest.fixture()
def env(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(ADDON_ROOT)
    caplog.set_level(logging.DEBUG)
    e = Env(tmp_path, monkeypatch, caplog)
    try:
        yield e
    finally:
        e.close()


@pytest.fixture()
def bare_env(tmp_path, monkeypatch, caplog):
    """An environment that does not insist on the new surface (tests of what must not change)."""
    monkeypatch.chdir(ADDON_ROOT)
    caplog.set_level(logging.DEBUG)
    e = Env(tmp_path, monkeypatch, caplog, surface=False)
    try:
        yield e
    finally:
        e.close()


# --- a client of the real helper entry point, with no manager ----------------------------------


class RawAlignHelper:
    """``python -m app.helpers.align`` over ``tests/align_fake_backend.py``, spoken to directly.

    The child environment has no ``PYTHONUNBUFFERED``, so a protocol line the helper does not
    flush itself stays in its buffer and ``next_event`` times out.
    """

    def __init__(self, env: Env, *, backend: str = FAKE_BACKEND, pythonpath: str | None = None):
        self.env = env
        self.next_id = 0
        child_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        if pythonpath:
            child_env["PYTHONPATH"] = pythonpath
        self.proc = subprocess.Popen(
            env.entry_command(backend=backend),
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

    def send(self, header: dict) -> None:
        self.proc.stdin.write(json.dumps(header).encode() + b"\n")
        self.proc.stdin.flush()

    def call(self, op: str, timeout: float = 15.0, **fields) -> dict:
        """Send one request and return the first reply that carries its id."""
        self.next_id += 1
        rid = self.next_id
        self.send({"op": op, "id": rid, **fields})
        while True:
            ev = self.next_event(timeout)
            if ev.get("id") == rid:
                return ev

    def send_stop(self) -> None:
        self.proc.stdin.write(b'{"op":"stop"}\n')
        self.proc.stdin.flush()

    def release(self) -> None:
        self.send({"op": "release"})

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
    made: list[RawAlignHelper] = []

    def _make(**kw) -> RawAlignHelper:
        h = RawAlignHelper(env, **kw)
        made.append(h)
        return h

    yield _make
    for h in made:
        h.kill()


@pytest.fixture()
def ready(raw):
    """A real entry point over the fake backend that has said ``ready``."""
    h = raw()
    h.wait_ready()
    return h


# --- steps used by many tests ------------------------------------------------------------------


def reduced(*rows, key="word"):
    """One reduced segment: a list of ``{key, start, end}`` entries from ``(token, start, end)``."""
    return [{key: t, "start": s, "end": e} for t, s, e in rows]


def triples(units):
    return [(u["text"], u["timestamp_start"], u["timestamp_end"]) for u in units]


def handle_fields(handle) -> dict:
    """The public attributes of the handle ``load_waveform`` returns, whatever its type."""
    import dataclasses

    if hasattr(handle, "_asdict"):
        data = dict(handle._asdict())
    elif dataclasses.is_dataclass(handle):
        data = {f.name: getattr(handle, f.name) for f in dataclasses.fields(handle)}
    elif hasattr(handle, "__dict__"):
        data = dict(vars(handle))
    else:
        data = {name: getattr(handle, name) for name in getattr(type(handle), "__slots__", ())}
    return {k: v for k, v in data.items() if not k.startswith("_")}


def advance_in_steps(clock: FakeClock, seconds: float, *, step: float = 1.0, pause: float = 0.03) -> None:
    """Advance the fake clock in small steps with a real pause, so a timer thread sees each one."""
    left = seconds
    while left > 0:
        d = min(step, left)
        clock.advance(d)
        left -= d
        time.sleep(pause)
