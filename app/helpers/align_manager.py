"""Manager for a long-lived alignment helper child process."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

from .manager import (
    BACKOFF_SECONDS,
    MAX_STDERR_LINE,
    SHUTDOWN_GRACE,
    STDERR_LINES_PER_SECOND,
    STOP_TIMEOUT,
    _helper_env,
)

logger = logging.getLogger(__name__)

LOAD_TIMEOUT = 300.0
PREPARE_TIMEOUT = 900.0
ALIGN_TIMEOUT = 120.0
LOADING_TIMEOUT = 120.0
READY_TIMEOUT = 30.0
CONTRACT_TIMEOUTS = {
    "load": LOAD_TIMEOUT,
    "prepare": PREPARE_TIMEOUT,
    "align": ALIGN_TIMEOUT,
}

DEFAULT_COMMAND = [
    sys.executable,
    "-m",
    "app.helpers.align",
    "--cache-dir",
    "",
    "--backend",
    "app.helpers.align_model",
]


@dataclass
class RequestResult:
    status: str
    reply: dict | None = None
    helper_number: int | None = None
    reason: str | None = None


class _Pending:
    def __init__(
        self,
        request_id: int,
        op: str,
        fields: dict,
        timeout: float,
        helper_number: int,
    ) -> None:
        self.id = request_id
        self.op = op
        self.fields = fields
        self.timeout = timeout
        self.helper_number = helper_number
        self.event = threading.Event()
        self.result: RequestResult | None = None
        self.done = False


class _Child:
    def __init__(self, proc: subprocess.Popen, number: int) -> None:
        self.proc = proc
        self.number = number
        self.write_lock = threading.Lock()
        self.reader_eof = threading.Event()
        self.watched_reply_id: int | None = None
        self.watched_reply = threading.Event()
        self.last_stderr: str | None = None
        self.threads: list[threading.Thread] = []

    def start_threads(self, manager: "AlignHelperManager") -> None:
        for target, name in (
            (manager._reader_loop, "alignment-helper-stdout"),
            (manager._stderr_loop, "alignment-helper-stderr"),
        ):
            thread = threading.Thread(
                target=target,
                args=(self,),
                name=name,
                daemon=True,
            )
            self.threads.append(thread)
            thread.start()


def _describe_exit(code) -> str:
    if code is None:
        return "unknown exit"
    if code < 0:
        return f"signal {-code}"
    return f"exit code {code}"


class AlignHelperManager:
    """Owns at most one alignment helper process and its protocol."""

    def __init__(self, command: list[str] | None = None, clock=None) -> None:
        self.command = list(command) if command is not None else list(DEFAULT_COMMAND)
        self._clock = clock if clock is not None else time.monotonic
        self._state_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._state = "absent"
        self._child: _Child | None = None
        self._pending: _Pending | None = None
        self._phase: str | None = None
        self._started_at = 0.0
        self._loading_at = 0.0
        self._request_deadline = 0.0
        self._stop_started_at = 0.0
        self._last_used = 0.0
        self._next_request_id = 0
        self._ready_serial = 0
        self._active_requests = 0
        self._consecutive_failures = 0
        self._backoff_until: float | None = None
        self._failed_start_serial = 0
        self._helper_number = 0
        self._start_completed = False
        self._loaded_paths: set[str] = set()
        self._prepared_languages: set[str] = set()
        self._supervisor_stop = threading.Event()
        self._supervisor = threading.Thread(
            target=self._supervisor_loop,
            name="alignment-helper-supervisor",
            daemon=True,
        )
        self._supervisor.start()

    @property
    def state(self) -> str:
        return self._state

    @property
    def helper_number(self) -> int:
        return self._helper_number

    @property
    def clock(self):
        return self._clock

    def is_loaded(self, path: str, helper_number: int) -> bool:
        with self._state_lock:
            if self._state not in ("idle", "busy"):
                return False
            child = self._child
            if child is None or child.number != helper_number:
                return False
            if not self._child_alive_locked(child):
                return False
            return path in self._loaded_paths

    def is_prepared(self, language: str, helper_number: int | None = None) -> bool:
        with self._state_lock:
            if self._state not in ("idle", "busy"):
                return False
            child = self._child
            if child is None:
                return False
            if helper_number is not None and child.number != helper_number:
                return False
            if not self._child_alive_locked(child):
                return False
            return language in self._prepared_languages

    # -- requests ----------------------------------------------------------------------------

    def load(self, path: str, *, timeout: float | None = None, allow_start: bool = True, lock_timeout: float | None = None) -> RequestResult:
        return self.request("load", {"path": path}, timeout=timeout, allow_start=allow_start, lock_timeout=lock_timeout)

    def prepare(self, language: str, *, timeout: float | None = None, allow_start: bool = True, lock_timeout: float | None = None) -> RequestResult:
        return self.request("prepare", {"language": language}, timeout=timeout, allow_start=allow_start, lock_timeout=lock_timeout)

    def align(
        self,
        *,
        path: str,
        span,
        chunk_start: float,
        chunk_end: float,
        text: str,
        language: str,
        chars: bool,
        timeout: float | None = None,
        allow_start: bool = True,
        lock_timeout: float | None = None,
        budget_deadline: float | None = None,
    ) -> RequestResult:
        fields = {
            "path": path,
            "span": span,
            "chunk_start": float(chunk_start),
            "chunk_end": float(chunk_end),
            "text": text,
            "language": language,
            "chars": bool(chars),
        }
        return self.request(
            "align",
            fields,
            timeout=timeout,
            allow_start=allow_start,
            lock_timeout=lock_timeout,
            budget_deadline=budget_deadline,
        )

    def request(
        self,
        op: str,
        fields: dict,
        *,
        timeout: float | None = None,
        allow_start: bool = True,
        lock_timeout: float | None = None,
        budget_deadline: float | None = None,
    ) -> RequestResult:
        if timeout is None:
            timeout = CONTRACT_TIMEOUTS.get(op, ALIGN_TIMEOUT)

        with self._state_lock:
            if self._state == "closed":
                return RequestResult("closed")
            now = self._clock()
            if (
                self._state == "absent"
                and self._backoff_until is not None
                and now < self._backoff_until
            ):
                return RequestResult("unavailable", reason="backoff")
            serial = self._failed_start_serial
            self._active_requests += 1

        try:
            acquired = self._acquire_request_lock(allow_start, lock_timeout)
            if acquired is not True:
                return acquired
            try:
                if allow_start:
                    with self._state_lock:
                        if self._state == "closed":
                            return RequestResult("closed")
                        if self._failed_start_serial != serial:
                            return RequestResult("unavailable", reason="failed_start")
                        now = self._clock()
                        if (
                            self._state == "absent"
                            and self._backoff_until is not None
                            and now < self._backoff_until
                        ):
                            return RequestResult("unavailable", reason="backoff")
                else:
                    with self._state_lock:
                        if self._state == "closed":
                            return RequestResult("closed")
                setup = self._prepare_request(
                    op, fields, timeout, allow_start, budget_deadline
                )
                if isinstance(setup, RequestResult):
                    return setup
                child, pending, header = setup
                writer = threading.Thread(
                    target=self._write_request,
                    args=(child, header),
                    name="alignment-helper-writer",
                    daemon=True,
                )
                writer.start()
                while not pending.event.wait(0.05):
                    self._clock()
                return pending.result or RequestResult("unavailable", reason="no_result")
            finally:
                self._request_lock.release()
        finally:
            with self._state_lock:
                self._active_requests -= 1

    def _acquire_request_lock(self, allow_start: bool, lock_timeout: float | None):
        if allow_start or lock_timeout is None:
            self._request_lock.acquire()
            return True
        started = self._clock()
        while True:
            if self._request_lock.acquire(blocking=False):
                return True
            with self._state_lock:
                if self._state == "closed":
                    return RequestResult("closed")
            if self._clock() - started >= lock_timeout:
                return RequestResult("busy", reason="lock")
            time.sleep(0.01)

    def _prepare_request(
        self,
        op: str,
        fields: dict,
        timeout: float,
        allow_start: bool,
        budget_deadline: float | None = None,
    ):
        if not allow_start:
            with self._state_lock:
                if self._state == "closed":
                    return RequestResult("closed")
                if self._state != "idle":
                    return RequestResult("unavailable", reason="no_helper")
                child = self._child
                if child is None or not self._child_alive_locked(child):
                    return RequestResult("unavailable", reason="no_helper")
                if op == "align" and fields.get("span") is None and fields.get("path") not in self._loaded_paths:
                    return RequestResult("unavailable", reason="not_loaded")
                return self._begin_request_locked(
                    child, op, fields, timeout, budget_deadline
                )

        replacement_used = False
        while True:
            with self._state_lock:
                state = self._state
                if state == "closed":
                    return RequestResult("closed")
                now = self._clock()
                if (
                    state == "absent"
                    and self._backoff_until is not None
                    and now < self._backoff_until
                ):
                    return RequestResult("unavailable", reason="backoff")
                if state == "idle":
                    child = self._child
                    if child is not None and self._child_alive_locked(child):
                        return self._begin_request_locked(
                            child, op, fields, timeout, budget_deadline
                        )
                    action = "replace_dead"
                elif state == "absent":
                    action = "start"
                else:
                    action = "wait"
            if action == "wait":
                time.sleep(0.05)
                self._clock()
                continue
            if action == "replace_dead":
                if replacement_used:
                    return RequestResult("unavailable", reason="no_helper")
                replacement_used = True
                self._discard_dead_idle(child)
                continue
            outcome = self._start_and_wait()
            if outcome == "ready" or outcome == "stopped":
                continue
            if outcome == "closed":
                return RequestResult("closed")
            return RequestResult("unavailable", reason="start_failed")

    def _begin_request_locked(
        self,
        child: _Child,
        op: str,
        fields: dict,
        timeout: float,
        budget_deadline: float | None = None,
    ):
        now = self._clock()
        if budget_deadline is not None:
            remaining = budget_deadline - now
            if remaining <= 0:
                return RequestResult("busy", reason="budget")
            timeout = min(timeout, remaining)
        self._next_request_id += 1
        request_id = self._next_request_id
        pending = _Pending(request_id, op, dict(fields), timeout, child.number)
        self._pending = pending
        self._state = "busy"
        self._request_deadline = now + timeout
        header = {"op": op, "id": request_id, **fields}
        return child, pending, header

    def _write_request(self, child: _Child, header: dict) -> None:
        line = (json.dumps(header, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with child.write_lock:
                stream = child.proc.stdin
                if stream is None:
                    return
                stream.write(line)
                stream.flush()
        except Exception:
            pass

    def _start_helper(self) -> bool:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._state == "closed":
                    return False
                now = self._clock()
                if self._backoff_until is not None and now < self._backoff_until:
                    return False
                if self._state != "absent":
                    return self._state in ("starting", "idle")
                self._state = "starting"
                self._phase = "waiting_loading"
                self._started_at = now
                self._loading_at = 0.0
                self._child = None
                self._start_completed = False
                self._loaded_paths.clear()
                self._prepared_languages.clear()
                self._helper_number += 1
                number = self._helper_number
            env = _helper_env()
            try:
                proc = subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    close_fds=True,
                    start_new_session=True,
                )
            except Exception as exc:
                logger.warning("alignment helper failed to start: %s", exc)
                with self._state_lock:
                    if self._state != "closed":
                        self._state = "absent"
                        self._phase = None
                        self._record_failed_start_locked()
                return False
            child = _Child(proc, number)
            with self._state_lock:
                closed = self._state == "closed"
                if not closed:
                    self._child = child
            if closed:
                self._kill_and_reap(child)
                return False
            child.start_threads(self)
            return True

    def _start_and_wait(self) -> str:
        with self._state_lock:
            ready_serial = self._ready_serial
        if not self._start_helper():
            with self._state_lock:
                if self._state == "closed":
                    return "closed"
            return "failed"
        while True:
            with self._state_lock:
                state = self._state
                if state == "closed":
                    return "closed"
                if state == "idle":
                    return "ready"
                if state == "stopping":
                    return "stopped"
                if state == "absent":
                    if self._ready_serial != ready_serial:
                        return "stopped"
                    return "failed"
            time.sleep(0.05)
            self._clock()

    def _discard_dead_idle(self, child: _Child) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._child is not child or self._state != "idle":
                    return
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
                if not self._start_completed:
                    self._record_failed_start_locked()
                self._state = "absent"
            code = self._resolve_exit_code(child, child.proc.poll())
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.warning(
                "alignment helper found dead before a request (%s); replacing",
                _describe_exit(code),
            )

    # -- stopping ----------------------------------------------------------------------------

    def check_idle(self, timeout: float) -> None:
        now = self._clock()
        child = None
        with self._state_lock:
            if self._state != "idle" or self._active_requests:
                return
            child = self._child
            if child is None or not self._child_alive_locked(child):
                return
            if now - self._last_used <= timeout:
                return
            self._state = "stopping"
            self._stop_started_at = now
        self._send_stop(child)

    def stop_if_idle(self) -> None:
        now = self._clock()
        child = None
        with self._state_lock:
            if self._state != "idle" or self._active_requests:
                return
            child = self._child
            if child is None or not self._child_alive_locked(child):
                return
            self._state = "stopping"
            self._stop_started_at = now
        self._send_stop(child)

    def _send_stop(self, child: _Child) -> None:
        if not child.write_lock.acquire(timeout=0.2):
            return
        try:
            stream = child.proc.stdin
            if stream is not None:
                stream.write(b'{"op":"stop"}\n')
                stream.flush()
        except Exception:
            pass
        finally:
            child.write_lock.release()

    def release_if_idle(self, should_release=None) -> bool:
        with self._state_lock:
            if should_release is not None and not should_release():
                return False
            if self._state != "idle" or self._active_requests:
                return False
            child = self._child
            if child is None or not self._child_alive_locked(child):
                return False
            if not child.write_lock.acquire(timeout=0.5):
                return False
            try:
                stream = child.proc.stdin
                if stream is None:
                    return False
                stream.write(b'{"op":"release"}\n')
                stream.flush()
            except Exception:
                return False
            finally:
                child.write_lock.release()
            self._loaded_paths.clear()
            self._prepared_languages.clear()
            return True

    def shutdown(self) -> None:
        with self._state_lock:
            was_idle = self._state == "idle"
            if self._state == "busy" and self._pending is not None:
                if self._child is not None:
                    self._child.watched_reply_id = self._pending.id
            self._state = "closed"
            self._phase = None
            pending = self._pending
            self._pending = None
            self._loaded_paths.clear()
            self._prepared_languages.clear()
            if pending is not None and not pending.done:
                pending.result = RequestResult("unavailable", reason="closed")
                pending.done = True
                pending.event.set()

        with self._lifecycle_lock:
            with self._state_lock:
                child = self._child
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
            if child is not None:
                started = self._clock()
                real_started = time.monotonic()
                stop_sent = was_idle
                if was_idle:
                    self._send_stop(child)
                while True:
                    if child.proc.poll() is not None:
                        break
                    if self._clock() - started >= SHUTDOWN_GRACE:
                        break
                    if time.monotonic() - real_started >= SHUTDOWN_GRACE:
                        break
                    if not stop_sent and child.watched_reply.is_set():
                        self._send_stop(child)
                        stop_sent = True
                    time.sleep(0.05)
                self._kill_and_reap(child)

        self._supervisor_stop.set()
        if self._supervisor is not threading.current_thread():
            self._supervisor.join(timeout=1.0)

    # -- supervisor --------------------------------------------------------------------------

    def _supervisor_loop(self) -> None:
        while not self._supervisor_stop.wait(0.05):
            try:
                self._tick()
            except Exception:
                logger.exception("alignment helper supervisor failed")

    def _tick(self) -> None:
        now = self._clock()
        action = None
        with self._state_lock:
            state = self._state
            child = self._child
            if state == "closed":
                return
            if child is not None:
                code = child.proc.poll()
                dead = code is not None or child.reader_eof.is_set()
            else:
                code = None
                dead = False
            if state == "starting":
                if child is not None and dead:
                    action = ("failed_start", child, "exit", code)
                elif (
                    child is not None
                    and self._phase == "waiting_loading"
                    and now - self._started_at >= LOADING_TIMEOUT
                ):
                    action = ("failed_start", child, "timeout_loading", None)
                elif (
                    child is not None
                    and self._phase == "loading"
                    and now - self._loading_at >= READY_TIMEOUT
                ):
                    action = ("failed_start", child, "timeout_ready", None)
            elif state == "idle":
                if child is not None and dead:
                    action = ("idle_exit", child, "exit", code)
            elif state == "busy":
                if child is not None and dead:
                    action = ("busy_exit", child, "exit", code)
                elif child is not None and now >= self._request_deadline:
                    action = ("request_timeout", child, "timeout", None)
            elif state == "stopping":
                if child is not None and dead:
                    action = ("stopping_exit", child, "exit", code)
                elif child is not None and now - self._stop_started_at >= STOP_TIMEOUT:
                    action = ("stopping_timeout", child, "timeout", None)
        if action is None:
            return
        kind, child, reason, code = action
        if kind == "failed_start":
            self._handle_failed_start(child, reason, code)
        elif kind == "idle_exit":
            self._handle_idle_exit(child, code)
        elif kind == "busy_exit":
            self._handle_busy_exit(child, code)
        elif kind == "request_timeout":
            self._handle_request_timeout(child)
        elif kind == "stopping_exit":
            self._handle_stopping_exit(child, code)
        elif kind == "stopping_timeout":
            self._handle_stopping_timeout(child)

    def _handle_failed_start(self, child: _Child, reason: str, code) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._child is not child or self._state != "starting":
                    return
                phase = self._phase
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
            if reason == "exit":
                code = self._resolve_exit_code(child, code)
                self._kill_and_reap(child)
                if code is None:
                    code = child.proc.returncode
                where = "ready" if phase == "loading" else "loading"
                if child.last_stderr:
                    logger.warning(
                        "alignment helper failed to start: exited with %s before %s: %s",
                        _describe_exit(code),
                        where,
                        child.last_stderr,
                    )
                else:
                    logger.warning(
                        "alignment helper failed to start: exited with %s before %s",
                        _describe_exit(code),
                        where,
                    )
            elif reason == "timeout_loading":
                logger.warning(
                    "alignment helper failed to start: timed out waiting for loading "
                    "line after 120s deadline"
                )
                self._kill_and_reap(child)
            else:
                logger.warning(
                    "alignment helper failed to start: timed out waiting for ready "
                    "line after 30s deadline"
                )
                self._kill_and_reap(child)
            with self._state_lock:
                if self._state != "closed":
                    self._state = "absent"
                    self._record_failed_start_locked()

    def _handle_idle_exit(self, child: _Child, code) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._child is not child or self._state != "idle":
                    return
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
                if not self._start_completed:
                    self._record_failed_start_locked()
                if self._state != "closed":
                    self._state = "absent"
            code = self._resolve_exit_code(child, code)
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.warning(
                "alignment helper exited while idle with %s", _describe_exit(code)
            )

    def _handle_busy_exit(self, child: _Child, code) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._child is not child or self._state != "busy":
                    return
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
                pending = self._pending
                self._pending = None
                if pending is not None:
                    pending.result = RequestResult(
                        "failed",
                        helper_number=child.number,
                        reason="exit",
                    )
                    pending.done = True
                if not self._start_completed:
                    self._record_failed_start_locked()
                if self._state != "closed":
                    self._state = "absent"
            code = self._resolve_exit_code(child, code)
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.warning(
                "alignment helper exited with %s while serving a request",
                _describe_exit(code),
            )
            if pending is not None:
                pending.event.set()

    def _handle_request_timeout(self, child: _Child) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if (
                    self._child is not child
                    or self._state != "busy"
                    or self._clock() < self._request_deadline
                ):
                    return
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
                pending = self._pending
                self._pending = None
                if pending is not None:
                    pending.result = RequestResult(
                        "timed_out",
                        helper_number=child.number,
                        reason="timeout",
                    )
                    pending.done = True
                if not self._start_completed:
                    self._record_failed_start_locked()
                if self._state != "closed":
                    self._state = "absent"
                timeout = pending.timeout if pending is not None else ALIGN_TIMEOUT
            logger.warning(
                "alignment helper request timed out after %ss deadline; killing helper",
                int(timeout),
            )
            self._kill_and_reap(child)
            if pending is not None:
                pending.event.set()

    def _handle_stopping_exit(self, child: _Child, code) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._child is not child or self._state != "stopping":
                    return
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
                if self._state != "closed":
                    self._state = "absent"
            code = self._resolve_exit_code(child, code)
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.info("alignment helper stopped with %s", _describe_exit(code))

    def _handle_stopping_timeout(self, child: _Child) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if (
                    self._child is not child
                    or self._state != "stopping"
                    or self._clock() - self._stop_started_at < STOP_TIMEOUT
                ):
                    return
                self._child = None
                self._phase = None
                self._loaded_paths.clear()
                self._prepared_languages.clear()
                if not self._start_completed:
                    self._record_failed_start_locked()
                if self._state != "closed":
                    self._state = "absent"
            logger.warning(
                "alignment helper stop timed out after 10s; killing helper"
            )
            self._kill_and_reap(child)

    # -- child output and cleanup ------------------------------------------------------------

    def _child_alive_locked(self, child: _Child) -> bool:
        if child.proc.poll() is not None:
            return False
        if child.reader_eof.is_set():
            return False
        return True

    def _record_failed_start_locked(self) -> None:
        self._consecutive_failures += 1
        self._failed_start_serial += 1
        if self._consecutive_failures >= 3:
            self._backoff_until = self._clock() + BACKOFF_SECONDS

    def _resolve_exit_code(self, child: _Child, code):
        if code is not None:
            return code
        deadline = time.monotonic() + 2.0
        while True:
            code = child.proc.poll()
            if code is not None:
                return code
            if time.monotonic() >= deadline:
                return code
            time.sleep(0.02)

    def _kill_and_reap(self, child: _Child) -> None:
        proc = child.proc
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass
        current = threading.current_thread()
        for thread in child.threads:
            if thread is not current and thread.is_alive():
                thread.join(timeout=1.0)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def _reader_loop(self, child: _Child) -> None:
        stream = child.proc.stdout
        try:
            while True:
                line = stream.readline()
                if not line:
                    break
                self._handle_stdout_line(child, line)
        except (OSError, ValueError):
            pass
        finally:
            child.reader_eof.set()

    def _handle_stdout_line(self, child: _Child, line: bytes) -> None:
        text = line.decode("utf-8", errors="replace").rstrip("\r\n")
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            logger.warning("alignment helper ignored non-protocol line: %s", text[:200])
            return
        if not isinstance(obj, dict):
            logger.warning("alignment helper ignored non-protocol line: %s", text[:200])
            return
        event = obj.get("event")
        if event == "loading":
            matched = False
            with self._state_lock:
                if (
                    self._child is child
                    and self._state == "starting"
                    and self._phase == "waiting_loading"
                ):
                    self._phase = "loading"
                    self._loading_at = self._clock()
                    matched = True
            if not matched:
                logger.warning("alignment helper ignored unexpected loading line")
            return
        if event == "ready":
            matched = False
            elapsed = 0.0
            with self._state_lock:
                if self._child is child and self._state == "starting":
                    now = self._clock()
                    elapsed = now - self._started_at
                    self._state = "idle"
                    self._phase = None
                    self._last_used = now
                    self._ready_serial += 1
                    matched = True
            if not matched:
                logger.warning("alignment helper ignored unexpected ready line")
            else:
                logger.info(
                    "alignment helper ready (pid %d, %.1fs from start)",
                    child.proc.pid,
                    elapsed,
                )
            return
        if event in ("loaded", "prepared", "aligned", "outcome", "error"):
            request_id = obj.get("id")
            if not isinstance(request_id, int) or isinstance(request_id, bool):
                logger.warning("alignment helper ignored non-protocol line: %s", text[:200])
                return
            if event == "loaded":
                seconds = obj.get("seconds")
                if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
                    logger.warning("alignment helper ignored non-protocol line: %s", text[:200])
                    return
            elif event == "aligned":
                if not isinstance(obj.get("segments"), list):
                    logger.warning("alignment helper ignored non-protocol line: %s", text[:200])
                    return
            elif event == "outcome":
                if not isinstance(obj.get("outcome"), str):
                    logger.warning("alignment helper ignored non-protocol line: %s", text[:200])
                    return
            elif event == "error":
                message = obj.get("message", "")
                if not isinstance(message, str):
                    obj["message"] = str(message)

            pending = None
            matched = False
            with self._state_lock:
                if (
                    self._child is child
                    and self._state == "busy"
                    and self._pending is not None
                    and self._pending.id == request_id
                ):
                    pending = self._pending
                    self._pending = None
                    if pending.op == "load":
                        path = pending.fields.get("path")
                        if event == "loaded":
                            self._loaded_paths.add(path)
                        else:
                            self._loaded_paths.discard(path)
                    elif pending.op == "prepare":
                        language = pending.fields.get("language")
                        if event == "prepared":
                            self._prepared_languages.add(language)
                        else:
                            self._prepared_languages.discard(language)
                    if pending.op in ("prepare", "align"):
                        self._start_completed = True
                        self._consecutive_failures = 0
                        self._backoff_until = None
                    pending.result = RequestResult(
                        "reply", reply=obj, helper_number=child.number
                    )
                    pending.done = True
                    self._state = "idle"
                    self._last_used = self._clock()
                    matched = True
                elif self._state == "closed" and child.watched_reply_id == request_id:
                    child.watched_reply.set()
                    return
            if not matched:
                logger.warning(
                    "alignment helper dropped reply for request id %s", request_id
                )
                return
            if event == "error":
                logger.warning(
                    "alignment helper error for request %s: %s",
                    request_id,
                    obj.get("message", ""),
                )
            if pending is not None:
                pending.event.set()
            return
        logger.warning("alignment helper ignored non-protocol line: %s", text[:200])

    def _stderr_loop(self, child: _Child) -> None:
        stream = child.proc.stderr
        buf = bytearray()
        discarding = False
        recent: deque[float] = deque()

        def emit_line() -> None:
            nonlocal discarding
            line = bytes(buf).decode("utf-8", errors="replace")
            truncated = discarding
            buf.clear()
            discarding = False
            if not line and not truncated:
                return
            child.last_stderr = line
            now = self._clock()
            while recent and recent[0] <= now - 1.0:
                recent.popleft()
            if len(recent) >= STDERR_LINES_PER_SECOND:
                return
            recent.append(now)
            suffix = " (truncated)" if truncated else ""
            logger.warning("alignment helper stderr: %s%s", line, suffix)

        try:
            while True:
                chunk = stream.read1(4096)
                if not chunk:
                    break
                parts = chunk.split(b"\n")
                for index, part in enumerate(parts):
                    has_newline = index < len(parts) - 1
                    if not discarding:
                        remaining = MAX_STDERR_LINE - len(buf)
                        if len(part) > remaining:
                            buf.extend(part[:remaining])
                            discarding = True
                        else:
                            buf.extend(part)
                    if has_newline:
                        emit_line()
            if buf or discarding:
                emit_line()
        except (OSError, ValueError):
            pass
