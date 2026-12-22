"""Manager for a long-lived BLIP helper child process."""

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

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 300.0
LOADING_TIMEOUT = 120.0
READY_TIMEOUT = 900.0
STOP_TIMEOUT = 10.0
SHUTDOWN_GRACE = 8.0
BACKOFF_SECONDS = 300.0
STDERR_LINES_PER_SECOND = 10
MAX_STDERR_LINE = 2048

DEFAULT_COMMAND = [
    sys.executable,
    "-m",
    "app.helpers.blip",
    "--model",
    "",
    "--cache-dir",
    "",
    "--backend",
    "app.helpers.blip_model",
]

_ENV_EXACT = frozenset({
    "PYTHONUNBUFFERED",
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TZ",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
})

_ENV_PREFIXES = (
    "HF_",
    "HUGGING_FACE_",
    "HUGGINGFACE_",
    "TRANSFORMERS_",
    "TORCH_",
    "PYTORCH_",
    "TOKENIZERS_",
    "OMP_",
    "MKL_",
    "KMP_",
    "OPENBLAS_",
    "MALLOC_",
    "XDG_",
)


class _Pending:
    def __init__(self, request_id: int) -> None:
        self.id = request_id
        self.event = threading.Event()
        self.result: str | None = None
        self.done = False


class _Child:
    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc
        self.write_lock = threading.Lock()
        self.reader_eof = threading.Event()
        self.watched_reply_id: int | None = None
        self.watched_reply = threading.Event()
        self.last_stderr: str | None = None
        self.threads: list[threading.Thread] = []

    def start_threads(self, manager: "HelperManager") -> None:
        for target, name in (
            (manager._reader_loop, "blip-helper-stdout"),
            (manager._stderr_loop, "blip-helper-stderr"),
        ):
            thread = threading.Thread(
                target=target,
                args=(self,),
                name=name,
                daemon=True,
            )
            self.threads.append(thread)
            thread.start()


def _helper_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for name, value in os.environ.items():
        if name in _ENV_EXACT or name.startswith(_ENV_PREFIXES):
            env[name] = value
    env["PYTHONUNBUFFERED"] = "1"
    return env


class HelperManager:
    """Owns at most one helper process and its protocol."""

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
        self._supervisor_stop = threading.Event()
        self._supervisor = threading.Thread(
            target=self._supervisor_loop,
            name="blip-helper-supervisor",
            daemon=True,
        )
        self._supervisor.start()

    @property
    def state(self) -> str:
        return self._state

    # -- requests ----------------------------------------------------------------------------

    def caption(self, image, *, max_tokens: int, num_beams: int) -> str | None:
        raw = image.tobytes()
        width, height = image.size
        mode = image.mode

        with self._state_lock:
            if self._state == "closed":
                return None
            serial = self._failed_start_serial
            now = self._clock()
            if (
                self._backoff_until is not None
                and now < self._backoff_until
                and self._state == "absent"
            ):
                return None
            self._active_requests += 1

        try:
            with self._request_lock:
                with self._state_lock:
                    if self._state == "closed":
                        return None
                    if self._failed_start_serial != serial:
                        return None
                    now = self._clock()
                    if (
                        self._backoff_until is not None
                        and now < self._backoff_until
                    ):
                        return None
                setup = self._prepare_request(
                    raw, width, height, mode, max_tokens, num_beams
                )
                if setup is None:
                    return None
                child, pending, header = setup
                writer = threading.Thread(
                    target=self._write_request,
                    args=(child, header, raw),
                    name="blip-helper-writer",
                    daemon=True,
                )
                writer.start()
                while not pending.event.wait(0.05):
                    self._clock()
                return pending.result
        finally:
            with self._state_lock:
                self._active_requests -= 1

    def _prepare_request(
        self,
        raw: bytes,
        width: int,
        height: int,
        mode: str,
        max_tokens: int,
        num_beams: int,
    ):
        replacement_used = False
        while True:
            with self._state_lock:
                state = self._state
                if state == "closed":
                    return None
                if state == "idle":
                    child = self._child
                    if child is not None and self._child_alive_locked(child):
                        return self._begin_request_locked(
                            child, raw, width, height, mode, max_tokens, num_beams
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
                    return None
                replacement_used = True
                self._discard_dead_idle(child)
                continue
            outcome = self._start_and_wait()
            if outcome in ("ready", "stopped"):
                continue
            return None

    def _begin_request_locked(
        self,
        child: _Child,
        raw: bytes,
        width: int,
        height: int,
        mode: str,
        max_tokens: int,
        num_beams: int,
    ):
        now = self._clock()
        self._next_request_id += 1
        request_id = self._next_request_id
        pending = _Pending(request_id)
        self._pending = pending
        self._state = "busy"
        self._request_deadline = now + REQUEST_TIMEOUT
        header = {
            "op": "caption",
            "id": request_id,
            "width": int(width),
            "height": int(height),
            "mode": mode,
            "bytes": len(raw),
            "max_tokens": int(max_tokens),
            "num_beams": int(num_beams),
        }
        return child, pending, header

    def _write_request(self, child: _Child, header: dict, payload: bytes) -> None:
        line = (json.dumps(header, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with child.write_lock:
                stream = child.proc.stdin
                if stream is None:
                    return
                stream.write(line)
                stream.flush()
                stream.write(payload)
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
                logger.warning("BLIP helper failed to start: %s", exc)
                with self._state_lock:
                    if self._state != "closed":
                        self._state = "absent"
                        self._phase = None
                        self._record_failed_start_locked()
                return False
            child = _Child(proc)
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
                self._state = "absent"
            code = self._resolve_exit_code(child, child.proc.poll())
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.warning(
                "BLIP helper found dead before a request (exit code %s); replacing",
                code,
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
        try:
            with child.write_lock:
                stream = child.proc.stdin
                if stream is not None:
                    stream.write(b'{"op":"stop"}\n')
                    stream.flush()
        except Exception:
            pass

    def shutdown(self) -> None:
        pending = None
        with self._state_lock:
            was_idle = self._state == "idle"
            if self._state == "busy" and self._pending is not None:
                if self._child is not None:
                    self._child.watched_reply_id = self._pending.id
            self._state = "closed"
            self._phase = None
            pending = self._pending
            self._pending = None
            if pending is not None and not pending.done:
                pending.result = None
                pending.done = True
                pending.event.set()

        with self._lifecycle_lock:
            with self._state_lock:
                child = self._child
                self._child = None
                self._phase = None
            if child is not None:
                started = self._clock()
                stop_sent = was_idle
                if was_idle:
                    self._send_stop(child)
                while True:
                    if child.proc.poll() is not None:
                        break
                    if self._clock() - started >= SHUTDOWN_GRACE:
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
                logger.exception("BLIP helper supervisor failed")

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
                    self._phase == "waiting_loading"
                    and now - self._started_at >= LOADING_TIMEOUT
                ):
                    action = ("failed_start", child, "timeout_loading", None)
                elif (
                    self._phase == "loading"
                    and now - self._loading_at >= READY_TIMEOUT
                ):
                    action = ("failed_start", child, "timeout_ready", None)
            elif state == "idle":
                if child is not None and dead:
                    action = ("idle_exit", child, "exit", code)
            elif state == "busy":
                if child is not None and dead:
                    action = ("busy_exit", child, "exit", code)
                elif now >= self._request_deadline:
                    action = ("request_timeout", child, "timeout", None)
            elif state == "stopping":
                if child is not None and dead:
                    action = ("stopping_exit", child, "exit", code)
                elif now - self._stop_started_at >= STOP_TIMEOUT:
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
            if reason == "exit":
                code = self._resolve_exit_code(child, code)
                self._kill_and_reap(child)
                if code is None:
                    code = child.proc.returncode
                where = "ready" if phase == "loading" else "loading"
                if child.last_stderr:
                    logger.warning(
                        "BLIP helper failed to start: exited with code %s before %s: %s",
                        code,
                        where,
                        child.last_stderr,
                    )
                else:
                    logger.warning(
                        "BLIP helper failed to start: exited with code %s before %s",
                        code,
                        where,
                    )
            elif reason == "timeout_loading":
                logger.warning(
                    "BLIP helper failed to start: timed out waiting for loading "
                    "line after 120s deadline"
                )
                self._kill_and_reap(child)
            else:
                logger.warning(
                    "BLIP helper failed to start: timed out waiting for ready "
                    "line after 900s deadline"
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
                if self._state != "closed":
                    self._state = "absent"
            code = self._resolve_exit_code(child, code)
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.warning("BLIP helper exited while idle with code %s", code)

    def _handle_busy_exit(self, child: _Child, code) -> None:
        with self._lifecycle_lock:
            with self._state_lock:
                if self._child is not child or self._state != "busy":
                    return
                self._child = None
                self._phase = None
                pending = self._pending
                self._pending = None
                if pending is not None:
                    pending.result = None
                    pending.done = True
                if self._state != "closed":
                    self._state = "absent"
            code = self._resolve_exit_code(child, code)
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.warning(
                "BLIP helper exited with code %s while serving a request", code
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
                pending = self._pending
                self._pending = None
                if pending is not None:
                    pending.result = None
                    pending.done = True
                if self._state != "closed":
                    self._state = "absent"
            logger.warning(
                "BLIP helper request timed out after 300s deadline; killing helper"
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
                if self._state != "closed":
                    self._state = "absent"
            code = self._resolve_exit_code(child, code)
            self._kill_and_reap(child)
            if code is None:
                code = child.proc.returncode
            logger.info("BLIP helper stopped with code %s", code)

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
                if self._state != "closed":
                    self._state = "absent"
            logger.warning(
                "BLIP helper stop timed out after 10s; killing helper"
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
            proc.wait()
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
            logger.warning("BLIP helper ignored non-protocol line: %s", text[:200])
            return
        if not isinstance(obj, dict):
            logger.warning("BLIP helper ignored non-protocol line: %s", text[:200])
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
                logger.warning("BLIP helper ignored unexpected loading line")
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
                    self._consecutive_failures = 0
                    self._backoff_until = None
                    self._last_used = now
                    self._ready_serial += 1
                    matched = True
            if not matched:
                logger.warning("BLIP helper ignored unexpected ready line")
            else:
                logger.info(
                    "BLIP helper ready (pid %d, %.1fs from start)",
                    child.proc.pid,
                    elapsed,
                )
            return
        if event in ("caption", "error"):
            request_id = obj.get("id")
            if not isinstance(request_id, int) or isinstance(request_id, bool):
                logger.warning(
                    "BLIP helper ignored non-protocol line: %s", text[:200]
                )
                return
            if event == "caption":
                value = obj.get("text")
                if not isinstance(value, str):
                    logger.warning(
                        "BLIP helper ignored non-protocol line: %s", text[:200]
                    )
                    return
                message = ""
            else:
                value = None
                raw_message = obj.get("message")
                message = (
                    raw_message
                    if isinstance(raw_message, str)
                    else ("" if raw_message is None else str(raw_message))
                )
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
                    pending.result = value
                    pending.done = True
                    self._pending = None
                    self._state = "idle"
                    self._last_used = self._clock()
                    matched = True
                elif (
                    self._state == "closed"
                    and child.watched_reply_id == request_id
                ):
                    child.watched_reply.set()
            if not matched:
                logger.warning(
                    "BLIP helper dropped reply for request id %s", request_id
                )
                return
            if event == "error":
                logger.warning(
                    "BLIP helper error for request %s: %s", request_id, message
                )
            pending.event.set()
            return
        logger.warning("BLIP helper ignored non-protocol line: %s", text[:200])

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
            logger.warning("BLIP helper stderr: %s%s", line, suffix)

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
