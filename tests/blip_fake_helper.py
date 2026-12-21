"""A fake BLIP helper process for the SPEC-ADDON-229 manager tests.

It speaks the helper protocol of the spec (one JSON line per request followed by exactly
``bytes`` raw bytes on stdin; ``loading``, ``ready``, ``caption`` and ``error`` lines on
stdout) with no model. What it does is steered by ``<state-dir>/directive.json``, which it
re-reads at every start, request and stop, so a test changes the behaviour of the next event
by rewriting the file. Everything it observes goes to ``<state-dir>/events.jsonl``, one JSON
object per line.

This script stands in for the helper only where the manager owns the behaviour (reply
matching, deadlines, back-off, process groups). What the helper itself must do (stdout
hygiene, seeing ``stop`` while busy) is tested against the real entry point over
``tests/blip_fake_backend.py``.

Directive keys (all optional)

start:   ``start_sleep`` seconds before anything; ``start_noise`` lines printed to stdout first;
         ``die_before_loading`` / ``die_before_ready`` (``"kill"`` or an exit code);
         ``never_loading`` / ``never_ready`` (sleep forever); ``loading_sleep`` seconds between
         ``loading`` and ``ready``; ``grandchild`` (spawn a process in the same group);
         ``die_when_idle`` seconds after ``ready`` with no request -> exit ``idle_exit_code``.
request: ``sleep`` seconds before the reply; ``hang`` (never reply); ``die`` (``"kill"`` or an
         exit code, before the reply); ``ignore_read`` (read the header and never read the
         bytes); ``text``; ``error`` (reply an error line with that message);
         ``foreign_before`` (list of ``{"id_offset": n, "text": s}`` replied first, for the id
         of this request plus ``n``); ``stdout_noise`` (lines printed before the reply);
         ``stderr_lines`` / ``stderr_line_length`` / ``stderr_bytes`` / ``stderr_long`` (one
         line of that many characters), written to stderr first.
stop:    ``stop_ignore`` (keep serving); ``stop_delay`` seconds before exiting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time

STATE = ""
REQUESTS_SEEN = 0


def _log(event: str, **fields) -> None:
    record = {"t": time.time(), "pid": os.getpid(), "event": event, **fields}
    with open(os.path.join(STATE, "events.jsonl"), "a") as fh:
        fh.write(json.dumps(record) + "\n")


def _directive() -> dict:
    try:
        with open(os.path.join(STATE, "directive.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _emit(obj) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _die(how) -> None:
    if how == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
        time.sleep(60)
    os._exit(int(how))


def _environ() -> dict:
    with open("/proc/self/environ", "rb") as fh:
        raw = fh.read().split(b"\0")
    out = {}
    for item in raw:
        if item:
            key, _, value = item.partition(b"=")
            out[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return out


def _read_exact(stream, n: int) -> bytes:
    data = stream.read(n)
    return data if data is not None else b""


def _start(args) -> None:
    d = _directive()
    fd_open = None
    if args.leak_fd >= 0:
        try:
            os.fstat(args.leak_fd)
            fd_open = True
        except OSError:
            fd_open = False
    _log(
        "start",
        ppid=os.getppid(),
        pgid=os.getpgid(0),
        sid=os.getsid(0),
        cwd=os.getcwd(),
        argv=sys.argv,
        env=_environ(),
        open_fds=sorted(int(n) for n in os.listdir("/proc/self/fd")),
        leak_fd_open=fd_open,
    )
    if d.get("start_sleep"):
        time.sleep(float(d["start_sleep"]))
    if d.get("grandchild"):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(600)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        _log("grandchild", grandchild=child.pid)
    for line in d.get("start_noise", []):
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    if d.get("die_before_loading") is not None:
        _log("dying", where="before_loading")
        _die(d["die_before_loading"])
    if d.get("never_loading"):
        time.sleep(3600)
    _emit({"event": "loading"})
    _log("loading")
    if d.get("loading_sleep"):
        time.sleep(float(d["loading_sleep"]))
    if d.get("die_before_ready") is not None:
        _log("dying", where="before_ready")
        _die(d["die_before_ready"])
    if d.get("never_ready"):
        time.sleep(3600)
    _emit({"event": "ready"})
    _log("ready")
    if d.get("die_when_idle"):
        delay = float(d["die_when_idle"])

        def _idle_death() -> None:
            time.sleep(delay)
            if REQUESTS_SEEN == 0:
                _log("dying", where="idle")
                _die(d.get("idle_exit_code", 7))

        threading.Thread(target=_idle_death, daemon=True).start()


def _caption(stdin, header: dict) -> None:
    global REQUESTS_SEEN
    REQUESTS_SEEN += 1
    d = _directive()
    _log("header", id=header.get("id"), keys=sorted(header), bytes=header.get("bytes"))
    if d.get("ignore_read"):
        time.sleep(3600)
    payload = _read_exact(stdin, int(header["bytes"]))
    if len(payload) != int(header["bytes"]):
        _log("protocol_error", why="short payload", got=len(payload), want=header["bytes"])
        os._exit(98)
    digest = hashlib.sha1(payload).hexdigest()
    _log(
        "request",
        id=header["id"],
        width=header["width"],
        height=header["height"],
        mode=header["mode"],
        op=header["op"],
        bytes=header["bytes"],
        sha1=digest,
        max_tokens=header["max_tokens"],
        num_beams=header["num_beams"],
        keys=sorted(header),
    )
    if d.get("die") is not None:
        _log("dying", where="request")
        _die(d["die"])
    if d.get("stderr_lines"):
        line = "e" * int(d.get("stderr_line_length", 20))
        for n in range(int(d["stderr_lines"])):
            sys.stderr.write(f"stderr-line-{n} {line}\n")
        sys.stderr.flush()
    if d.get("stderr_bytes"):
        chunk = ("x" * 1023 + "\n") * 64
        sent = 0
        while sent < int(d["stderr_bytes"]):
            sys.stderr.write(chunk)
            sent += len(chunk)
        sys.stderr.flush()
    if d.get("stderr_long"):
        sys.stderr.write("L" * int(d["stderr_long"]) + "\n")
        sys.stderr.flush()
    for line in d.get("stdout_noise", []):
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    if d.get("hang"):
        time.sleep(3600)
    if d.get("sleep"):
        time.sleep(float(d["sleep"]))
    for foreign in d.get("foreign_before", []):
        _emit({"event": "caption", "id": header["id"] + int(foreign["id_offset"]), "text": foreign["text"]})
    if d.get("error") is not None:
        _emit({"event": "error", "id": header["id"], "message": d["error"]})
        _log("reply", id=header["id"], kind="error")
        return
    text = d.get("text")
    if text is None:
        text = (
            f"cap:{digest[:10]}:{header['width']}x{header['height']}:{header['mode']}"
            f":{header['max_tokens']}:{header['num_beams']}"
        )
    _emit({"event": "caption", "id": header["id"], "text": text})
    _log("reply", id=header["id"], kind="caption")


def main() -> None:
    global STATE
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--leak-fd", type=int, default=-1)
    args = parser.parse_args()
    STATE = args.state_dir
    _start(args)
    stdin = sys.stdin.buffer
    while True:
        line = stdin.readline()
        if not line:
            _log("eof")
            return
        try:
            header = json.loads(line)
            op = header["op"]
        except (ValueError, KeyError, TypeError):
            _log("protocol_error", why="bad header", line=line[:200].decode("latin-1"))
            os._exit(99)
        if op == "stop":
            d = _directive()
            _log("stop")
            if d.get("stop_ignore"):
                continue
            if d.get("stop_delay"):
                time.sleep(float(d["stop_delay"]))
            with open(os.path.join(STATE, f"graceful-{os.getpid()}"), "w") as fh:
                fh.write("1")
            _log("exit", how="stop")
            return
        if op != "caption":
            _log("protocol_error", why="unknown op", op=op)
            os._exit(97)
        _caption(stdin, header)


if __name__ == "__main__":
    main()
