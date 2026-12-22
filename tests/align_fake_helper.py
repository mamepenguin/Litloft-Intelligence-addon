"""A fake alignment helper process for the SPEC-ADDON-234 manager and aligner tests.

It speaks the helper protocol of the spec (one JSON line per message, no binary payload) with no
model and no audio. What it does is steered by ``<state-dir>/directive.json``, which it re-reads at
every start, request and stop, so a test changes the behaviour of the next event by rewriting the
file. Everything it observes goes to ``<state-dir>/events.jsonl``, one JSON object per line.

This script stands in for the helper only where the manager owns the behaviour (reply matching,
deadlines, back-off, process groups, which request was written when). What the helper itself must
do (the LRU of two models, the waveform cache, the outcome of each failure) is tested against the
real entry point over ``tests/align_fake_backend.py``.

Directive keys (all optional)

start:   ``start_sleep`` seconds before anything; ``start_noise`` lines printed to stdout first;
         ``die_before_loading`` / ``die_before_ready`` (``"kill"`` or an exit code);
         ``never_loading`` / ``never_ready`` (sleep forever); ``loading_sleep`` seconds between
         ``loading`` and ``ready``; ``grandchild`` (spawn a process in the same group);
         ``die_when_idle`` seconds after ``ready`` with no request -> exit ``idle_exit_code``;
         ``stall_after`` N: after the N-th request that carries an id has been answered, stop reading
         standard input for good (a pipe that fills up blocks the manager's next write).
request: ``ops`` maps an op (``load``, ``prepare``, ``align``) to a request directive and ``nth``
         maps the ordinal of a request (1 for the first request that carries an id, as a string)
         to one; ``nth`` wins. A request directive has: ``gate`` (wait until the file
         ``<state-dir>/go-<ordinal>`` exists before replying); ``sleep`` seconds before the
         reply; ``hang`` (never reply); ``die`` (``"kill"`` or an exit code, before the reply);
         ``error`` (reply an ``error`` event with that message); ``outcome`` (reply an
         ``outcome`` event); ``reply`` (a whole reply object, its ``id`` is filled in);
         ``seconds`` (for ``loaded``); ``segments`` (for ``aligned``); ``foreign_before`` (list of
         ``{"id_offset": n, "event": {...}}`` replied first, for the id of this request plus
         ``n``); ``stdout_noise`` (lines printed before the reply); ``malformed_before`` (a
         non-JSON line before the reply); ``stderr_lines``.
stop:    ``stop_ignore`` (keep serving); ``stop_delay`` seconds before exiting.
"""

from __future__ import annotations

import argparse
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


def _default_segments(header: dict) -> list:
    text = header.get("text", "")
    start = float(header.get("chunk_start", 0.0))
    end = float(header.get("chunk_end", start + 1.0))
    if header.get("chars"):
        tokens = [c for c in text if not c.isspace()]
        key = "char"
    else:
        tokens = text.split()
        key = "word"
    step = (end - start) / max(len(tokens), 1)
    return [[
        {key: tok, "start": start + n * step, "end": start + (n + 1) * step}
        for n, tok in enumerate(tokens)
    ]]


def _request(header: dict) -> None:
    global REQUESTS_SEEN
    REQUESTS_SEEN += 1
    n = REQUESTS_SEEN
    op = header["op"]
    rid = header.get("id")
    d = _directive()
    rd = dict((d.get("ops") or {}).get(op) or {})
    rd.update((d.get("nth") or {}).get(str(n)) or {})
    _log("request", n=n, op=op, id=rid, req=header, keys=sorted(header))
    if rd.get("die") is not None:
        _log("dying", where="request", n=n)
        _die(rd["die"])
    for k in range(int(rd.get("stderr_lines", 0))):
        sys.stderr.write(f"fake-helper-stderr-{k}\n")
    sys.stderr.flush()
    for line in rd.get("stdout_noise", []):
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    if rd.get("malformed_before"):
        sys.stdout.write("this is not json {\n")
        sys.stdout.flush()
    if rd.get("hang"):
        time.sleep(3600)
    if rd.get("gate"):
        gate = os.path.join(STATE, f"go-{n}")
        while not os.path.exists(gate):
            time.sleep(0.01)
    if rd.get("sleep"):
        time.sleep(float(rd["sleep"]))
    for foreign in rd.get("foreign_before", []):
        _emit({**foreign["event"], "id": rid + int(foreign["id_offset"])})
    if rd.get("reply") is not None:
        reply = {**rd["reply"], "id": rid}
    elif rd.get("error") is not None:
        reply = {"event": "error", "id": rid, "message": rd["error"]}
    elif rd.get("outcome") is not None:
        reply = {"event": "outcome", "id": rid, "outcome": rd["outcome"]}
    elif op == "load":
        reply = {"event": "loaded", "id": rid, "seconds": float(rd.get("seconds", 12.5))}
    elif op == "prepare":
        reply = {"event": "prepared", "id": rid}
    else:
        segments = rd["segments"] if "segments" in rd else _default_segments(header)
        reply = {"event": "aligned", "id": rid, "segments": segments}
    _emit(reply)
    _log("reply", n=n, id=rid, kind=reply["event"])
    if d.get("stall_after") and n >= int(d["stall_after"]):
        _log("stalled", n=n)
        time.sleep(3600)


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
        if op == "release":
            _log("release", keys=sorted(header))
            continue
        if op not in ("load", "prepare", "align"):
            _log("protocol_error", why="unknown op", op=op)
            os._exit(97)
        _request(header)


if __name__ == "__main__":
    main()
