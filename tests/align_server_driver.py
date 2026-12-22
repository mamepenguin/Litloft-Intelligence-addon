"""A stand-in for the server process, for SPEC-ADDON-234 I8 (the helper leaves when the server ends,
by a clean exit or by being killed, even while it is busy).

It runs the real manager over the real helper entry point with the fake backend
(``tests/align_fake_backend.py``), gets a helper into the wanted state, prints ``READY`` and then,
when told ``go`` on standard input, ends: ``--exit kill`` kills itself with SIGKILL, ``--exit clean``
simply returns (no shutdown call: the helper must still leave).

Run as ``python tests/align_server_driver.py`` from the addon directory. The names of the manager
class and of ``app.workers.aligner._manager`` are the assumed ones of ``tests/align_helper_doubles.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--media", required=True)
    parser.add_argument("--state", choices=["busy", "idle"], required=True)
    parser.add_argument("--exit", choices=["kill", "clean"], required=True)
    args = parser.parse_args()
    sys.path.insert(0, os.getcwd())

    from app.helpers.align_manager import AlignHelperManager
    from app.workers import aligner

    command = [
        sys.executable,
        "-m",
        "app.helpers.align",
        "--cache-dir",
        args.cache_dir,
        "--backend",
        "tests.align_fake_backend",
    ]
    aligner._manager = AlignHelperManager(command=command)
    aligner.acquire_job()
    if args.state == "idle":
        assert aligner.load_waveform(args.media) is not None, "the first load must succeed"
    else:
        with open(os.path.join(args.cache_dir, "backend.json"), "w") as fh:
            json.dump({"audio_hang": True}, fh)
        threading.Thread(target=aligner.load_waveform, args=(args.media,), daemon=True).start()
        events = os.path.join(args.cache_dir, "backend-events.jsonl")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if os.path.exists(events) and '"load_audio"' in open(events).read():
                break
            time.sleep(0.05)
        else:
            raise SystemExit("the backend never received the request")
    print("READY", flush=True)
    sys.stdin.readline()
    if args.exit == "kill":
        os.kill(os.getpid(), signal.SIGKILL)


if __name__ == "__main__":
    main()
