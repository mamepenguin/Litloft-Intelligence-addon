"""BLIP caption helper entry point.

Protocol lines go out on a private duplicate of descriptor 1; descriptor 1 and
sys.stdout are pointed at stderr so libraries (including native ones) cannot
write on the protocol stream.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import queue
import sys
import threading
import traceback


def _read_exact(stream, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _input_loop(stream, frames: queue.Queue) -> None:
    while True:
        line = stream.readline()
        if not line:
            os._exit(0)
        try:
            header = json.loads(line)
        except (ValueError, TypeError):
            sys.stderr.write("blip helper: malformed request line\n")
            sys.stderr.flush()
            continue
        if not isinstance(header, dict):
            sys.stderr.write("blip helper: request is not an object\n")
            sys.stderr.flush()
            continue
        op = header.get("op")
        if op == "stop":
            os._exit(0)
        if op != "caption":
            sys.stderr.write(f"blip helper: unknown op {op!r}\n")
            sys.stderr.flush()
            continue
        count = int(header.get("bytes", 0))
        payload = _read_exact(stream, count)
        if len(payload) != count:
            sys.stderr.write("blip helper: short payload\n")
            sys.stderr.flush()
            os._exit(98)
        frames.put((header, payload))


def main(argv: list[str] | None = None) -> int:
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    sys.__stdout__ = sys.stderr
    protocol = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)

    def emit(event: dict) -> None:
        protocol.write(json.dumps(event) + "\n")
        protocol.flush()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--backend", default="app.helpers.blip_model")
    args = parser.parse_args(argv)

    frames: queue.Queue = queue.Queue()
    input_thread = threading.Thread(
        target=_input_loop,
        args=(sys.stdin.buffer, frames),
        name="blip-helper-input",
        daemon=True,
    )
    input_thread.start()

    # A normal return finalizes the interpreter while the daemon input thread holds
    # the stdin buffer lock, which aborts the process with SIGABRT.
    def leave(code: int) -> None:
        for stream in (sys.stdout, sys.stderr, protocol):
            try:
                stream.flush()
            except Exception:
                pass
        os._exit(code)

    try:
        backend = importlib.import_module(args.backend)
        prepare = getattr(backend, "prepare", None)
        if prepare is not None:
            prepare()
        emit({"event": "loading"})
        model = backend.load(args.model, args.cache_dir)
    except Exception:
        traceback.print_exc()
        leave(1)
    emit({"event": "ready"})

    from PIL import Image

    while True:
        header, payload = frames.get()
        request_id = header.get("id")
        mode = header.get("mode")
        if mode != "RGB":
            emit({
                "event": "error",
                "id": request_id,
                "message": f"unsupported image mode {mode!r}; expected 'RGB'",
            })
            continue
        try:
            width = int(header["width"])
            height = int(header["height"])
            image = Image.frombytes("RGB", (width, height), payload)
            text = backend.caption(
                model,
                image,
                int(header.get("max_tokens", 50)),
                int(header.get("num_beams", 1)),
            )
            if not isinstance(text, str):
                text = "" if text is None else str(text)
        except Exception as exc:
            emit({"event": "error", "id": request_id, "message": str(exc)})
            continue
        emit({"event": "caption", "id": request_id, "text": text})


if __name__ == "__main__":
    raise SystemExit(main())
