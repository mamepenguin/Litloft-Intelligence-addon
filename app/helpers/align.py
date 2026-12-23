"""Forced-alignment helper entry point.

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
from collections import OrderedDict

_MAX_MODELS = 2
_SAMPLE_RATE = 16000


def _input_loop(stream, ops: queue.Queue) -> None:
    while True:
        line = stream.readline()
        if not line:
            os._exit(0)
        try:
            header = json.loads(line)
        except (ValueError, TypeError):
            sys.stderr.write("align helper: malformed request line\n")
            sys.stderr.flush()
            continue
        if not isinstance(header, dict):
            sys.stderr.write("align helper: request is not an object\n")
            sys.stderr.flush()
            continue
        op = header.get("op")
        if op == "stop":
            os._exit(0)
        if op not in ("load", "prepare", "align", "release"):
            sys.stderr.write(f"align helper: unknown op {op!r}\n")
            sys.stderr.flush()
            continue
        ops.put(header)


def _release_memory() -> None:
    try:
        memory = importlib.import_module("app.utils.memory")
        memory.release_freed_memory()
        return
    except Exception:
        pass
    try:
        import gc

        gc.collect()
    except Exception:
        pass
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _reduce_segments(segments, chars: bool) -> list[list[dict]]:
    key = "chars" if chars else "words"
    token_key = "char" if chars else "word"
    out: list[list[dict]] = []
    for segment in segments or []:
        if isinstance(segment, list):
            items = segment
        elif isinstance(segment, dict):
            items = segment.get(key) or []
        else:
            items = []
        reduced: list[dict] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            token = item.get(token_key)
            if token is None:
                continue
            entry = {token_key: token}
            if item.get("start") is not None:
                entry["start"] = item["start"]
            if item.get("end") is not None:
                entry["end"] = item["end"]
            reduced.append(entry)
        out.append(reduced)
    return out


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
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--backend", default="app.helpers.align_model")
    args = parser.parse_args(argv)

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
    except Exception:
        traceback.print_exc()
        leave(1)
    emit({"event": "loading"})
    emit({"event": "ready"})

    ops: queue.Queue = queue.Queue()
    input_thread = threading.Thread(
        target=_input_loop,
        args=(sys.stdin.buffer, ops),
        name="align-helper-input",
        daemon=True,
    )
    input_thread.start()

    models: OrderedDict[str, object] = OrderedDict()
    waveforms: dict[str, object] = {}

    def get_model(language: str):
        if language in models:
            models.move_to_end(language)
            return models[language]
        model = backend.load_model(language, args.cache_dir)
        while len(models) >= _MAX_MODELS:
            models.popitem(last=False)
        models[language] = model
        return model

    while True:
        header = ops.get()
        op = header.get("op")
        request_id = header.get("id")
        if op == "release":
            models.clear()
            waveforms.clear()
            _release_memory()
            continue
        try:
            if op == "load":
                path = header.get("path")
                try:
                    samples = backend.load_audio(path)
                except Exception:
                    waveforms.pop(path, None)
                    emit({"event": "outcome", "id": request_id, "outcome": "unreachable"})
                    continue
                waveforms[path] = samples
                emit({
                    "event": "loaded",
                    "id": request_id,
                    "seconds": len(samples) / float(_SAMPLE_RATE),
                })
            elif op == "prepare":
                language = header.get("language")
                try:
                    get_model(language)
                except ValueError:
                    emit({"event": "outcome", "id": request_id, "outcome": "unsupported"})
                    continue
                except Exception:
                    emit({"event": "outcome", "id": request_id, "outcome": "load_failed"})
                    continue
                emit({"event": "prepared", "id": request_id})
            else:
                path = header.get("path")
                language = header.get("language")
                chars = bool(header.get("chars"))
                try:
                    model = get_model(language)
                except ValueError:
                    emit({"event": "outcome", "id": request_id, "outcome": "unsupported"})
                    continue
                except Exception:
                    emit({"event": "outcome", "id": request_id, "outcome": "load_failed"})
                    continue
                span = header.get("span")
                if span is None:
                    samples = waveforms.get(path)
                    if samples is None:
                        emit({"event": "outcome", "id": request_id, "outcome": "unreachable"})
                        continue
                    chunk_start = float(header.get("chunk_start", 0.0))
                    chunk_end = float(header.get("chunk_end", chunk_start))
                else:
                    span_start, span_end = float(span[0]), float(span[1])
                    try:
                        samples = backend.decode_span(path, span_start, span_end)
                    except Exception:
                        emit({"event": "outcome", "id": request_id, "outcome": "unreachable"})
                        continue
                    chunk_start = 0.0
                    chunk_end = span_end - span_start
                try:
                    segments = backend.align(
                        model,
                        samples,
                        chunk_start,
                        chunk_end,
                        header.get("text", ""),
                        language,
                        chars,
                    )
                except Exception as exc:
                    emit({"event": "error", "id": request_id, "message": str(exc)})
                    continue
                emit({
                    "event": "aligned",
                    "id": request_id,
                    "segments": _reduce_segments(segments, chars),
                })
        except Exception as exc:
            emit({"event": "error", "id": request_id, "message": str(exc)})


if __name__ == "__main__":
    raise SystemExit(main())
