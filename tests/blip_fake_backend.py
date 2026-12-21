"""A fake backend for the real helper entry point (``python -m app.helpers.blip --backend
tests.blip_fake_backend``), for the SPEC-ADDON-229 tests of what the helper itself does.

The interface this module implements is assumed (the spec says only that ``--backend`` names the
module that loads the model and makes a caption, and that the helper makes the same
BlipProcessor/generate/decode calls as before). It is stated once, here:

    load(model_id: str, cache_dir: str) -> object
    caption(model: object, image: PIL.Image.Image, max_tokens: int, num_beams: int) -> str

``image`` is an RGB PIL image rebuilt from the bytes of the request. The helper passes
nothing else. The environment of a helper is an allowlist, so the test steers this module
through files under ``cache_dir``: ``backend.json`` (re-read at every call) and, as output,
``backend-events.jsonl``.

backend.json keys (all optional)
load:    ``load_stdout`` lines printed to stdout; ``load_fd_stdout`` lines written to file
         descriptor 1; ``load_sleep``; ``load_raise`` (message).
caption: ``stdout`` lines printed; ``fd_stdout`` lines written to fd 1; ``forge`` (print protocol
         lines for ids 0..200 that claim to be replies); ``stderr_lines``; ``sleep``; ``hang``;
         ``raise`` (message); ``text``; ``exit`` (exit code, hard).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

_CACHE_DIR = ""


def _directive() -> dict:
    try:
        with open(os.path.join(_CACHE_DIR, "backend.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _log(event: str, **fields) -> None:
    with open(os.path.join(_CACHE_DIR, "backend-events.jsonl"), "a") as fh:
        fh.write(json.dumps({"t": time.time(), "pid": os.getpid(), "event": event, **fields}) + "\n")


def load(model_id: str, cache_dir: str):
    global _CACHE_DIR
    _CACHE_DIR = cache_dir
    d = _directive()
    _log("load", model=model_id, cache_dir=cache_dir)
    for line in d.get("load_stdout", []):
        print(line)
    for line in d.get("load_fd_stdout", []):
        os.write(1, (line + "\n").encode())
    if d.get("load_sleep"):
        time.sleep(float(d["load_sleep"]))
    if d.get("load_raise"):
        raise RuntimeError(d["load_raise"])
    return {"model": model_id}


def caption(model, image, max_tokens: int, num_beams: int) -> str:
    d = _directive()
    digest = hashlib.sha1(image.tobytes()).hexdigest()
    _log(
        "caption",
        mode=image.mode,
        size=list(image.size),
        sha1=digest,
        max_tokens=max_tokens,
        num_beams=num_beams,
        model=model["model"],
    )
    for line in d.get("stdout", []):
        print(line)
    for line in d.get("fd_stdout", []):
        os.write(1, (line + "\n").encode())
    if d.get("forge"):
        for n in range(201):
            print(json.dumps({"event": "caption", "id": n, "text": "FORGED"}))
        print(json.dumps({"event": "ready"}))
    for n in range(int(d.get("stderr_lines", 0))):
        sys.stderr.write(f"backend-stderr-{n}\n")
    if d.get("exit") is not None:
        os._exit(int(d["exit"]))
    if d.get("hang"):
        time.sleep(3600)
    if d.get("sleep"):
        time.sleep(float(d["sleep"]))
    if d.get("raise"):
        raise RuntimeError(d["raise"])
    if d.get("text") is not None:
        return d["text"]
    return f"fake:{digest[:10]}:{image.size[0]}x{image.size[1]}:{max_tokens}:{num_beams}"
