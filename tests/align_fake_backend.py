"""A fake backend for the real helper entry point (``python -m app.helpers.align --backend
tests.align_fake_backend``), for the SPEC-ADDON-234 tests of what the helper itself does.

The spec says only that ``--backend`` names the module that imports ``whisperx`` and aligns, and
that the helper owns the models (at most two, least recently used out first) and the decoded
waveforms. The interface this module implements is therefore assumed, and stated once, here (the
real ``app/helpers/align_model.py`` must offer the same four names):

    load_model(language: str, cache_dir: str) -> object
        Downloads the wav2vec2 model if it is missing and loads it. Raises ``ValueError`` for a
        language that has no model (WhisperX's own error); any other exception is a failed load.
    load_audio(path: str) -> samples
        Decodes the whole file at 16 kHz mono. Raises when it cannot.
    decode_span(path: str, start: float, end: float) -> samples
        Decodes only ``[start, end]`` of the file, in memory. Raises when it cannot.
    align(model, samples, chunk_start: float, chunk_end: float, text: str, language: str,
          chars: bool) -> list[dict]
        WhisperX's ``segments``: a list of ``{"text", "start", "end", "words": [...],
        "chars": [...]}``. Raises when alignment fails.

``samples`` here is a numpy array (the helper takes its length / 16000 as the duration).

The environment of a helper is an allowlist, so the test steers this module through files under
``cache_dir``: ``backend.json`` (re-read at every call) and, as output, ``backend-events.jsonl``.

The fake media file a test passes as ``path`` is a text file ``seconds=<n> version=<v>``;
``unreadable`` in it, or a missing file, makes a decode raise. A whole-file decode returns
``16000 * seconds`` samples all equal to ``version``; a span decode returns ``16000 * (end -
start)`` samples all equal to ``-version``, so an ``align`` event shows which one it was given.

backend.json keys (all optional)
load_model: ``unsupported`` (list of languages that raise ``ValueError``); ``load_raise`` (a
            message, or a map language -> message); ``load_sleep``; ``load_stdout`` lines printed;
            ``load_fd_stdout`` lines written to file descriptor 1.
load_audio / decode_span: ``audio_sleep``; ``audio_hang``; ``decode_raise`` (message, span only).
align:      ``segments`` (a list of WhisperX segments to return); ``align_raise`` (message);
            ``stdout`` lines printed; ``fd_stdout`` lines written to fd 1; ``hang``; ``sleep``.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np


def _cache_dir_from_argv() -> str:
    # The environment is an allowlist, and the entry point need not pass the directory to the
    # backend before the first model load, so the command line of the helper is the source.
    argv = sys.argv
    return argv[argv.index("--cache-dir") + 1] if "--cache-dir" in argv else ""


_CACHE_DIR = _cache_dir_from_argv()
SUPPORTED = ("ja", "en", "ko", "zh", "de", "fr")


def _directive() -> dict:
    try:
        with open(os.path.join(_CACHE_DIR, "backend.json")) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _log(event: str, **fields) -> None:
    with open(os.path.join(_CACHE_DIR, "backend-events.jsonl"), "a") as fh:
        fh.write(json.dumps({"t": time.time(), "pid": os.getpid(), "event": event, **fields}) + "\n")


def _media(path: str) -> tuple[float, int]:
    with open(path) as fh:
        body = fh.read()
    if "unreadable" in body:
        raise RuntimeError(f"cannot decode {path}")
    seconds = float(re.search(r"seconds=([0-9.]+)", body).group(1))
    version = int(re.search(r"version=(-?[0-9]+)", body).group(1))
    return seconds, version


def load_model(language: str, cache_dir: str):
    d = _directive()
    _log("load_model", language=language, cache_dir=cache_dir)
    for line in d.get("load_stdout", []):
        print(line)
    for line in d.get("load_fd_stdout", []):
        os.write(1, (line + "\n").encode())
    if d.get("load_sleep"):
        time.sleep(float(d["load_sleep"]))
    if language in d.get("unsupported", []) or language not in SUPPORTED:
        raise ValueError(f"No default align-model for language: {language}")
    raised = d.get("load_raise")
    if isinstance(raised, dict):
        raised = raised.get(language)
    if raised:
        raise RuntimeError(raised)
    return {"language": language, "pid": os.getpid()}


def _audio_pause(d: dict) -> None:
    if d.get("audio_sleep"):
        time.sleep(float(d["audio_sleep"]))
    if d.get("audio_hang"):
        time.sleep(3600)


def load_audio(path: str):
    d = _directive()
    _log("load_audio", path=path)
    _audio_pause(d)
    seconds, version = _media(path)
    return np.full(int(16000 * seconds), float(version), dtype=np.float32)


def decode_span(path: str, start: float, end: float):
    d = _directive()
    _log("decode_span", path=path, start=start, end=end)
    _audio_pause(d)
    if d.get("decode_raise"):
        raise RuntimeError(d["decode_raise"])
    _seconds, version = _media(path)
    return np.full(max(int(16000 * (end - start)), 1), -float(version), dtype=np.float32)


def align(model, samples, chunk_start: float, chunk_end: float, text: str, language: str, chars: bool):
    d = _directive()
    _log(
        "align",
        language=language,
        model_language=model["language"],
        chars=chars,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        text=text,
        samples=int(len(samples)),
        marker=float(samples[0]) if len(samples) else None,
    )
    for line in d.get("stdout", []):
        print(line)
    for line in d.get("fd_stdout", []):
        os.write(1, (line + "\n").encode())
    if d.get("hang"):
        time.sleep(3600)
    if d.get("sleep"):
        time.sleep(float(d["sleep"]))
    if d.get("align_raise"):
        raise RuntimeError(d["align_raise"])
    if "segments" in d:
        return d["segments"]
    words = text.split()
    step = (chunk_end - chunk_start) / max(len(words), 1)
    glyphs = [c for c in text if not c.isspace()]
    cstep = (chunk_end - chunk_start) / max(len(glyphs), 1)
    return [{
        "text": text,
        "start": chunk_start,
        "end": chunk_end,
        "words": [
            {"word": w, "start": chunk_start + n * step, "end": chunk_start + (n + 1) * step}
            for n, w in enumerate(words)
        ],
        "chars": [
            {"char": c, "start": chunk_start + n * cstep, "end": chunk_start + (n + 1) * cstep}
            for n, c in enumerate(glyphs)
        ],
    }]
