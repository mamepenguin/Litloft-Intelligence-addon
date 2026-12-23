"""WhisperX alignment backend for the alignment helper process."""

from __future__ import annotations

import logging
import subprocess

import numpy as np

logger = logging.getLogger(__name__)

_whisperx = None

_ISO639_2_TO_1 = {
    "ara": "ar",
    "bul": "bg",
    "cat": "ca",
    "ces": "cs",
    "chi": "zh",
    "cze": "cs",
    "dan": "da",
    "deu": "de",
    "dut": "nl",
    "ell": "el",
    "eng": "en",
    "est": "et",
    "fas": "fa",
    "fin": "fi",
    "fra": "fr",
    "fre": "fr",
    "ger": "de",
    "gre": "el",
    "heb": "he",
    "hrv": "hr",
    "hun": "hu",
    "ita": "it",
    "jpn": "ja",
    "kor": "ko",
    "lav": "lv",
    "lit": "lt",
    "mal": "ml",
    "nld": "nl",
    "nno": "nn",
    "nor": "no",
    "per": "fa",
    "pol": "pl",
    "por": "pt",
    "ron": "ro",
    "rum": "ro",
    "rus": "ru",
    "slk": "sk",
    "slo": "sk",
    "slv": "sl",
    "spa": "es",
    "tha": "th",
    "tur": "tr",
    "ukr": "uk",
    "vie": "vi",
    "zho": "zh",
}


def _normalise_lang(language: str) -> str:
    code = (language or "").strip().lower()
    for separator in ("-", "_"):
        code = code.split(separator, 1)[0]
    return _ISO639_2_TO_1.get(code, code)


def _load_whisperx():
    global _whisperx
    if _whisperx is None:
        import whisperx

        _whisperx = whisperx
    return _whisperx


def prepare() -> None:
    """Import WhisperX before the helper reports its imports as done."""
    _load_whisperx()


def load_model(language: str, cache_dir: str):
    """Load the wav2vec2 model for ``language`` from ``cache_dir`` (downloading if needed)."""
    lang = _normalise_lang(language)
    if not lang:
        raise ValueError(f"No default align-model for language: {language}")
    whisperx = _load_whisperx()
    logger.info("align_model: loading wav2vec2 model lang=%s", lang)
    return whisperx.load_align_model(
        language_code=lang,
        device="cpu",
        model_dir=str(cache_dir),
    )


def load_audio(path: str):
    """Decode the whole file to 16 kHz mono samples."""
    whisperx = _load_whisperx()
    return whisperx.load_audio(path)


def decode_span(path: str, start: float, end: float):
    """Decode only ``[start, end]`` of the file to 16 kHz mono samples in memory."""
    start = float(start)
    end = float(end)
    if end <= start:
        raise ValueError("span end must be after start")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
        "-i", path,
        "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {path}: {proc.stderr.decode('utf-8', 'replace')[-300:]}"
        )
    usable = len(proc.stdout) - len(proc.stdout) % 4
    return np.frombuffer(proc.stdout[:usable], dtype=np.float32).copy()


def align(
    model,
    samples,
    chunk_start: float,
    chunk_end: float,
    text: str,
    language: str,
    chars: bool,
):
    """Align ``text`` in the window and return WhisperX's segments."""
    whisperx = _load_whisperx()
    net, metadata = model
    transcript = [{
        "start": float(chunk_start),
        "end": float(chunk_end),
        "text": text,
    }]
    result = whisperx.align(
        transcript=transcript,
        model=net,
        align_model_metadata=metadata,
        audio=samples,
        device="cpu",
        return_char_alignments=bool(chars),
    )
    segments = result.get("segments") if isinstance(result, dict) else None
    return segments or []
