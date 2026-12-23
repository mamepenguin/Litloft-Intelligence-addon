"""Forced alignment client for the refine and follow-up workers.

Alignment runs in a helper process that owns the wav2vec2 models and the
decoded waveforms. This module sends the helper its requests, keeps the
server-side post-processing of WhisperX's segments, and counts the jobs
that hold the helper.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import app.config as config
from app.helpers.align_manager import AlignHelperManager

logger = logging.getLogger(__name__)

_ALIGN_TIMEOUT = 120.0
_WINDOW_BUDGET_SECONDS = 150.0
_LOCK_WAIT_SECONDS = 10.0
_IDLE_LINGER_SECONDS = 60.0
# Why not compare without slack: the helper rounds word times to milliseconds,
# so a word at the window edge can overshoot it by up to half a millisecond.
_EDGE_SLACK_SECONDS = 0.0006

_manager: AlignHelperManager | None = None
_manager_lock = threading.Lock()
_closed = False

_state_lock = threading.Lock()
_active_jobs: int = 0
_last_request_at: float = 0.0
_last_job_exit_at: float = 0.0

_budget = threading.local()


class AlignerUnavailable(Exception):
    """The alignment helper cannot serve a request now."""


@dataclass(frozen=True)
class WaveformHandle:
    """What ``load_waveform`` returns: the path, its length and the helper that loaded it."""

    path: str
    seconds: float
    helper_number: int


# Scripts without whitespace word boundaries — align on characters so
# the resulting TranscriptWord rows match the existing CJK-char grid
# that subtitle_builder.py already expects.
_CJK_LANGS = frozenset({"ja", "zh", "ko", "th"})

# ISO 639-2/639-3 codes for the languages WhisperX ships alignment
# models for, including the 639-2/B (bibliographic) spellings such as
# ``ger`` and ``chi``. Codes with no ISO 639-1 equivalent (``haw``,
# ``yue``, …) are absent and pass through unchanged.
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


def _default_command() -> list[str]:
    return [
        sys.executable,
        "-m",
        "app.helpers.align",
        "--cache-dir",
        str(config.settings.model_cache_dir),
        "--backend",
        "app.helpers.align_model",
    ]


def _get_manager() -> AlignHelperManager | None:
    global _manager
    manager = _manager
    if manager is not None:
        return manager
    if _closed:
        return None
    with _manager_lock:
        if _manager is not None:
            return _manager
        if _closed:
            return None
        _manager = AlignHelperManager(command=_default_command())
        return _manager


def reset() -> None:
    """Reopen the module for a new server lifespan."""
    global _closed, _active_jobs, _last_request_at, _last_job_exit_at
    with _state_lock:
        _closed = False
        _active_jobs = 0
        _last_request_at = 0.0
        _last_job_exit_at = 0.0


def shutdown() -> None:
    """Close the module and stop the helper manager if one exists."""
    global _closed, _manager
    with _manager_lock:
        _closed = True
        manager = _manager
        _manager = None
        if manager is not None:
            manager.shutdown()


def is_closed() -> bool:
    """Whether the module is closed until the next reset()."""
    return _closed


def _current_clock():
    manager = _manager
    if manager is not None:
        clock = getattr(manager, "clock", None)
        if callable(clock):
            return clock
    return time.monotonic


def _now(manager: Any = None) -> float:
    target = manager if manager is not None else _manager
    if target is not None:
        clock = getattr(target, "clock", None)
        if callable(clock):
            try:
                return float(clock())
            except Exception:
                pass
    return time.monotonic()


def _stamp_request(manager: Any = None) -> None:
    global _last_request_at
    with _state_lock:
        _last_request_at = _now(manager)


def _stamp_result(manager: Any, result: Any) -> None:
    if getattr(result, "status", None) in ("reply", "failed", "timed_out"):
        _stamp_request(manager)


def _prepare_languages(languages: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for language in languages or ():
        code = _normalise_lang(language)
        if not code or code in seen:
            continue
        seen.add(code)
        out.append(code)
    return out


def load_waveform(path: str, languages: Any = ()) -> WaveformHandle | None:
    """Load ``path`` into the helper and prepare the given languages.

    Returns a small handle, or ``None`` when the helper reports the audio
    cannot be read. Raises :class:`AlignerUnavailable` when the helper
    cannot serve (cannot start, is in back-off, closed, died, killed or
    timed out during the ``load`` or a ``prepare``).
    """
    if _closed:
        raise AlignerUnavailable("alignment helper unavailable: closed")
    manager = _get_manager()
    if manager is None:
        raise AlignerUnavailable("alignment helper unavailable: closed")

    result = manager.load(path, allow_start=True)
    _stamp_result(manager, result)
    if result.status == "reply":
        reply = result.reply or {}
        event = reply.get("event")
        if event == "loaded":
            seconds = float(reply.get("seconds", 0.0))
            helper_number = result.helper_number
            if helper_number is None:
                helper_number = getattr(manager, "helper_number", 0)
            handle = WaveformHandle(
                path=path,
                seconds=seconds,
                helper_number=int(helper_number),
            )
        else:
            return None
    else:
        raise AlignerUnavailable(
            f"alignment helper unavailable during load: {result.status}"
            + (f" ({result.reason})" if result.reason else "")
        )

    for language in _prepare_languages(languages):
        prep = manager.prepare(language, allow_start=True)
        _stamp_result(manager, prep)
        if prep.status == "reply":
            continue
        raise AlignerUnavailable(
            f"alignment helper unavailable during prepare: {prep.status}"
            + (f" ({prep.reason})" if prep.reason else "")
        )
    return handle


def is_loaded(handle: Any) -> bool:
    """Whether ``handle``'s helper is alive, holds its path, and started it."""
    if _closed or handle is None:
        return False
    path = getattr(handle, "path", None)
    helper_number = getattr(handle, "helper_number", None)
    if path is None or helper_number is None:
        return False
    manager = _manager
    if manager is None:
        return False
    return bool(manager.is_loaded(path, helper_number))


@contextmanager
def window_budget() -> Iterator[None]:
    """Share one 150 second alignment budget across align_segment calls on this thread."""
    prev_active = getattr(_budget, "active", False)
    prev_deadline = getattr(_budget, "deadline", None)
    prev_broken = getattr(_budget, "broken", False)
    clock = _current_clock()
    _budget.active = True
    _budget.deadline = clock() + _WINDOW_BUDGET_SECONDS
    _budget.broken = False
    try:
        yield
    finally:
        _budget.active = prev_active
        _budget.deadline = prev_deadline
        _budget.broken = prev_broken


def _segments_to_items(segments: Any, key: str) -> list[Any]:
    items: list[Any] = []
    for seg in segments or []:
        if isinstance(seg, dict):
            entries = seg.get(key) or []
        elif isinstance(seg, (list, tuple)):
            entries = seg
        else:
            entries = []
        if isinstance(entries, (list, tuple)):
            items.extend(entries)
    return items


def _build_units(
    segments: Any,
    *,
    chunk_start: float,
    chunk_end: float,
    want_chars: bool,
) -> list[dict]:
    key = "chars" if want_chars else "words"
    items = _segments_to_items(segments, key)

    # First pass: collect tokens with raw timestamps. Punctuation and
    # other chars outside wav2vec2's phoneme vocabulary come through
    # with ``start=end=None``; keep them as sentinel rows so the second
    # pass can sandwich them between adjacent timed neighbours. Without
    # this, inserted 。/、 would silently disappear from the word layer
    # after refine — defeating the punctuation-restoration goal.
    raw: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        token = item.get("char") if want_chars else item.get("word")
        if token is None:
            continue
        token_str = str(token)
        if not token_str.strip():
            continue
        ts_raw = item.get("start")
        te_raw = item.get("end")
        ts: float | None
        te: float | None
        if ts_raw is None or te_raw is None:
            ts = te = None
        else:
            try:
                ts = float(ts_raw)
                te = float(te_raw)
            except (TypeError, ValueError):
                continue
            if te < ts:
                continue
        raw.append({"text": token_str, "ts": ts, "te": te})

    # Second pass: interpolate timestamps for tokens without them.
    # Punctuation sits at the instant between its neighbours; consecutive
    # untimed tokens split that gap evenly. Lead/trail untimed tokens
    # snap to the chunk window edge so they stay inside the caller's
    # range.
    units: list[dict] = []
    for i, tok in enumerate(raw):
        if tok["ts"] is not None and tok["te"] is not None:
            ts = tok["ts"]
            te = tok["te"]
        else:
            # Find previous timed anchor.
            prev_te: float | None = None
            for j in range(i - 1, -1, -1):
                if raw[j]["te"] is not None:
                    prev_te = raw[j]["te"]
                    break
            # Find next timed anchor.
            next_ts: float | None = None
            for j in range(i + 1, len(raw)):
                if raw[j]["ts"] is not None:
                    next_ts = raw[j]["ts"]
                    break
            if prev_te is None and next_ts is None:
                # Entire chunk had no phoneme-alignable tokens; skip.
                continue
            # Midpoint between neighbours (or snap to available edge).
            anchor_lo = prev_te if prev_te is not None else chunk_start
            anchor_hi = next_ts if next_ts is not None else chunk_end
            mid = (anchor_lo + anchor_hi) / 2.0
            ts = te = mid

        # Clamp to the caller's window: WhisperX wav2vec2 CTC can emit
        # edge tokens with timestamps that slightly overflow the
        # [chunk_start, chunk_end] segment (rounding, padding frames).
        if ts < chunk_start - _EDGE_SLACK_SECONDS or te > chunk_end + _EDGE_SLACK_SECONDS:
            continue
        ts = min(max(ts, chunk_start), chunk_end)
        te = min(max(te, chunk_start), chunk_end)
        units.append({
            "text": tok["text"],
            "timestamp_start": ts,
            "timestamp_end": te,
        })

    return units


def align_segment(
    waveform: Any,
    chunk_start: float,
    chunk_end: float,
    text: str,
    language: str,
) -> list[dict] | None:
    """Forced-align ``text`` against the audio inside ``[chunk_start, chunk_end]``.

    Returns a list of ``{"text", "timestamp_start", "timestamp_end"}``
    dicts in the same absolute-seconds timeline the caller passed in,
    or ``None`` on any failure or skip. Never starts a helper and never
    decodes audio.
    """
    if not (language or "").strip():
        return None
    if not text or not text.strip():
        return None
    if chunk_end <= chunk_start:
        return None
    if waveform is None:
        return None

    lang = _normalise_lang(language)
    if not lang:
        return None
    path = getattr(waveform, "path", None)
    helper_number = getattr(waveform, "helper_number", None)
    if path is None or helper_number is None:
        return None

    in_block = bool(getattr(_budget, "active", False))
    clock = _current_clock()
    now = float(clock())
    if in_block:
        deadline = float(getattr(_budget, "deadline", now))
        broken = bool(getattr(_budget, "broken", False))
    else:
        deadline = now + _WINDOW_BUDGET_SECONDS
        broken = False

    def _mark_broken() -> None:
        if in_block:
            _budget.broken = True

    if broken:
        logger.warning("aligner gone: helper was lost earlier in this window")
        return None
    budget_left = deadline - now
    if budget_left <= 0:
        logger.warning("aligner busy: window alignment budget spent")
        return None

    manager = _manager
    if _closed or manager is None:
        logger.warning("aligner gone: no alignment helper is alive")
        return None
    if not manager.is_loaded(path, int(helper_number)):
        logger.warning("aligner gone: helper does not hold this file")
        return None

    now = float(clock())
    budget_left = deadline - now
    if budget_left <= 0:
        logger.warning("aligner busy: window alignment budget spent")
        return None
    lock_wait = min(_LOCK_WAIT_SECONDS, budget_left)
    timeout = min(_ALIGN_TIMEOUT, budget_left)
    want_chars = lang in _CJK_LANGS

    result = manager.align(
        path=path,
        span=None,
        chunk_start=float(chunk_start),
        chunk_end=float(chunk_end),
        text=text,
        language=lang,
        chars=want_chars,
        timeout=timeout,
        allow_start=False,
        lock_timeout=lock_wait,
        budget_deadline=deadline,
    )
    _stamp_result(manager, result)

    if result.status == "reply":
        reply = result.reply or {}
        if reply.get("event") != "aligned":
            return None
        units = _build_units(
            reply.get("segments") or [],
            chunk_start=float(chunk_start),
            chunk_end=float(chunk_end),
            want_chars=want_chars,
        )
        return units or None
    if result.status == "busy":
        logger.warning("aligner busy: request lock wait timed out")
        return None
    if result.status == "timed_out":
        _mark_broken()
        logger.warning("aligner gone: alignment request timed out")
        return None
    if result.status == "failed":
        _mark_broken()
        logger.warning("aligner gone: alignment helper exited during a request")
        return None
    logger.warning("aligner gone: alignment helper unavailable (%s)", result.status)
    return None


def align_span(
    file_path: str,
    start: float,
    end: float,
    text: str,
    language: str,
) -> tuple[str, list[dict] | None]:
    """Align one utterance's text, with the helper decoding only its span.

    Returns ``(outcome, units)`` where ``outcome`` is ``aligned``,
    ``unsupported``, ``load_failed``, ``unreachable``, ``no_result`` or
    ``unavailable``.
    """
    if not (language or "").strip():
        return "unsupported", None
    if not text or not text.strip():
        return "no_result", None
    if end <= start:
        return "unreachable", None

    lang = _normalise_lang(language)
    if not lang:
        return "unsupported", None

    if _closed:
        return "unavailable", None
    manager = _get_manager()
    if manager is None:
        return "unavailable", None
    want_chars = lang in _CJK_LANGS

    if not manager.is_prepared(lang):
        prepared = manager.prepare(lang, allow_start=True)
        _stamp_result(manager, prepared)
        if prepared.status == "reply":
            reply = prepared.reply or {}
            event = reply.get("event")
            if event != "prepared":
                if event == "outcome":
                    outcome = reply.get("outcome")
                    return (outcome if isinstance(outcome, str) else "load_failed"), None
                return "load_failed", None
        elif prepared.status in ("failed", "timed_out"):
            return "load_failed", None
        elif prepared.status == "closed":
            return "unavailable", None
        else:
            return "unavailable", None

    window_length = round(float(end) - float(start), 6)
    result = manager.align(
        path=file_path,
        span=[float(start), float(end)],
        chunk_start=0.0,
        chunk_end=window_length,
        text=text,
        language=lang,
        chars=want_chars,
        allow_start=True,
    )
    _stamp_result(manager, result)

    if result.status == "reply":
        reply = result.reply or {}
        event = reply.get("event")
        if event == "aligned":
            units = _build_units(
                reply.get("segments") or [],
                chunk_start=0.0,
                chunk_end=window_length,
                want_chars=want_chars,
            )
            if not units:
                return "no_result", None
            shifted = [
                {
                    "text": unit["text"],
                    "timestamp_start": min(
                        max(float(unit["timestamp_start"]) + start, start), end
                    ),
                    "timestamp_end": min(
                        max(float(unit["timestamp_end"]) + start, start), end
                    ),
                }
                for unit in units
            ]
            return "aligned", shifted
        if event == "outcome":
            outcome = reply.get("outcome")
            return (outcome if isinstance(outcome, str) else "no_result"), None
        return "no_result", None
    if result.status in ("failed", "timed_out"):
        return "load_failed", None
    return "unavailable", None


@contextmanager
def job_scope() -> Iterator[None]:
    """Ref-counted scope for a refine job or a follow-up item."""
    acquire_job()
    try:
        yield
    finally:
        try:
            release_job()
        except Exception:
            logger.warning("aligner.release_job failed", exc_info=True)


def acquire_job() -> None:
    """Mark the start of work that holds the alignment helper."""
    global _active_jobs
    with _state_lock:
        _active_jobs += 1


def release_job() -> None:
    """Mark the end of work that holds the alignment helper.

    When the count falls to 0 the time is stamped and an idle helper is
    sent ``release`` under the manager's state lock; nothing in the
    server is freed.
    """
    global _active_jobs, _last_job_exit_at
    with _state_lock:
        _active_jobs -= 1
        if _active_jobs <= 0:
            _active_jobs = 0
            _last_job_exit_at = _now()
    manager = _manager
    if manager is None or _closed:
        return
    try:
        manager.release_if_idle(lambda: _active_jobs == 0)
    except TypeError:
        manager.release_if_idle()


def release_all() -> None:
    """Zero the job count and time stamps (test hook)."""
    global _active_jobs, _last_request_at, _last_job_exit_at
    with _state_lock:
        _active_jobs = 0
        _last_request_at = 0.0
        _last_job_exit_at = 0.0


def check_idle_unload() -> None:
    """Stop the helper when no job holds it and it has lingered past 60 seconds."""
    manager = _manager
    if manager is None or _closed:
        return
    with _state_lock:
        if _active_jobs > 0:
            return
        last = max(_last_request_at, _last_job_exit_at)
    now = _now(manager)
    if now - last <= _IDLE_LINGER_SECONDS:
        return
    manager.stop_if_idle()
