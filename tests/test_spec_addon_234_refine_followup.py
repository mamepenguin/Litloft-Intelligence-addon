"""SPEC-ADDON-234 items 1, 4, 5 and I13, I18, I20, I22: what refine and follow-up do with the
aligner. Refine runs ``_run_refine_job`` for real against a temp SQLite DB with a double in place of
the aligner's functions (the double records the order of its calls against the database sessions and
the LLM calls); follow-up runs ``process_item`` for real against the real aligner and, for I18,
against the real helper entry point over a fake backend.

SPEC-ID: SPEC-ADDON-234
SPEC-ID: SPEC-ADDON-127
SPEC-ID: SPEC-ADDON-020
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import text

from app.workers import aligner, followup, refine
from tests.align_helper_doubles import (  # noqa: F401
    aligner_module,
    env,
    reopen_aligner,
    unavailable_error,
    wait_for,
    write_media,
)
from tests.extraction_fixtures import HEADERS, api, search_db, seed_transcript  # noqa: F401
from tests.llm_helpers import resolved_with
from tests.refine_align_rig import (
    chunk_rows,
    completed_payloads,
    make_db,
    seed_file,
    snapshot,
)

FILE = "f00000000001"
WINDOW = refine.WINDOW_SIZE


# --- refine -------------------------------------------------------------------------------------------


class Double:
    """Stands in for ``aligner.load_waveform``, ``is_loaded`` and ``align_segment``, in call order."""

    def __init__(self, *, loads=None, loaded=None, align=None):
        self.calls: list[tuple] = []
        self.session_open = False
        self.window = 0
        self.loads = list(loads if loads is not None else ["handle-1"])
        self.loaded = loaded or (lambda window: True)
        self.align = align or (lambda window, text: True)
        self.load_args: list[tuple] = []
        self.loop_seen_in_load: list[bool] = []

    @staticmethod
    def _units(body, start=0.0, end=4.0):
        tokens = body.split()
        step = (end - start) / max(len(tokens), 1)
        return [
            {"text": t, "timestamp_start": start + n * step, "timestamp_end": start + (n + 1) * step}
            for n, t in enumerate(tokens)
        ]

    def load_waveform(self, path, languages=()):
        self.calls.append(("load", list(languages)))
        self.load_args.append((path, list(languages)))
        assert not self.session_open, "load_waveform ran inside a write session"
        try:
            asyncio.get_running_loop()
            self.loop_seen_in_load.append(True)
        except RuntimeError:
            self.loop_seen_in_load.append(False)
        result = self.loads.pop(0) if self.loads else "handle-n"
        if isinstance(result, BaseException):
            raise result
        return result

    def is_loaded(self, handle):
        self.calls.append(("is_loaded", self.window))
        assert not self.session_open, "is_loaded ran inside a write session"
        return self.loaded(self.window)

    def align_segment(self, waveform=None, chunk_start=0.0, chunk_end=4.0, text="", language=""):
        self.calls.append(("align", self.window))
        assert self.session_open, "align_segment is called inside the window's short write session"
        units = self.align(self.window, text)
        if units is None:
            return None
        return self._units(text, chunk_start, chunk_end) if units is True else units

    def kinds(self) -> list[str]:
        return [c[0] for c in self.calls]


def build(tmp_path, *, n=WINDOW * 2 + 5, lang_of=lambda i: "en", has_words=lambda i: True):
    _engine, Session = make_db(tmp_path)
    chunks = [(i + 1, i, f"chunk number {i} text", i * 4.0, (i + 1) * 4.0) for i in range(n)]
    seed_file(Session, chunks, language="en")
    with Session() as s:
        for i in range(n):
            where = {"f": FILE, "a": i * 4.0, "b": (i + 1) * 4.0}
            span = "file_id = :f AND timestamp_start >= :a AND timestamp_end <= :b"
            if not has_words(i):
                s.execute(text(f"DELETE FROM transcript_words WHERE {span}"), where)
            else:
                s.execute(text(f"UPDATE transcript_words SET language = :l WHERE {span}"), {**where, "l": lang_of(i)})
        s.commit()
    return Session, n


def refined_texts(n):
    return {i + 1: f"Chunk number {i} text." for i in range(n)}


async def run_job(Session, monkeypatch, n, double, *, window_hook=True, path="/nowhere/talk.mp4"):
    """Run ``_run_refine_job`` with ``double`` as the aligner; returns (events, client, double)."""
    import app.config as app_config

    events = AsyncMock()
    monkeypatch.setattr(app_config, "validate_file_path", lambda *a, **k: True)

    @contextmanager
    def _db():
        session = Session()
        double.session_open = True
        double.calls.append(("session", "open"))
        try:
            yield session
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            double.session_open = False
            double.calls.append(("session", "close"))
            session.close()

    monkeypatch.setattr(refine, "get_search_db", _db)
    monkeypatch.setattr(refine, "_emit_ws_event", events)
    monkeypatch.setattr(refine, "post_addon_event", AsyncMock())
    monkeypatch.setattr(refine, "recompute_chunk_embeddings", AsyncMock())
    monkeypatch.setattr(refine.aligner, "job_scope", nullcontext)
    monkeypatch.setattr(refine.aligner, "load_waveform", double.load_waveform)
    monkeypatch.setattr(refine.aligner, "is_loaded", double.is_loaded)
    monkeypatch.setattr(refine.aligner, "align_segment", double.align_segment)
    texts = refined_texts(n)
    client = MagicMock()
    client.enabled = True

    async def generate_json(*args, **kwargs):
        double.window += 1
        double.calls.append(("llm", double.window))
        lo, hi = (double.window - 1) * WINDOW + 1, min(double.window * WINDOW, n)
        return [{"id": cid, "text_refined": texts[cid]} for cid in range(lo, hi + 1)]

    client.generate_json = generate_json
    await refine._run_refine_job(FILE, "job1", list(texts), resolved_with(client, model="new-model"))
    return events, client


def failed_events(events):
    return [c for c in events.call_args_list if c.args and c.args[0] == "intelligence.refine.failed"]


def _joined(Session) -> str:
    return " ".join(r["text"] for r in chunk_rows(Session))


def applied_set(Session, n) -> set[int]:
    """Indices of the chunks whose refined text is stored (the rechunk may merge chunk rows)."""
    joined = _joined(Session)
    return {i for i in range(n) if f"Chunk number {i} text." in joined}


def untouched_set(Session, n) -> set[int]:
    joined = _joined(Session)
    return {i for i in range(n) if f"chunk number {i} text" in joined}


# I13 ------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spec_addon_234_I13_load_waveform_runs_once_after_the_snapshot_session_and_before_the_first_llm_call_off_the_event_loop(
    tmp_path, monkeypatch
):
    Session, n = build(tmp_path)
    double = Double()

    await run_job(Session, monkeypatch, n, double)

    kinds = double.calls
    first_load = kinds.index(("load", ["en"]))
    first_llm = next(i for i, c in enumerate(kinds) if c[0] == "llm")
    assert kinds[:2] == [("session", "open"), ("session", "close")], "the snapshot session ends first"
    assert kinds[2] == ("load", ["en"]) and first_load < first_llm
    assert double.loop_seen_in_load == [False], "load_waveform was called on the event loop"
    assert double.load_args[0][0] == "/nowhere/talk.mp4"


@pytest.mark.asyncio
async def test_spec_addon_234_I13_the_languages_passed_are_normalised_without_empties_or_duplicates_in_order_of_first_appearance_at_most_two(
    tmp_path, monkeypatch
):
    langs = ["jpn", "ja-JP", "", "en", "ko", "ja", "de"]
    Session, n = build(tmp_path, n=WINDOW, lang_of=lambda i: langs[i % len(langs)])
    double = Double()

    await run_job(Session, monkeypatch, n, double)

    assert double.load_args[0][1] == ["ja", "en"]


@pytest.mark.asyncio
async def test_spec_addon_234_I13_a_single_language_file_passes_that_language_once(tmp_path, monkeypatch):
    Session, n = build(tmp_path, n=WINDOW, lang_of=lambda i: "ja-JP")
    double = Double()

    await run_job(Session, monkeypatch, n, double)

    assert double.load_args[0][1] == ["ja"]


@pytest.mark.asyncio
async def test_spec_addon_234_I13_a_file_with_no_word_rows_never_calls_load_waveform_or_is_loaded(tmp_path, monkeypatch):
    Session, n = build(tmp_path, n=WINDOW, has_words=lambda i: False)
    double = Double(loads=[unavailable_error()("no helper")])
    before = snapshot(Session)

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert "load" not in double.kinds() and "is_loaded" not in double.kinds()
    assert failed_events(events) == [], "a file that needs no alignment behaves as before whatever the helper's state"
    assert completed_payloads(events)[-1]["refined_count"] == n
    assert snapshot(Session)["chunks"] != before["chunks"], "the chunks were refined"


@pytest.mark.asyncio
async def test_spec_addon_234_I13_refining_a_file_with_no_word_rows_starts_no_helper_with_the_real_aligner(env, tmp_path, monkeypatch):
    Session, n = build(tmp_path, n=WINDOW, has_words=lambda i: False)
    env.record_popen()

    events, _client = await run_job_with_real_aligner(Session, monkeypatch, n)

    assert env.popen_calls == [], "a helper was started for a file with no word rows"
    assert failed_events(events) == []
    assert completed_payloads(events)[-1]["refined_count"] == n


async def run_job_with_real_aligner(Session, monkeypatch, n):
    """As ``run_job`` but the aligner's functions are the real ones; only ``job_scope`` is patched."""
    import app.config as app_config

    events = AsyncMock()
    monkeypatch.setattr(app_config, "validate_file_path", lambda *a, **k: True)

    @contextmanager
    def _db():
        session = Session()
        try:
            yield session
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr(refine, "get_search_db", _db)
    monkeypatch.setattr(refine, "_emit_ws_event", events)
    monkeypatch.setattr(refine, "post_addon_event", AsyncMock())
    monkeypatch.setattr(refine, "recompute_chunk_embeddings", AsyncMock())
    monkeypatch.setattr(refine.aligner, "job_scope", nullcontext)
    texts = refined_texts(n)
    client = MagicMock()
    client.enabled = True
    client.generate_json = AsyncMock(
        return_value=[{"id": cid, "text_refined": body} for cid, body in texts.items()]
    )
    await refine._run_refine_job(FILE, "job1", list(texts), resolved_with(client, model="new-model"))
    return events, client


@pytest.mark.asyncio
async def test_spec_addon_234_I13_an_unavailable_aligner_ends_the_job_at_once_with_the_failure_event_and_no_llm_call(
    tmp_path, monkeypatch
):
    Session, n = build(tmp_path)
    double = Double(loads=[unavailable_error()("x")])
    before = snapshot(Session)

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert [c for c in double.calls if c[0] == "llm"] == [], "the LLM was called although no alignment could follow"
    (failed,) = failed_events(events)
    payload = failed.args[1]
    assert payload["file_id"] == FILE and payload["job_id"] == "job1"
    assert "aligner" in payload["error"].lower() and "unavailable" in payload["error"].lower()
    assert snapshot(Session) == before, "no chunk was touched"
    assert completed_payloads(events) == []


@pytest.mark.asyncio
async def test_spec_addon_234_I13_a_file_whose_audio_cannot_be_read_leaves_every_chunk_as_it_was_and_checks_nothing(tmp_path, monkeypatch):
    Session, n = build(tmp_path)
    double = Double(loads=[None])
    before = snapshot(Session)

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert "is_loaded" not in double.kinds(), "there is no handle to check"
    assert snapshot(Session) == before
    assert failed_events(events) == []
    assert completed_payloads(events)[-1]["refined_count"] == 0


# I20 -------------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spec_addon_234_I20_is_loaded_is_called_for_each_window_after_its_llm_call_and_before_its_write_session_outside_any_session(
    tmp_path, monkeypatch
):
    Session, n = build(tmp_path)
    double = Double()

    events, _client = await run_job(Session, monkeypatch, n, double)

    calls = double.calls
    for window in (1, 2, 3):
        llm = calls.index(("llm", window))
        check = calls.index(("is_loaded", window))
        first_align = calls.index(("align", window))
        opened = max(i for i, c in enumerate(calls[:first_align]) if c == ("session", "open"))
        assert llm < check < opened < first_align, f"window {window}: {calls}"
    assert double.kinds().count("load") == 1, "an alignment that is still loaded needs no reload"
    assert applied_set(Session, n) == set(range(n))
    assert completed_payloads(events)[-1]["refined_count"] == n


@pytest.mark.asyncio
async def test_spec_addon_234_I20_a_window_with_no_refined_chunk_that_has_word_rows_makes_neither_the_check_nor_a_reload(tmp_path, monkeypatch):
    lo, hi = WINDOW, 2 * WINDOW
    Session, n = build(tmp_path, has_words=lambda i: not (lo <= i < hi))
    double = Double(loaded=lambda window: window != 2)

    events, _client = await run_job(Session, monkeypatch, n, double)

    checks = [c for c in double.calls if c[0] == "is_loaded"]
    assert checks == [("is_loaded", 1), ("is_loaded", 3)]
    assert double.kinds().count("load") == 1
    assert failed_events(events) == []


@pytest.mark.asyncio
async def test_spec_addon_234_I20_a_window_whose_llm_call_applied_nothing_makes_no_check(tmp_path, monkeypatch):
    Session, n = build(tmp_path, n=WINDOW)
    double = Double()
    monkeypatch.setattr(refine, "refine_chunks", AsyncMock(return_value=MagicMock(skipped_count=WINDOW)))

    await run_job(Session, monkeypatch, n, double)

    assert "is_loaded" not in double.kinds()


@pytest.mark.asyncio
async def test_spec_addon_234_I20_an_alignment_that_is_gone_is_reloaded_with_the_same_languages_outside_any_write_session_before_the_window(
    tmp_path, monkeypatch
):
    Session, n = build(tmp_path, lang_of=lambda i: "jpn" if i % 2 else "en")
    double = Double(loaded=lambda window: window != 2)

    events, _client = await run_job(Session, monkeypatch, n, double)

    loads = [c for c in double.calls if c[0] == "load"]
    assert loads == [("load", ["en", "ja"]), ("load", ["en", "ja"])], "the reload carries the same languages"
    calls = double.calls
    reload_at = [i for i, c in enumerate(calls) if c[0] == "load"][1]
    assert calls.index(("is_loaded", 2)) < reload_at < calls.index(("align", 2))
    assert calls[reload_at - 1][0] != "session" or calls[reload_at - 1] == ("session", "close"), "reload inside a session"
    assert failed_events(events) == []
    assert applied_set(Session, n) == set(range(n))


@pytest.mark.asyncio
async def test_spec_addon_234_I20_three_reloads_are_allowed_in_one_job(tmp_path, monkeypatch):
    Session, n = build(tmp_path, n=WINDOW * 4)
    double = Double(loaded=lambda window: window == 4)  # windows 1 to 3 need a reload, 4 does not

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert double.kinds().count("load") == 4, "the first load and three reloads"
    assert failed_events(events) == []
    assert applied_set(Session, n) == set(range(n))


@pytest.mark.asyncio
async def test_spec_addon_234_I20_a_fourth_need_to_reload_ends_the_job_with_the_failure_event_and_leaves_applied_windows_applied(tmp_path, monkeypatch):
    Session, n = build(tmp_path, n=WINDOW * 4)
    double = Double(loaded=lambda window: False)

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert double.kinds().count("load") == 4, "one load and three reloads, no fourth"
    assert len(failed_events(events)) == 1
    assert applied_set(Session, n) == set(range(3 * WINDOW)), "windows already applied stay applied"
    assert untouched_set(Session, n) == set(range(3 * WINDOW, n)), "the window that could not be aligned is untouched"
    assert completed_payloads(events) == []
    with Session() as s:
        words_in_last = s.execute(
            text("SELECT text FROM transcript_words WHERE file_id = :f AND timestamp_start >= :a ORDER BY id"),
            {"f": FILE, "a": 3 * WINDOW * 4.0},
        ).fetchall()
    assert [w[0] for w in words_in_last][:4] == ["chunk", "number", str(3 * WINDOW), "text"]


@pytest.mark.asyncio
async def test_spec_addon_234_I20_an_unavailable_aligner_at_a_reload_ends_the_job_and_leaves_the_windows_not_yet_applied_untouched(tmp_path, monkeypatch):
    Session, n = build(tmp_path)
    double = Double(
        loads=["handle-1", unavailable_error()("x")],
        loaded=lambda window: window == 1,
    )

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert len(failed_events(events)) == 1
    assert applied_set(Session, n) == set(range(WINDOW))
    assert untouched_set(Session, n) == set(range(WINDOW, n))
    assert [c for c in double.calls if c[0] == "llm"] == [("llm", 1), ("llm", 2)], "the window being applied was already through its LLM call"


@pytest.mark.asyncio
async def test_spec_addon_234_I20_a_reload_that_returns_none_continues_the_job_with_no_handle_and_leaves_every_later_chunk_as_it_was(tmp_path, monkeypatch):
    Session, n = build(tmp_path)
    double = Double(loads=["handle-1", None], loaded=lambda window: window == 1)

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert applied_set(Session, n) == set(range(WINDOW))
    assert untouched_set(Session, n) == set(range(WINDOW, n))
    assert failed_events(events) == []
    assert double.kinds().count("load") == 2, "no further reload after the audio proved unreadable"
    assert [c for c in double.calls if c[0] == "is_loaded"] == [("is_loaded", 1), ("is_loaded", 2)]
    done = completed_payloads(events)[-1]
    assert done["refined_count"] == WINDOW
    assert done["aligner_skipped"] >= n - WINDOW


@pytest.mark.asyncio
async def test_spec_addon_234_I20_a_helper_that_dies_between_the_check_and_the_write_session_costs_only_that_windows_chunks(tmp_path, monkeypatch):
    Session, n = build(tmp_path)
    double = Double(
        loaded=lambda window: window != 3,
        align=lambda window, text: None if window == 2 else True,
    )

    events, _client = await run_job(Session, monkeypatch, n, double)

    assert applied_set(Session, n) == set(range(WINDOW)) | set(range(2 * WINDOW, n))
    assert untouched_set(Session, n) == set(range(WINDOW, 2 * WINDOW)), "window 2 was left as it was"
    assert double.kinds().count("load") == 2
    assert failed_events(events) == []
    assert completed_payloads(events)[-1]["aligner_skipped"] >= WINDOW


# --- follow-up --------------------------------------------------------------------------------------------


def _chunks() -> list[dict]:
    return [
        {"index": 0, "text": "alpha one", "start": 0.0, "end": 5.0},
        {"index": 1, "text": "bravo two", "start": 5.0, "end": 10.0},
        {"index": 2, "text": "charlie three", "start": 10.0, "end": 15.0},
    ]


def _words() -> list[dict]:
    return [
        {"text": "alpha", "start": 0.25, "end": 1.0},
        {"text": "one", "start": 4.5, "end": 5.0},
        {"text": "bravo", "start": 5.25, "end": 6.0},
        {"text": "two", "start": 9.0, "end": 9.5},
        {"text": "charlie", "start": 10.25, "end": 11.0},
    ]


def _correct(client, text_, expected="bravo two"):
    return client.put(
        f"/files/{FILE}/transcript/utterances/1",
        json={"text": text_, "expected_text": expected, "expected_start": 5.0},
        headers=HEADERS,
    )


def _stub_side_effects(monkeypatch, search_db):
    import numpy as np

    embeds: list[list[str]] = []

    def _embed(texts):
        embeds.append(list(texts))
        return [np.zeros(4, dtype=np.float32) for _ in texts]

    monkeypatch.setattr("app.workers.embedder.embed_passages", _embed)
    keyword_calls: list = []

    def _keywords(file_id, texts):
        keyword_calls.append(list(texts))
        search_db.set_flag(file_id, "tfidf_keywords_indexed", True)

    monkeypatch.setattr("app.workers.whisper._index_tfidf_keywords", _keywords)
    events: list = []
    monkeypatch.setattr(followup, "post_addon_event_sync", lambda *a, **k: events.append(a) or True)
    return embeds, events


def _items(search_db):
    return search_db.rows(
        "SELECT id, attempts, last_attempt_at FROM followup_items "
        "WHERE file_id = :f AND item_type = 'utterance' ORDER BY id",
        f=FILE,
    )


def _chunk_marks(search_db):
    return search_db.rows(
        "SELECT words_pending, words_pending_attempts FROM transcript_chunks WHERE file_id = :f AND chunk_index = 1",
        f=FILE,
    )[0]


def _word_rows(search_db):
    return search_db.rows(
        "SELECT text, timestamp_start, timestamp_end FROM transcript_words WHERE file_id = :f ORDER BY id", f=FILE
    )


def _process_all():
    while (item_id := followup.next_due_item_id()) is not None:
        followup.process_item(item_id)


def _set_item(search_db, **fields):
    from app.models import FollowupItem

    with search_db.Session() as session:
        for item in session.query(FollowupItem).filter_by(file_id=FILE, item_type="utterance"):
            for name, value in fields.items():
                setattr(item, name, value)
        session.commit()


def _utterance_item(search_db):
    return search_db.rows(
        "SELECT id FROM followup_items WHERE file_id = :f AND item_type = 'utterance'", f=FILE
    )[0][0]


def _seeded_correction(search_db, api):
    client, _ = api
    seed_transcript(search_db, FILE, _chunks(), words=_words())
    assert _correct(client, "Bravo, fixed.").status_code == 200
    return client


# I18 -----------------------------------------------------------------------------------------------------------


def test_spec_addon_234_I18_a_corrected_utterance_whose_audio_can_be_read_receives_word_rows_through_the_real_helper_entry_point(
    env, search_db, api, monkeypatch
):
    media = write_media(env.media_dir / "talk.mp4", seconds=20, version=7)
    client, _ = api
    seed_transcript(search_db, FILE, _chunks(), words=_words(), flags={"file_path": media})
    assert _correct(client, "Bravo, fixed.").status_code == 200
    embeds, events = _stub_side_effects(monkeypatch, search_db)
    env.start_aligner(command=env.entry_command())
    env.backend(
        segments=[
            {
                "words": [
                    {"word": "Bravo,", "start": 0.25, "end": 0.75},
                    {"word": "fixed.", "start": 1.0, "end": 1.5},
                ]
            }
        ]
    )

    _process_all()

    words = search_db.words(FILE)
    assert ("Bravo,", 5.25, 5.75, "en", None) in words
    assert ("fixed.", 6.0, 6.5, "en", None) in words
    assert _chunk_marks(search_db) == (0, 0), "the pending mark is cleared"
    (span,) = env.backend_events("decode_span")
    assert (span["path"], span["start"], span["end"]) == (media, 5.0, 10.0), "the helper decoded the utterance's span"
    assert env.backend_events("load_audio") == []
    assert _items(search_db) == []
    assert any(e[0] == "intelligence.transcript.updated" for e in events)


def test_spec_addon_234_I18_audio_that_cannot_be_read_is_unreachable_and_spends_one_attempt(env, search_db, api, monkeypatch):
    media = write_media(env.media_dir / "talk.mp4", unreadable=True)
    client, _ = api
    seed_transcript(search_db, FILE, _chunks(), words=_words(), flags={"file_path": media})
    assert _correct(client, "Bravo, fixed.").status_code == 200
    _stub_side_effects(monkeypatch, search_db)
    env.start_aligner(command=env.entry_command())

    _process_all()

    pending, attempts = _chunk_marks(search_db)
    assert (pending, attempts) == (1, 1)
    ((_, item_attempts, last),) = _items(search_db)
    assert item_attempts == 1 and last is not None


# I22 --------------------------------------------------------------------------------------------------------------


def test_spec_addon_234_I22_an_unavailable_aligner_leaves_the_item_pending_records_a_failure_and_spends_no_attempt(
    env, search_db, api, monkeypatch, caplog
):
    client = _seeded_correction(search_db, api)
    embeds, events = _stub_side_effects(monkeypatch, search_db)
    env.start_aligner(command=["/nonexistent/interpreter"])
    words_before = _word_rows(search_db)
    caplog.set_level(logging.DEBUG)

    _process_all()

    assert _chunk_marks(search_db) == (1, 0), "words_pending and words_pending_attempts are untouched"
    ((_, attempts, last),) = _items(search_db)
    assert attempts == 1 and last is not None
    assert _word_rows(search_db) == words_before
    own = [r for r in caplog.records if r.name == followup.logger.name]
    warnings = [r for r in own if r.levelno == logging.WARNING]
    errors = [r for r in own if r.levelno >= logging.ERROR]
    assert len(warnings) == 1 and errors == [], [r.getMessage() for r in caplog.records]
    assert "align" in warnings[0].getMessage().lower()
    assert not warnings[0].exc_info, "one warning line, no traceback"
    assert [e for e in events if e[0] == "intelligence.transcript.updated"] == [], "the event is withheld until the item ends"
    assert len(embeds) == 1


def test_spec_addon_234_I22_the_item_is_due_again_after_600_seconds_and_each_retry_embeds_again(env, search_db, api, monkeypatch):
    _seeded_correction(search_db, api)
    embeds, _events = _stub_side_effects(monkeypatch, search_db)
    env.start_aligner(command=["/nonexistent/interpreter"])
    _process_all()
    assert followup.next_due_item_id() is None, "not due at once"

    _set_item(search_db, last_attempt_at=datetime.now(UTC) - timedelta(seconds=599))
    assert followup.next_due_item_id() is None
    _set_item(search_db, last_attempt_at=datetime.now(UTC) - timedelta(seconds=601))
    assert followup.next_due_item_id() == _utterance_item(search_db)
    _process_all()

    ((_, attempts, _last),) = _items(search_db)
    assert attempts == 2
    assert _chunk_marks(search_db) == (1, 0)
    assert len(embeds) == 2


@pytest.mark.parametrize("exhausted", [6, 9])
def test_spec_addon_234_I22_an_item_with_four_attempts_is_retried_and_one_that_has_reached_six_is_dropped_as_the_exhausted_branch(
    env, search_db, api, monkeypatch, exhausted
):
    _seeded_correction(search_db, api)
    _stub_side_effects(monkeypatch, search_db)
    env.start_aligner(command=["/nonexistent/interpreter"])
    words_before = _word_rows(search_db)
    _set_item(search_db, attempts=4)

    _process_all()

    ((_, attempts, _last),) = _items(search_db)
    assert attempts == 5, "below the cap the item stays and spends one attempt"
    assert _chunk_marks(search_db) == (1, 0)

    _set_item(search_db, attempts=exhausted, last_attempt_at=datetime.now(UTC) - timedelta(seconds=700))
    _process_all()

    assert _items(search_db) == [], "the item is dropped, so Refine of the file is no longer refused as busy"
    assert _chunk_marks(search_db) == (0, 0), "words_pending is cleared and the attempt count reset"
    assert _word_rows(search_db) == words_before, "no word row was deleted or written"
    with search_db.Session() as session:
        from app import extraction

        assert extraction.has_pending(session, FILE) is False


def test_spec_addon_234_I22_while_an_item_exists_the_file_has_a_pending_follow_up(env, search_db, api, monkeypatch):
    _seeded_correction(search_db, api)
    _stub_side_effects(monkeypatch, search_db)
    env.start_aligner(command=["/nonexistent/interpreter"])

    _process_all()

    with search_db.Session() as session:
        from app import extraction

        assert extraction.has_pending(session, FILE) is True


def test_spec_addon_234_I22_with_the_aligner_closed_by_the_shutdown_the_item_is_neither_recorded_as_failed_nor_dropped(
    env, search_db, api, monkeypatch
):
    _seeded_correction(search_db, api)
    _stub_side_effects(monkeypatch, search_db)
    env.start_aligner(command=["/nonexistent/interpreter"])
    aligner_module().shutdown()
    words_before = _word_rows(search_db)
    item = _utterance_item(search_db)

    followup.process_item(item)

    ((item_id, attempts, last),) = _items(search_db)
    assert item_id == item and attempts == 0 and last is None, "nothing was spent"
    assert _chunk_marks(search_db) == (1, 0)
    assert _word_rows(search_db) == words_before
    assert followup.next_due_item_id() == item, "the item is picked up by the next start"


@pytest.mark.parametrize("outcome", ["load_failed", "unreachable"])
def test_spec_addon_234_I10_load_failed_and_unreachable_spend_an_attempt_and_unavailable_does_not(search_db, api, monkeypatch, outcome):
    _seeded_correction(search_db, api)
    _stub_side_effects(monkeypatch, search_db)
    monkeypatch.setattr(followup.aligner, "align_span", lambda *a: (outcome, None))

    _process_all()

    assert _chunk_marks(search_db) == (1, 1)
    ((_, attempts, _last),) = _items(search_db)
    assert attempts == 1

    monkeypatch.setattr(followup.aligner, "align_span", lambda *a: ("unavailable", None))
    _set_item(search_db, last_attempt_at=datetime.now(UTC) - timedelta(seconds=700))
    _process_all()

    assert _chunk_marks(search_db) == (1, 1), "an unavailable aligner leaves words_pending_attempts as it was"
    ((_, attempts, _last),) = _items(search_db)
    assert attempts == 2
