"""SPEC-ADDON-222 item 10 (``embed_text_clip``), item 11, item 12 (which path a call takes),
the failure table's Load and Encode rows, and I3b, I4, I5, I6, I7, I9 for the CLIP text
encoder, over fakes: a numpy session for ``text_body.onnx``, a real ``tokens.npy``, a
tokenizer that remembers its ids, and ``transformers`` replaced by a recorder (so the torch
path is the one that calls ``from_pretrained``)."""

from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import time

import numpy as np
import pytest

from tests.onnx_encoder_doubles import CLS_ID, SEP_ID, child_gated
from tests.onnx_siglip_doubles import (
    BREAKAGES,
    MAX_LENGTH,
    OPEN_CLIP,
    SIG,
    SIG_B,
    TABLE_WIDTH,
    UNLISTED_SIGLIP,
    clip_dim,
    configure,
    fresh_query,
    maps_of_this_process,
    pass_done,
    prepare,
    ready_siglip,
    restart,
    served_sig,  # noqa: F401
    sig,  # noqa: F401
    siglip_child,
    text_call,
    text_vector_is_reference,
    token_table,
    world,  # noqa: F401
    write_siglip_artifact,
)
from tests.vec_partition_db import search_index  # noqa: F401

MODEL = SIG


def _clip():
    from app.workers import clip

    return clip


def _ready(w, **kw):
    configure(w)
    return ready_siglip(w, **kw)


def _warnings(w, *needles):
    return [r for r in w.caplog.records if r.levelno == logging.WARNING and all(n in r.getMessage() for n in needles)]


def _infos(w, *needles):
    return [r for r in w.caplog.records if r.levelno == logging.INFO and all(n in r.getMessage() for n in needles)]


# --- item 10: what embed_text_clip does ---------------------------------------------------------


def test_spec_addon_222_item10_a_query_is_encoded_by_the_body_session_to_a_unit_float32_vector(sig):  # noqa: F811
    w = sig
    _ready(w)
    query = "a dog running on the beach"

    path, out = text_call(w, query)

    assert path == "onnx"
    vector = np.asarray(out)
    assert vector.dtype == np.float32
    assert vector.shape == (clip_dim(),)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)
    assert text_vector_is_reference(w, query, vector) >= 0.99999
    assert w.hf.loads == []


def test_spec_addon_222_item10_the_body_session_is_fed_64_rows_looked_up_in_the_token_table(sig):  # noqa: F811
    w = sig
    _ready(w)
    table = token_table()

    text_call(w, "a short query")

    ids = w.tok_log[-1]
    fed = w.ort.body_inputs[-1]
    assert fed.shape == (1, MAX_LENGTH, TABLE_WIDTH)
    assert np.array_equal(fed[0, : len(ids)], table[ids[:MAX_LENGTH]])
    assert not fed[0, len(ids) :].any(), "the positions after the query are padding"


@pytest.mark.parametrize("n_chars", [1, 61, 62, 63, 64, 500])
def test_spec_addon_222_item10_a_query_is_truncated_to_64_ids_as_the_processor_does_keeping_the_closing_token(sig, n_chars):  # noqa: F811
    w = sig
    _ready(w)
    table = token_table()
    query = ("abcdefghij" * 60)[:n_chars]

    path, out = text_call(w, query)

    assert path == "onnx"
    fed = w.ort.body_inputs[-1][0]
    assert fed.shape == (MAX_LENGTH, TABLE_WIDTH)
    ids = w.tok_log[-1]
    assert np.array_equal(fed, table[(ids + [0] * MAX_LENGTH)[:MAX_LENGTH]])
    assert text_vector_is_reference(w, query, out) >= 0.99999
    if n_chars + 2 >= MAX_LENGTH:
        assert np.array_equal(fed[MAX_LENGTH - 1], table[SEP_ID]), "truncation drops the text, not the closing token"
        assert np.array_equal(fed[0], table[CLS_ID])
    else:
        assert not fed[n_chars + 2 :].any()


def test_spec_addon_222_item10_the_same_query_is_answered_from_its_cache_without_a_second_run(sig):  # noqa: F811
    w = sig
    _ready(w)
    query = fresh_query()

    _, first = text_call(w, query)
    runs = len(w.ort.body_inputs)
    _, second = text_call(w, query)

    assert runs == 1
    assert len(w.ort.body_inputs) == 1
    assert np.array_equal(np.asarray(first), np.asarray(second))


def test_spec_addon_222_item10_different_queries_get_different_vectors(sig):  # noqa: F811
    w = sig
    _ready(w)

    (pa, a), (pb, b) = text_call(w, "red car at dusk"), text_call(w, "a quiet harbour at dawn")

    assert (pa, pb) == ("onnx", "onnx")
    assert float(np.asarray(a) @ np.asarray(b)) < 0.99


def test_spec_addon_222_item10_the_token_table_is_memory_mapped_and_not_read_into_the_heap(sig):  # noqa: F811
    w = sig
    directory = _ready(w)
    table_path = str((directory / "tokens.npy").resolve())
    assert table_path not in maps_of_this_process()

    path, _ = text_call(w, fresh_query())
    text_call(w, fresh_query())

    assert path == "onnx"
    mapped = [line for line in maps_of_this_process().splitlines() if table_path in line]
    assert mapped, "tokens.npy is not mapped into the process"
    assert all("w" not in line.split()[1] for line in mapped), "the table is mapped read-only"


# --- item 11 ---------------------------------------------------------------------------------------


def test_spec_addon_222_item11_clip_dim_is_set_from_meta_json_when_the_onnx_encoder_loads(sig, monkeypatch):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    monkeypatch.setattr(clip, "CLIP_DIM", 512)

    assert clip.CLIP_DIM == 512
    path, _ = text_call(w, fresh_query())

    assert path == "onnx"
    assert clip.CLIP_DIM == clip_dim()


def test_spec_addon_222_i9_every_session_has_the_arena_and_memory_pattern_off_and_two_threads_and_there_is_one(sig):  # noqa: F811
    w = sig
    _ready(w)

    for _ in range(5):
        text_call(w, fresh_query())

    assert w.ort.created_files() == ["text_body.onnx"]
    assert w.ort.created[0]["arena"] is False
    assert w.ort.created[0]["pattern"] is False
    assert w.ort.created[0]["threads"] == 2
    assert w.ort.live_roles() == ["siglip_text_body"]


def test_spec_addon_222_item12_the_vision_session_is_not_created_at_the_switch_of_the_text_encoder(sig):  # noqa: F811
    w = sig
    _ready(w)

    text_call(w, fresh_query())

    assert w.ort.created_files() == ["text_body.onnx"]


# --- item 12 and I6: which path a call takes -------------------------------------------------------------


def test_spec_addon_222_item12_the_first_call_that_switches_logs_backend_onnx_once_with_the_meta_figures(sig):  # noqa: F811
    w = sig
    _ready(w, build_seconds=37.0, lowest_cosine=0.999994)

    text_call(w, fresh_query())
    text_call(w, fresh_query())

    lines = _infos(w, "backend=onnx")
    assert len(lines) == 1
    assert "37" in lines[0].getMessage()
    assert "0.99999" in lines[0].getMessage()


def test_spec_addon_222_item12_the_switch_drops_the_torch_text_model_and_only_that(sig, monkeypatch):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    torch_text, torch_full = object(), object()
    monkeypatch.setattr(clip, "_siglip_text_model", torch_text)
    monkeypatch.setattr(clip, "_siglip_text_loaded", True)
    monkeypatch.setattr(clip, "_siglip_full_model", torch_full)
    monkeypatch.setattr(clip, "_siglip_full_loaded", True)

    path, _ = text_call(w, fresh_query())

    assert path == "onnx"
    assert clip._siglip_text_model is None
    assert clip._siglip_full_model is torch_full


def test_spec_addon_222_item12_the_torch_text_model_is_kept_when_the_first_session_cannot_be_created(sig, monkeypatch):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    torch_text = object()
    monkeypatch.setattr(clip, "_siglip_text_model", torch_text)
    monkeypatch.setattr(clip, "_siglip_text_loaded", True)
    w.ort.fail_create_for["text_body.onnx"] = RuntimeError("cannot create")

    text_call(w, fresh_query())

    assert w.ort.attempts == 1, "the ONNX path was never tried"
    assert clip._siglip_text_model is torch_text


def test_spec_addon_222_item12_a_directory_that_appears_later_is_not_seen_until_the_next_start(sig):  # noqa: F811
    w = sig
    configure(w)
    w.add_hf_model(MODEL)

    assert text_call(w, fresh_query())[0] == "torch"
    write_siglip_artifact(w)
    assert text_call(w, fresh_query())[0] == "torch"
    assert w.ort.created == []

    restart(w)
    assert text_call(w, fresh_query())[0] == "onnx"


def test_spec_addon_222_i6_without_an_artifact_the_call_is_answered_by_torch_and_starts_nothing(sig):  # noqa: F811
    w = sig
    configure(w)
    w.add_hf_model(MODEL)
    started = time.monotonic()

    path, _ = text_call(w, fresh_query())

    assert path == "torch"
    assert time.monotonic() - started < 5
    assert w.spawned == []
    assert w.ort.created == []
    assert not w.root.exists()

    restart(w)
    write_siglip_artifact(w)
    assert text_call(w, fresh_query())[0] == "onnx"


def _setting_off(w):
    configure(w, onnx_encoders=False)
    ready_siglip(w)


def _unsupported(model):
    def setup(w):
        configure(w, clip=model)
        ready_siglip(w, model=SIG)
        w.add_hf_model(model)

    return setup


def _with_status(state, attempts):
    def setup(w):
        configure(w)
        ready_siglip(w)
        shutil.rmtree(w.artifact_dir(MODEL))
        w.write_status(MODEL, state, attempts)

    return setup


NOT_ONNX = {
    "the setting is off": _setting_off,
    "an open_clip model is configured": _unsupported(OPEN_CLIP),
    "a siglip id outside the table is configured": _unsupported(UNLISTED_SIGLIP),
    "the build was rejected": _with_status("rejected", 1),
    "the build failed": _with_status("failed", 3),
}


@pytest.mark.parametrize("case", list(NOT_ONNX), ids=list(NOT_ONNX))
def test_spec_addon_222_i6_when_the_artifact_is_not_to_be_used_the_call_takes_the_torch_path(sig, case):  # noqa: F811
    w = sig
    NOT_ONNX[case](w)
    before = w.tree(w.root)

    path, _ = text_call(w, fresh_query())

    assert path != "onnx"
    assert w.ort.created == []
    assert w.tree(w.root) == before

    restart(w)
    shutil.rmtree(w.root, ignore_errors=True)
    ready_siglip(w)
    assert text_call(w, fresh_query())[0] == "onnx"


@pytest.mark.parametrize("breakage", list(BREAKAGES), ids=list(BREAKAGES))
def test_spec_addon_222_item4_a_directory_that_is_not_valid_is_never_used_and_never_touched(sig, breakage):  # noqa: F811
    w = sig
    directory = _ready(w)
    BREAKAGES[breakage](directory)
    before = w.tree(w.root)

    path, _ = text_call(w, fresh_query())

    assert path == "torch"
    assert w.ort.created == []
    assert w.tree(w.root) == before

    restart(w)
    write_siglip_artifact(w)
    assert text_call(w, fresh_query())[0] == "onnx"


def test_spec_addon_222_item4_a_valid_directory_is_used_with_the_snapshot_refs_main_names(sig):  # noqa: F811
    w = sig
    configure(w)
    w.add_hf_model(MODEL, snapshot="a" * 40)
    write_siglip_artifact(w, snapshot="a" * 40)

    assert text_call(w, fresh_query())[0] == "onnx"


# --- failure table: Load ------------------------------------------------------------------------------------


def test_spec_addon_222_item2_a_session_that_cannot_be_created_warns_once_and_the_encoder_takes_torch_for_the_process(sig):  # noqa: F811
    w = sig
    directory = _ready(w)
    w.ort.fail_create_for["text_body.onnx"] = RuntimeError("cannot create")
    before = w.tree(w.root)

    paths = [text_call(w, fresh_query())[0] for _ in range(3)]

    assert paths == ["torch"] * 3
    assert w.ort.attempts == 1, "a failed creation is not retried by every call"
    warned = _warnings(w, "backend=torch")
    assert len(warned) == 1
    assert w.tree(w.root) == before
    assert directory.is_dir()

    w.ort.fail_create_for.clear()
    assert text_call(w, fresh_query())[0] == "torch", "the encoder stays on torch for the rest of the process"

    restart(w)
    w.ort.fail_create_for["text_body.onnx"] = RuntimeError("cannot create")
    assert text_call(w, fresh_query())[0] == "torch"
    assert len(_warnings(w, "backend=torch")) == 1, "the same warning appears at the next start"

    w.ort.fail_create_for.clear()
    restart(w)
    assert text_call(w, fresh_query())[0] == "onnx"


def test_spec_addon_222_item2_a_token_table_that_cannot_be_mapped_warns_once_and_leaves_the_directory(sig):  # noqa: F811
    w = sig
    directory = _ready(w)
    table = directory / "tokens.npy"
    size = table.stat().st_size
    table.write_bytes((b"this is not an npy file" + b"\0" * size)[:size])
    before = w.tree(w.root)

    paths = [text_call(w, fresh_query())[0] for _ in range(2)]

    assert paths == ["torch", "torch"]
    assert len(_warnings(w, "backend=torch")) == 1
    assert w.tree(w.root) == before


def test_spec_addon_222_item2_a_session_that_raises_on_one_input_reaches_the_caller_without_a_fallback(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    assert text_call(w, fresh_query())[0] == "onnx"
    w.ort.fail_run = RuntimeError("bad input")

    with pytest.raises(RuntimeError, match="bad input"):
        clip.embed_text_clip(fresh_query())

    assert w.hf.loads == []
    w.ort.fail_run = None
    assert text_call(w, fresh_query())[0] == "onnx"


# --- I3b -----------------------------------------------------------------------------------------------------------


def _threads(fn, args_list):
    results: dict[int, object] = {}
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(args_list))

    def run(i, args):
        try:
            barrier.wait(10)
            results[i] = fn(*args)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    pool = [threading.Thread(target=run, args=(i, a)) for i, a in enumerate(args_list)]
    for t in pool:
        t.start()
    for t in pool:
        t.join(30)
    assert errors == []
    return [results[i] for i in range(len(args_list))]


def test_spec_addon_222_i3b_a_cold_start_race_creates_one_session_and_loads_no_torch_model(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    entered, release = threading.Event(), threading.Event()
    w.ort.create_gate["text_body.onnx"] = (entered, release)
    queries = [fresh_query("race") for _ in range(8)]
    outs: list = []

    runner = threading.Thread(target=lambda: outs.extend(_threads(clip.embed_text_clip, [(q,) for q in queries])))
    runner.start()
    assert entered.wait(10)
    time.sleep(0.3)
    release.set()
    runner.join(30)

    assert len(outs) == 8
    assert w.ort.created_files() == ["text_body.onnx"]
    assert w.hf.loads == []
    assert len(w.ort.body_inputs) == 8


def test_spec_addon_222_i3b_concurrent_queries_of_different_lengths_return_what_one_after_another_return(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    queries = [("word " * n).strip() + f" {n}" for n in (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233)]

    together = _threads(clip.embed_text_clip, [(q,) for q in queries])
    clip.embed_text_clip.cache_clear()
    alone = [clip.embed_text_clip(q) for q in queries]

    assert len(w.ort.body_inputs) == 2 * len(queries)
    for a, b in zip(together, alone):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        assert float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) >= 0.99999


# --- I7: an encoder call writes nothing and starts nothing -----------------------------------------------------------


def test_spec_addon_222_i7_an_encoder_call_starts_no_process_and_writes_nothing_under_onnx(sig):  # noqa: F811
    w = sig
    _ready(w)
    w.write_status(SIG_B, "failed", 1)
    before = w.tree(w.cache)

    for _ in range(3):
        assert text_call(w, fresh_query())[0] == "onnx"

    assert w.spawned == []
    assert w.tree(w.cache) == before


# --- item 12 under the server: the switch waits for a torch load in flight ---------------------------------------------


async def test_spec_addon_222_item12_the_switch_waits_for_a_torch_load_in_flight_and_no_torch_model_is_left(served_sig):  # noqa: F811
    w = served_sig
    clip = _clip()
    prepare(w)
    gate = threading.Event()
    w.behaviour = child_gated(gate, siglip_child())
    first: list = []
    second: list = []

    async with w.running():
        assert await w.until(lambda: len(w.spawned) == 1)
        w.hf.entered = threading.Event()
        w.hf.block = release = threading.Event()

        def torch_call():
            try:
                first.append(clip.embed_text_clip(fresh_query("loader")))
            except Exception as exc:  # noqa: BLE001
                first.append(exc)

        loader = threading.Thread(target=torch_call)
        loader.start()
        assert await asyncio.to_thread(w.hf.entered.wait, 10)

        gate.set()
        assert await w.until(w.artifact_dir(MODEL).is_dir)
        await asyncio.sleep(0.3)
        query = fresh_query("switcher")
        switcher = threading.Thread(target=lambda: second.append(clip.embed_text_clip(query)))
        switcher.start()
        await asyncio.sleep(0.5)
        assert second == [], "the switch did not wait for the torch load already running"
        assert w.ort.created_files() == []

        release.set()
        await asyncio.to_thread(loader.join, 10)
        await asyncio.to_thread(switcher.join, 10)
        await pass_done(w)

    assert second and text_vector_is_reference(w, query, second[0]) >= 0.99999
    assert clip._siglip_text_model is None
    assert w.ort.created_files() == ["text_body.onnx"]


async def test_spec_addon_222_item12_the_idle_check_finds_the_image_encoder_lock_free_while_the_text_session_is_created(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    entered, release = threading.Event(), threading.Event()
    w.ort.create_gate["text_body.onnx"] = (entered, release)
    done: list = []
    creator = threading.Thread(target=lambda: done.append(clip.embed_text_clip(fresh_query())))
    creator.start()
    try:
        assert await asyncio.to_thread(entered.wait, 10), "the text session was never created from the ready directory"
        started = time.monotonic()
        await asyncio.wait_for(asyncio.to_thread(clip.check_idle_unload), 5)
        assert time.monotonic() - started < 2
    finally:
        release.set()
        creator.join(10)
    assert done
