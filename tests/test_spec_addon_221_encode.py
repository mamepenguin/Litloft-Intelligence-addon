"""SPEC-ADDON-221: what ``embed_texts``, ``embed_query`` and ``embed_passages`` return
and which path answers a call.

The artifact is made by hand under ``<model_cache_dir>/onnx/1/``; the session and the
tokenizer are the numpy fakes of ``tests/onnx_encoder_doubles.py``.
"""

from __future__ import annotations

import logging
import random
import shutil
import threading

import numpy as np
import pytest

from tests.onnx_encoder_doubles import (
    DIMS,
    GRANITE_97M,
    GRANITE_311M,
    RURI_30M,
    RURI_PASSAGE_PREFIX,
    RURI_QUERY_PREFIX,
    THRESHOLD,
    FakeTorchModel,
    cosine,
    fake_ids,
    reference_vector,
    torch_vector,
    world,  # noqa: F401
)


def _ref(model: str, text: str, pooling: str, max_length: int = 512) -> np.ndarray:
    return reference_vector(text, hidden=DIMS[model], pooling=pooling, max_length=max_length)


def _agrees(vec, expected) -> bool:
    return cosine(vec, expected) >= THRESHOLD


@pytest.fixture()
def ruri(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.ready_model(RURI_30M)
    return world


# --- the vectors -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "pooling"),
    [(RURI_30M, "mean"), (GRANITE_97M, "cls"), (GRANITE_311M, "cls")],
)
def test_spec_addon_221_embed_texts_returns_the_pooled_normalised_float32_rows_in_input_order(
    world, model, pooling,  # noqa: F811
):
    world.configure(model=model)
    world.ready_model(model)
    texts = ["猫が走っているシーン", "Rewriting the app in SwiftUI を始めた", "2024-12-20 #12 (v1.0)", "a"]

    out = world.embedder().embed_texts(texts)

    assert out.dtype == np.float32
    assert out.shape == (len(texts), DIMS[model])
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    for row, text in zip(out, texts):
        assert _agrees(row, _ref(model, text, pooling))
    assert FakeTorchModel.constructed == []


def test_spec_addon_221_the_session_reads_the_artifact_files_and_the_tokenizer_comes_from_its_directory(ruri):
    ruri.embedder().embed_texts(["a", "b"])

    directory = ruri.artifact_dir(RURI_30M)
    assert [c["path"] for c in ruri.ort.created] == [directory / "model.onnx"]
    assert ruri.tokenizers.loaded == [str(directory / "tokenizer.json")]


@pytest.mark.parametrize("pooling", ["mean", "cls"])
def test_spec_addon_221_pooling_follows_meta_json_and_ignores_padded_positions(world, pooling):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M, pooling=pooling)
    texts = ["x", "a much longer text than the first one " * 4, "mid length"]

    out = world.embedder().embed_texts(texts)

    for row, text in zip(out, texts):
        assert _agrees(row, _ref(RURI_30M, text, pooling))


# --- prefixes and stripping (I2) --------------------------------------------------------


def test_spec_addon_221_i2_embed_texts_adds_no_prefix_and_query_and_passage_add_theirs_once(ruri):
    embedder = ruri.embedder()
    pooling = "mean"

    assert _agrees(embedder.embed_texts(["猫"])[0], _ref(RURI_30M, "猫", pooling))
    assert _agrees(embedder.embed_query("猫"), _ref(RURI_30M, RURI_QUERY_PREFIX + "猫", pooling))
    passages = embedder.embed_passages(["猫", "犬"])
    assert _agrees(passages[0], _ref(RURI_30M, RURI_PASSAGE_PREFIX + "猫", pooling))
    assert _agrees(passages[1], _ref(RURI_30M, RURI_PASSAGE_PREFIX + "犬", pooling))
    assert not _agrees(passages[0], _ref(RURI_30M, "猫", pooling))


def test_spec_addon_221_i2_a_granite_model_has_no_prefix(world):  # noqa: F811
    world.configure(model=GRANITE_97M)
    world.ready_model(GRANITE_97M)
    embedder = world.embedder()

    assert _agrees(embedder.embed_query("猫"), _ref(GRANITE_97M, "猫", "cls"))
    assert _agrees(embedder.embed_passages(["猫"])[0], _ref(GRANITE_97M, "猫", "cls"))


def test_spec_addon_221_i2_configured_prefixes_replace_the_model_default(world):  # noqa: F811
    world.configure(model=RURI_30M, text_query_prefix="Q: ", text_passage_prefix="P: ")
    world.ready_model(RURI_30M)
    embedder = world.embedder()

    assert _agrees(embedder.embed_query("猫"), _ref(RURI_30M, "Q: 猫", "mean"))
    assert _agrees(embedder.embed_passages(["猫"])[0], _ref(RURI_30M, "P: 猫", "mean"))


@pytest.mark.parametrize("text", ["leading text", "  leading space", "日本語 テキスト"])
def test_spec_addon_221_i2_embed_query_equals_row_zero_of_embed_texts_of_the_prefixed_query(ruri, text):
    embedder = ruri.embedder()

    query = embedder.embed_query(text)
    row = embedder.embed_texts([RURI_QUERY_PREFIX + text])[0]

    assert _agrees(query, row)
    assert _agrees(query, _ref(RURI_30M, RURI_QUERY_PREFIX + text, "mean"))


@pytest.mark.parametrize(
    "padding",
    [" ", "  ", "\n", "\n\n", "\u3000", " \u3000\n", "\t"],
    ids=["space", "spaces", "newline", "newlines", "ideographic space", "mixed", "tab"],
)
def test_spec_addon_221_i2_whitespace_at_the_ends_of_the_prefixed_string_changes_nothing(ruri, padding):
    embedder = ruri.embedder()

    plain_query = embedder.embed_query("Thank you")
    padded_query = embedder.embed_query("Thank you" + padding)
    plain = embedder.embed_texts(["Thank you"])[0]
    padded = embedder.embed_texts([padding + "Thank you" + padding])[0]
    passage = embedder.embed_passages(["Thank you"])[0]
    padded_passage = embedder.embed_passages(["Thank you" + padding])[0]

    assert _agrees(padded_query, plain_query)
    assert _agrees(padded, plain)
    assert _agrees(padded_passage, passage)
    assert _agrees(plain, _ref(RURI_30M, "Thank you", "mean"))


def test_spec_addon_221_texts_that_strip_to_nothing_are_one_vector(ruri):
    out = ruri.embedder().embed_texts(["", " ", "\n", "\u3000"])

    assert out.shape == (4, DIMS[RURI_30M])
    assert np.isfinite(out).all()
    for row in out:
        assert _agrees(row, out[0])
        assert _agrees(row, _ref(RURI_30M, "", "mean"))


# --- tokenizer ---------------------------------------------------------------------------


def test_spec_addon_221_the_tokenizer_is_truncated_once_at_load_and_never_configured_again(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M, max_seq_length=300)
    embedder = world.embedder()

    embedder.embed_texts(["short"])
    embedder.embed_texts(["x" * 400, "y" * 10])
    embedder.embed_query("another query")
    embedder.embed_passages(["p" * 1000])

    assert len(world.tokenizers.loaded) == 1
    truncations = world.tokenizers.truncation_calls
    assert len(truncations) == 1
    assert truncations[0][1]["max_length"] == 300
    assert world.tokenizers.late_or_padding_calls == []


def test_spec_addon_221_a_long_text_is_cut_to_max_seq_length_keeping_the_special_tokens(world):  # noqa: F811
    from tests.onnx_encoder_doubles import CLS_ID, SEP_ID

    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M, max_seq_length=300)

    out = world.embedder().embed_texts(["x" * 400])

    assert len(world.ort.runs) == 1
    call = world.ort.runs[0]
    assert call.width == 300
    assert call.ids[0, 0] == CLS_ID and call.ids[0, -1] == SEP_ID
    assert _agrees(out[0], _ref(RURI_30M, "x" * 400, "mean", max_length=300))


# --- batching (I3) -----------------------------------------------------------------------


def _assert_calls_respect_the_caps(runs, *, rows=32, tokens=16_384):
    for call in runs:
        assert call.rows <= rows
        assert call.rows == 1 or call.rows * call.width <= tokens
        longest = max(call.lengths)
        assert call.width == longest
        for row in range(call.rows):
            n = call.lengths[row]
            assert call.mask[row, :n].all() and not call.mask[row, n:].any()


def test_spec_addon_221_i3_rows_are_padded_in_numpy_to_the_longest_row_with_a_mask(ruri):
    texts = ["a", "abcdefghij" * 5, "abc", "x" * 200, "abcdef"]

    out = ruri.embedder().embed_texts(texts)

    _assert_calls_respect_the_caps(ruri.ort.runs)
    assert sum(c.rows for c in ruri.ort.runs) >= len(texts)
    for row, text in zip(out, texts):
        assert _agrees(row, _ref(RURI_30M, text, "mean"))


def test_spec_addon_221_i3_a_list_of_more_than_32_rows_is_split_and_every_row_is_in_its_place(ruri):
    rng = random.Random(3)
    texts = [("t%d " % i) * rng.randint(1, 60) for i in range(75)]
    texts[10] = texts[3]
    texts[40] = texts[3]

    out = ruri.embedder().embed_texts(texts)

    assert out.shape[0] == 75
    assert ruri.ort.runs
    assert max(c.rows for c in ruri.ort.runs) <= 32
    assert len(ruri.ort.runs) >= 3
    _assert_calls_respect_the_caps(ruri.ort.runs)
    for row, text in zip(out, texts):
        assert _agrees(row, _ref(RURI_30M, text, "mean"))


def test_spec_addon_221_i3_a_batch_never_passes_16384_padded_tokens(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M, max_seq_length=4096)
    texts = ["あ" * 1000 + str(i) for i in range(40)]

    out = world.embedder().embed_texts(texts)

    assert world.ort.runs
    assert max(c.width for c in world.ort.runs) == len(fake_ids(texts[-1], 4096))
    _assert_calls_respect_the_caps(world.ort.runs)
    assert max(c.rows for c in world.ort.runs) <= 16
    for row, text in zip(out, texts):
        assert _agrees(row, _ref(RURI_30M, text, "mean", max_length=4096))


def test_spec_addon_221_i3_one_row_longer_than_the_token_cap_is_a_batch_of_one(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M, max_seq_length=30_000)
    texts = ["short one", "い" * 18_000, "second short", "third"]

    out = world.embedder().embed_texts(texts)

    big = [c for c in world.ort.runs if c.width > 16_384]
    assert len(big) == 1 and big[0].rows == 1
    _assert_calls_respect_the_caps(world.ort.runs)
    for row, text in zip(out, texts):
        assert _agrees(row, _ref(RURI_30M, text, "mean", max_length=30_000))


def test_spec_addon_221_i3_a_result_does_not_depend_on_what_it_was_batched_with(ruri):
    embedder = ruri.embedder()
    texts = ["猫が走っているシーン", "Thank you ", "x" * 300, "短い", "line one\nline two\n"]

    together = embedder.embed_texts(texts)
    alone = [embedder.embed_texts([t])[0] for t in texts]
    reversed_ = embedder.embed_texts(texts[::-1])[::-1]

    for i, text in enumerate(texts):
        assert _agrees(together[i], alone[i])
        assert _agrees(reversed_[i], alone[i])
        assert _agrees(alone[i], _ref(RURI_30M, text, "mean"))


# --- caches and read-only results ------------------------------------------------------


def test_spec_addon_221_embed_query_is_cached_and_returns_a_read_only_vector(ruri):
    embedder = ruri.embedder()

    first = embedder.embed_query("同じ検索")
    runs = len(ruri.ort.runs)
    second = embedder.embed_query("同じ検索")

    assert len(ruri.ort.runs) == runs
    assert not first.flags.writeable
    assert _agrees(second, first)
    assert _agrees(first, _ref(RURI_30M, RURI_QUERY_PREFIX + "同じ検索", "mean"))


# --- session and configuration (I9, I9b) -------------------------------------------------


def test_spec_addon_221_i9_every_session_has_the_arena_and_memory_pattern_off_and_two_threads_and_there_is_one(ruri):
    embedder = ruri.embedder()
    embedder.embed_texts(["a"])
    embedder.embed_query("b")
    embedder.embed_passages(["c", "d"])

    assert len(ruri.ort.created) == 1
    assert ruri.ort.created[0]["arena"] is False
    assert ruri.ort.created[0]["pattern"] is False
    assert ruri.ort.created[0]["threads"] == 2
    assert FakeTorchModel.constructed == []
    assert embedder._model is None


def test_spec_addon_221_i9b_embedding_dim_takes_dim_from_meta_json_when_the_onnx_encoder_loads(ruri):
    embedder = ruri.embedder()
    assert embedder.EMBEDDING_DIM == 384

    embedder.embed_texts(["a"])

    assert len(ruri.ort.created) == 1
    assert embedder.EMBEDDING_DIM == DIMS[RURI_30M] == 256


# --- which path answers (item 12, I6) ---------------------------------------------------


def test_spec_addon_221_i6_with_the_setting_off_every_call_takes_the_torch_path(world):  # noqa: F811
    world.configure(model=RURI_30M, onnx_encoders=False)
    world.ready_model(RURI_30M)
    out = world.embedder().embed_query("猫")

    assert world.ort.created == []
    assert FakeTorchModel.encoded == [[RURI_QUERY_PREFIX + "猫"]]
    assert _agrees(out, torch_vector(DIMS[RURI_30M]))

    world.restart_process()
    world.configure(model=RURI_30M, onnx_encoders=True)

    assert world.backend_of_call() == "onnx"


def test_spec_addon_221_i6_an_unsupported_model_takes_the_torch_path(world):  # noqa: F811
    other = "sentence-transformers/all-MiniLM-L6-v2"
    world.configure(model=other)
    world.add_hf_model(other)
    world.write_artifact(other)

    assert world.backend_of_call() == "torch"
    assert world.ort.created == []

    world.restart_process()
    world.configure(model=RURI_30M)
    world.ready_model(RURI_30M)

    assert world.backend_of_call() == "onnx"


def test_spec_addon_221_i6_without_an_artifact_the_call_is_answered_by_torch_as_before_and_starts_nothing(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    before = world.tree()

    passages = world.embedder().embed_passages(["猫", "犬"])

    assert FakeTorchModel.encoded == [[RURI_PASSAGE_PREFIX + "猫", RURI_PASSAGE_PREFIX + "犬"]]
    assert np.allclose(passages, torch_vector(DIMS[RURI_30M]))
    assert world.spawned == []
    assert world.tree() == before

    world.restart_process()
    world.configure(model=RURI_30M)
    world.write_artifact(RURI_30M)
    before = world.tree()

    assert world.backend_of_call() == "onnx"
    assert world.spawned == []
    assert world.tree() == before


def test_spec_addon_221_item12_a_directory_that_appears_later_is_not_seen_until_the_next_start(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)

    assert world.backend_of_call() == "torch"
    world.write_artifact(RURI_30M)
    assert world.backend_of_call() == "torch"

    world.restart_process()
    world.configure(model=RURI_30M)

    assert world.backend_of_call() == "onnx"


def _drop(name):
    return lambda w, d: (d / name).unlink()


def _meta_edit(**changes):
    import json

    def edit(world, directory):
        path = directory / "meta.json"
        meta = json.loads(path.read_text())
        for key, value in changes.items():
            if value is _GONE:
                del meta[key]
            else:
                meta[key] = value
        path.write_text(json.dumps(meta))

    return edit


_GONE = object()


def _tear(world, directory):
    path = directory / "meta.json"
    body = path.read_text()
    path.write_text(body[: len(body) // 2])


def _grow_model_file(world, directory):
    with open(directory / "model.onnx", "ab") as fh:
        fh.write(b" ")


def _other_machine_now(world, directory):
    import platform

    world.monkeypatch.setattr(platform, "machine", lambda: "riscv64")


def _other_ort_now(world, directory):
    world.set_versions(onnxruntime="1.22.0")


def _other_snapshot_in_cache(world, directory):
    world.add_hf_model(RURI_30M, snapshot="f" * 40)


INVALID = {
    "no meta.json": _drop("meta.json"),
    "torn meta.json": _tear,
    "meta.json is not json": lambda w, d: (d / "meta.json").write_text("not json"),
    "meta.json is empty": lambda w, d: (d / "meta.json").write_text(""),
    "format is 2": _meta_edit(format=2),
    "kind is siglip": _meta_edit(kind="siglip"),
    "model is another": _meta_edit(model="cl-nagoya/ruri-v3-130m"),
    "snapshot differs from refs/main": _meta_edit(snapshot="a" * 40),
    "onnxruntime differs": _meta_edit(onnxruntime="1.22.0"),
    "machine differs": _meta_edit(machine="riscv64"),
    "dim differs from the table": _meta_edit(dim=128),
    "a listed file is missing": _drop("model.onnx"),
    "a listed file has another size": _grow_model_file,
    "tokenizer.json is missing": _drop("tokenizer.json"),
    "current onnxruntime differs": _other_ort_now,
    "current machine differs": _other_machine_now,
    "refs/main names another snapshot": _other_snapshot_in_cache,
    **{
        f"{key} is missing": _meta_edit(**{key: _GONE})
        for key in (
            "format",
            "kind",
            "model",
            "snapshot",
            "onnxruntime",
            "machine",
            "files",
            "dim",
            "build_seconds",
            "lowest_cosine",
            "pooling",
            "normalize",
            "max_seq_length",
        )
    },
}


@pytest.mark.parametrize("breakage", list(INVALID), ids=list(INVALID))
def test_spec_addon_221_item4_a_directory_that_is_not_valid_is_never_used(world, breakage):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    directory = world.write_artifact(RURI_30M)
    INVALID[breakage](world, directory)
    before = world.tree(world.root)

    assert world.backend_of_call() == "torch"

    assert world.ort.created == []
    assert world.tree(world.root) == before
    assert world.spawned == []

    shutil.rmtree(directory)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M)
    world.restart_process()
    world.configure(model=RURI_30M)

    assert world.backend_of_call() == "onnx"


def test_spec_addon_221_item4_a_cache_folder_without_refs_main_skips_only_the_snapshot_test(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M, refs=False)
    world.write_artifact(RURI_30M, snapshot="anything-at-all")

    assert world.backend_of_call() == "onnx"


def test_spec_addon_221_item4_a_valid_directory_is_used_with_the_snapshot_refs_main_names(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M)

    assert world.backend_of_call() == "onnx"


def test_spec_addon_221_the_torch_libraries_are_imported_only_by_the_torch_path(world, monkeypatch):  # noqa: F811
    from app.workers import ml_imports

    imports: list[int] = []
    monkeypatch.setattr(ml_imports, "import_ml_libraries", lambda: imports.append(1))
    world.configure(model=RURI_30M)
    world.ready_model(RURI_30M)

    assert world.backend_of_call() == "onnx"
    world.embedder().embed_query("q")
    world.embedder().embed_passages(["p"])
    assert imports == []

    shutil.rmtree(world.artifact_dir(RURI_30M))
    world.restart_process()
    world.configure(model=RURI_30M)

    assert world.backend_of_call() == "torch"
    assert imports == [1]


# --- the first session cannot be created (item 2, "Load") ----------------------------------


def test_spec_addon_221_a_session_that_cannot_be_created_puts_the_encoder_on_torch_for_the_process(ruri, caplog):
    ruri.ort.fail_create = RuntimeError("cannot map the model")
    before = ruri.tree(ruri.root)
    caplog.set_level(logging.INFO)

    first = ruri.embedder().embed_texts(["a"])
    ruri.embedder().embed_texts(["b"])
    ruri.embedder().embed_query("c")

    assert np.allclose(first, torch_vector(DIMS[RURI_30M]))
    assert ruri.ort.attempts == 1
    warnings = ruri.logged(logging.WARNING, "backend=torch")
    assert len(warnings) == 1
    assert ruri.logged(logging.INFO, "backend=onnx") == []
    assert ruri.tree(ruri.root) == before

    ruri.restart_process()
    ruri.ort.fail_create = None
    assert ruri.backend_of_call() == "onnx"


def test_spec_addon_221_a_session_that_raises_on_one_input_reaches_the_caller_and_the_encoder_stays_on_onnx(ruri):
    embedder = ruri.embedder()
    assert ruri.backend_of_call() == "onnx"
    ruri.ort.fail_run = RuntimeError("bad input")

    with pytest.raises(RuntimeError, match="bad input"):
        embedder.embed_texts(["boom"])
    with pytest.raises(RuntimeError, match="bad input"):
        embedder.embed_passages(["boom"])

    ruri.ort.fail_run = None
    assert FakeTorchModel.constructed == []
    assert _agrees(embedder.embed_texts(["fine"])[0], _ref(RURI_30M, "fine", "mean"))
    assert len(ruri.ort.created) == 1


# --- the log (item 8) -------------------------------------------------------------------


def test_spec_addon_221_item8_the_first_call_that_switches_logs_backend_onnx_once_per_process(world, caplog):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M, build_seconds=12.0, lowest_cosine=1.0)
    caplog.set_level(logging.INFO)
    embedder = world.embedder()

    embedder.embed_texts(["a"])
    embedder.embed_query("b")
    embedder.embed_passages(["c"])

    lines = world.logged(logging.INFO, "backend=onnx")
    assert len(lines) == 1
    assert "12" in lines[0].getMessage()
    assert world.logged(logging.WARNING, "backend=torch") == []

    world.restart_process()
    world.configure(model=RURI_30M)
    world.embedder().embed_texts(["a"])

    assert len(world.logged(logging.INFO, "backend=onnx")) == 1


# --- concurrency (I3b) -------------------------------------------------------------------


def _run_threads(fns):
    results = [None] * len(fns)
    errors = []
    start = threading.Barrier(len(fns))

    def work(i, fn):
        try:
            start.wait(10)
            results[i] = fn()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i, fn)) for i, fn in enumerate(fns)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert errors == []
    return results


def test_spec_addon_221_i3b_a_cold_start_race_creates_one_session_and_loads_no_torch_model(ruri):
    embedder = ruri.embedder()
    ruri.ort.delay = 0.002
    texts = [("共通 %d " % i) * (1 + i * 3) for i in range(16)]
    expected = [_ref(RURI_30M, t, "mean") for t in texts]

    results = _run_threads([lambda t=t: embedder.embed_texts([t])[0] for t in texts])

    for got, want in zip(results, expected):
        assert _agrees(got, want)
    assert len(ruri.ort.created) == 1
    assert len(ruri.tokenizers.loaded) == 1
    assert FakeTorchModel.constructed == []
    assert embedder._model is None


def test_spec_addon_221_i3b_concurrent_calls_of_different_lengths_return_what_one_after_another_return(ruri):
    embedder = ruri.embedder()
    embedder.embed_texts(["warm up"])
    ruri.ort.delay = 0.003
    rng = random.Random(11)
    jobs = []
    for i in range(18):
        texts = ["語 %d " % j * rng.randint(1, 80) for j in range(rng.randint(1, 40))]
        jobs.append(texts)

    results = _run_threads([lambda t=t: embedder.embed_texts(t) for t in jobs])
    queries = _run_threads([lambda i=i: embedder.embed_query("検索 %d" % (i % 5)) for i in range(12)])

    for texts, got in zip(jobs, results):
        assert got.shape[0] == len(texts)
        for row, text in zip(got, texts):
            assert _agrees(row, _ref(RURI_30M, text, "mean"))
    for i, vec in enumerate(queries):
        assert _agrees(vec, _ref(RURI_30M, RURI_QUERY_PREFIX + "検索 %d" % (i % 5), "mean"))
    assert ruri.tokenizers.late_or_padding_calls == []
    assert len(ruri.tokenizers.truncation_calls) == 1
    assert len(ruri.ort.created) == 1


def test_spec_addon_221_item12_a_call_that_chose_torch_before_the_switch_does_not_load_torch_after_it(world):  # noqa: F811
    world.configure(model=RURI_30M)
    world.add_hf_model(RURI_30M)
    world.write_artifact(RURI_30M)
    embedder = world.embedder()

    real = embedder._get_onnx_encoder
    calls = []

    def stale_first_look(model_name):
        calls.append(model_name)
        if len(calls) == 1:
            embedder.mark_onnx_ready(model_name)
            return None
        return real(model_name)

    world.monkeypatch.setattr(embedder, "_get_onnx_encoder", stale_first_look)

    embedder.embed_texts(["a"])

    assert FakeTorchModel.constructed == []
    assert len(world.ort.created) == 1
