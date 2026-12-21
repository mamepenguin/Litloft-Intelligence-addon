"""SPEC-ADDON-222 item 10 (``embed_image``, ``load_image_model``, the idle release), item 12
and the failure table's Load and Encode rows for the CLIP image encoder, with I3b, I7 and I9
and the SPEC-ADDON-049 I6 revision over the vision session. Real Pillow, a numpy fake for the
``vision.onnx`` session, ``transformers`` replaced by a recorder.

The idle tests set ``memory.clip_image_idle_unload`` to one second and sleep, because the
spec fixes the behaviour and not the name of the clock or of the timestamp."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
import pytest

from tests.ocr_fixtures import pillow_real  # noqa: F401 - the usefixtures marker resolves it
from tests.onnx_siglip_doubles import (
    IMAGE_SIZE,
    PROBE_NAMES,
    SIG,
    clip_dim,
    configure,
    fresh_query,
    image_call,
    image_reference,
    probe_images,
    ready_siglip,
    restart,
    sig,  # noqa: F401
    some_image,
    text_call,
    world,  # noqa: F401
    write_siglip_artifact,
)

pytestmark = pytest.mark.usefixtures("pillow_real")

MODEL = SIG
IDLE = 1.3


def _clip():
    from app.workers import clip

    return clip


def _ready(w, *, idle=None, **kw):
    configure(w, idle=idle)
    return ready_siglip(w, **kw)


def _warnings(w, *needles):
    return [r for r in w.caplog.records if r.levelno == logging.WARNING and all(n in r.getMessage() for n in needles)]


def _cos(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _vision_sessions(w) -> int:
    return w.ort.live_roles().count("siglip_vision")


# --- item 10 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PROBE_NAMES)
def test_spec_addon_222_item10_a_picture_of_any_mode_is_converted_resized_and_normalised_as_meta_json_says(sig, name):  # noqa: F811
    w = sig
    _ready(w)
    image = probe_images()[name]

    path, out = image_call(w, image)

    assert path == "onnx"
    vector = np.asarray(out)
    assert vector.dtype == np.float32 and vector.shape == (clip_dim(),)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)
    fed = w.ort.vision_inputs[-1]
    assert fed.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE) and fed.dtype == np.float32
    assert _cos(vector, image_reference(image, clip_dim())) >= 0.99999
    assert w.hf.loads == []


def test_spec_addon_222_item10_size_resampling_mean_and_std_come_from_meta_json(sig):  # noqa: F811
    w = sig
    custom = {"image_size": 32, "resample": 3, "mean": [0.1, 0.2, 0.3], "std": [0.9, 0.8, 0.7]}
    _ready(w, meta=custom)
    image = some_image()

    path, out = image_call(w, image)

    assert path == "onnx"
    assert w.ort.vision_inputs[-1].shape == (1, 3, 32, 32)
    expected = image_reference(image, clip_dim(), size=32, resample=3, mean=(0.1, 0.2, 0.3), std=(0.9, 0.8, 0.7))
    assert _cos(out, expected) >= 0.99999
    default = image_reference(image, clip_dim())
    assert _cos(out, default) < 0.99999, "the fixture must tell the two parameter sets apart"


def test_spec_addon_222_item10_a_picture_is_not_modified_by_the_encoder(sig):  # noqa: F811
    w = sig
    _ready(w)
    image = probe_images()["rgba half transparent"]
    before = (image.mode, image.size, image.tobytes())

    assert image_call(w, image)[0] == "onnx"

    assert (image.mode, image.size, image.tobytes()) == before


def test_spec_addon_222_item10_the_vision_session_is_created_on_the_first_picture_and_kept(sig):  # noqa: F811
    w = sig
    _ready(w)
    assert text_call(w, fresh_query())[0] == "onnx"
    assert w.ort.created_files() == ["text_body.onnx"]

    for seed in range(3):
        assert image_call(w, some_image(seed))[0] == "onnx"

    assert w.ort.created_files() == ["text_body.onnx", "vision.onnx"]
    assert w.ort.live_roles() == ["siglip_text_body", "siglip_vision"]


def test_spec_addon_222_item10_load_image_model_creates_the_vision_session_and_only_it(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)

    clip.load_image_model()
    clip.load_image_model()

    assert w.ort.created_files() == ["vision.onnx"]
    assert w.hf.loads == []
    assert image_call(w, some_image())[0] == "onnx"
    assert w.ort.created_files() == ["vision.onnx"]


def test_spec_addon_222_item10_load_image_model_raises_what_the_torch_path_raises_when_it_cannot(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    w.ort.fail_create_for["vision.onnx"] = RuntimeError("session failed")
    w.hf.fail = OSError("torch could not load")

    with pytest.raises(OSError, match="torch could not load"):
        clip.load_image_model()

    assert w.ort.attempts == 1, "the vision session was never tried"
    assert len(_warnings(w, "backend=torch")) == 1

    w.hf.fail = None
    w.ort.fail_create_for.clear()
    restart(w)
    clip.load_image_model()
    assert w.ort.created_files() == ["vision.onnx"]


def test_spec_addon_222_item10_without_an_artifact_load_image_model_is_the_torch_load(sig):  # noqa: F811
    w = sig
    clip = _clip()
    configure(w)
    w.add_hf_model(MODEL)
    w.hf.fail = OSError("torch could not load")

    with pytest.raises(OSError, match="torch could not load"):
        clip.load_image_model()

    assert w.ort.created == []
    assert w.hf.loads

    w.hf.fail = None
    restart(w)
    write_siglip_artifact(w)
    clip.load_image_model()
    assert w.ort.created_files() == ["vision.onnx"]


# --- item 12: the path an image call takes --------------------------------------------------------------


def test_spec_addon_222_item12_the_first_picture_that_switches_logs_backend_onnx_once_per_encoder(sig):  # noqa: F811
    w = sig
    _ready(w, build_seconds=37.0, lowest_cosine=0.999994)

    text_call(w, fresh_query())
    image_call(w, some_image(1))
    image_call(w, some_image(2))
    text_call(w, fresh_query())

    lines = [r for r in w.caplog.records if r.levelno == logging.INFO and "backend=onnx" in r.getMessage()]
    assert len(lines) == 2
    assert all("37" in r.getMessage() and "0.99999" in r.getMessage() for r in lines)


def test_spec_addon_222_item12_the_switch_drops_the_torch_full_model_and_only_that(sig, monkeypatch):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    torch_text, torch_full = object(), object()
    monkeypatch.setattr(clip, "_siglip_text_model", torch_text)
    monkeypatch.setattr(clip, "_siglip_text_loaded", True)
    monkeypatch.setattr(clip, "_siglip_full_model", torch_full)
    monkeypatch.setattr(clip, "_siglip_full_loaded", True)

    path, _ = image_call(w, some_image())

    assert path == "onnx"
    assert clip._siglip_full_model is None
    assert clip._siglip_text_model is torch_text


def test_spec_addon_222_item12_the_torch_full_model_is_kept_when_the_vision_session_cannot_be_created(sig, monkeypatch):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    torch_full = object()
    monkeypatch.setattr(clip, "_siglip_full_model", torch_full)
    monkeypatch.setattr(clip, "_siglip_full_loaded", True)
    w.ort.fail_create_for["vision.onnx"] = RuntimeError("cannot create")

    image_call(w, some_image())

    assert w.ort.attempts == 1, "the ONNX path was never tried"
    assert clip._siglip_full_model is torch_full


def test_spec_addon_222_item2_a_vision_session_that_cannot_be_created_warns_once_and_only_the_image_encoder_takes_torch(sig):  # noqa: F811
    w = sig
    _ready(w)
    w.ort.fail_create_for["vision.onnx"] = RuntimeError("cannot create")
    before = w.tree(w.root)

    paths = [image_call(w, some_image(i))[0] for i in range(3)]

    assert paths == ["torch"] * 3
    assert w.ort.attempts == 1
    assert len(_warnings(w, "backend=torch")) == 1
    assert text_call(w, fresh_query())[0] == "onnx"
    assert w.tree(w.root) == before

    w.ort.fail_create_for.clear()
    assert image_call(w, some_image(9))[0] == "torch", "the encoder stays on torch for the rest of the process"

    restart(w)
    assert image_call(w, some_image(9))[0] == "onnx"


def test_spec_addon_222_item2_a_token_table_that_cannot_be_mapped_leaves_the_image_encoder_on_onnx(sig):  # noqa: F811
    w = sig
    directory = _ready(w)
    table = directory / "tokens.npy"
    size = table.stat().st_size
    table.write_bytes((b"this is not an npy file" + b"\0" * size)[:size])

    assert text_call(w, fresh_query())[0] == "torch"
    assert len(_warnings(w, "backend=torch")) == 1
    assert image_call(w, some_image())[0] == "onnx"


def test_spec_addon_222_item2_a_session_that_raises_on_one_picture_reaches_the_caller_without_a_fallback(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    assert image_call(w, some_image(1))[0] == "onnx"
    w.ort.fail_run = RuntimeError("bad picture")

    with pytest.raises(RuntimeError, match="bad picture"):
        clip.embed_image(some_image(2))

    assert w.hf.loads == []
    w.ort.fail_run = None
    assert image_call(w, some_image(3))[0] == "onnx"


# --- I9 and the idle release (SPEC-ADDON-049 I6, revised) -------------------------------------------------------


def test_spec_addon_222_i9_the_vision_session_has_the_arena_and_memory_pattern_off_and_two_threads(sig):  # noqa: F811
    w = sig
    _ready(w)

    for seed in range(3):
        image_call(w, some_image(seed))

    created = [c for c in w.ort.created if c["path"].name == "vision.onnx"]
    assert len(created) == 1
    assert created[0]["arena"] is False and created[0]["pattern"] is False and created[0]["threads"] == 2


def test_spec_addon_222_revises_049_i6_the_vision_session_is_released_after_the_idle_timeout_and_comes_back_with_the_same_vector(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w, idle=1)
    image = some_image(5)
    _, first = image_call(w, image)
    text_call(w, fresh_query())
    assert w.ort.live_roles() == ["siglip_text_body", "siglip_vision"]

    time.sleep(IDLE)
    clip.check_idle_unload()

    assert w.ort.live_roles() == ["siglip_text_body"], "the text session stays resident, the vision session is released"
    path, second = image_call(w, image)
    assert path == "onnx"
    assert w.ort.created_files().count("vision.onnx") == 2
    assert w.ort.live_roles() == ["siglip_text_body", "siglip_vision"]
    assert _cos(first, second) >= 0.99999
    assert w.hf.loads == []


def test_spec_addon_222_revises_049_i6_the_text_encoder_is_never_released_by_the_idle_check(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w, idle=1)
    text_call(w, fresh_query())
    image_call(w, some_image())

    time.sleep(IDLE)
    clip.check_idle_unload()
    path, _ = text_call(w, fresh_query())

    assert path == "onnx"
    assert w.ort.created_files().count("text_body.onnx") == 1
    assert "siglip_text_body" in w.ort.live_roles()


def test_spec_addon_222_revises_049_i6_the_model_stays_inside_its_idle_window(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w, idle=600)
    image_call(w, some_image())

    time.sleep(0.3)
    clip.check_idle_unload()

    assert _vision_sessions(w) == 1
    image_call(w, some_image(2))
    assert w.ort.created_files().count("vision.onnx") == 1


def test_spec_addon_222_revises_049_i6_zero_means_never_release(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w, idle=0)
    image_call(w, some_image())

    time.sleep(IDLE)
    clip.check_idle_unload()

    assert _vision_sessions(w) == 1
    image_call(w, some_image(2))
    assert w.ort.created_files().count("vision.onnx") == 1


def test_spec_addon_222_revises_049_i6_the_idle_clock_starts_when_the_session_is_created(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w, idle=1)
    clip.load_image_model()

    time.sleep(0.6)
    clip.check_idle_unload()
    assert _vision_sessions(w) == 1

    time.sleep(0.8)
    clip.check_idle_unload()
    assert _vision_sessions(w) == 0


def test_spec_addon_222_revises_049_i6_never_releases_while_an_embedding_runs_and_stamps_the_time_it_ends(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w, idle=1)
    entered, release = threading.Event(), threading.Event()
    w.ort.run_gate["siglip_vision"] = (entered, release)
    image = some_image(7)
    out: list = []
    worker = threading.Thread(target=lambda: out.append(clip.embed_image(image)))
    worker.start()
    try:
        assert entered.wait(10), "the vision session never ran"
        time.sleep(IDLE)
        clip.check_idle_unload()
        assert _vision_sessions(w) == 1, "released under a running call"
    finally:
        release.set()
        worker.join(10)

    assert out and _cos(out[0], image_reference(image, clip_dim())) >= 0.99999
    clip.check_idle_unload()
    assert _vision_sessions(w) == 1, "the last use is the end of the call, not its start"
    assert w.ort.created_files().count("vision.onnx") == 1


def test_spec_addon_222_revises_049_i6_a_session_that_cannot_be_created_again_after_a_release_raises_to_the_caller(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w, idle=1)
    assert image_call(w, some_image())[0] == "onnx"
    time.sleep(IDLE)
    clip.check_idle_unload()
    assert _vision_sessions(w) == 0
    w.ort.fail_create_for["vision.onnx"] = RuntimeError("cannot create again")

    with pytest.raises(RuntimeError, match="cannot create again"):
        clip.embed_image(some_image(2))

    assert w.hf.loads == [], "an encoder that was on ONNX never goes back to torch"
    w.ort.fail_create_for.clear()
    assert image_call(w, some_image(3))[0] == "onnx"


# --- I3b and I7 -----------------------------------------------------------------------------------------------------------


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


def test_spec_addon_222_i3b_a_cold_start_race_creates_one_vision_session_and_loads_no_torch_model(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    entered, release = threading.Event(), threading.Event()
    w.ort.create_gate["vision.onnx"] = (entered, release)
    outs: list = []
    runner = threading.Thread(target=lambda: outs.extend(_threads(clip.embed_image, [(some_image(i),) for i in range(6)])))
    runner.start()
    assert entered.wait(10)
    time.sleep(0.3)
    release.set()
    runner.join(30)

    assert len(outs) == 6
    assert w.ort.created_files() == ["vision.onnx"]
    assert w.hf.loads == []
    assert len(w.ort.vision_inputs) == 6


def test_spec_addon_222_i3b_concurrent_pictures_of_different_sizes_return_what_one_after_another_return(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    images = [some_image(i, (24 + 17 * i, 20 + 11 * i)) for i in range(10)]

    together = _threads(clip.embed_image, [(im,) for im in images])
    alone = [clip.embed_image(im) for im in images]

    assert len(w.ort.vision_inputs) == 2 * len(images), "the vision session did not answer every picture"
    for a, b, im in zip(together, alone, images):
        assert _cos(a, b) >= 0.99999
        assert _cos(a, image_reference(im, clip_dim())) >= 0.99999


def test_spec_addon_222_i3b_text_and_picture_calls_at_the_same_time_return_what_each_returns_alone(sig):  # noqa: F811
    w = sig
    clip = _clip()
    _ready(w)
    images = [some_image(i, (30 + 9 * i, 40)) for i in range(4)]
    queries = [fresh_query("mixed") for _ in range(4)]

    def either(kind, item):
        return clip.embed_image(item) if kind == "image" else clip.embed_text_clip(item)

    jobs = [("image", im) for im in images] + [("text", q) for q in queries]
    together = _threads(either, jobs)
    clip.embed_text_clip.cache_clear()
    alone = [either(kind, item) for kind, item in jobs]

    assert len(w.ort.vision_inputs) == 2 * len(images) and len(w.ort.body_inputs) == 2 * len(queries)
    for a, b in zip(together, alone):
        assert _cos(a, b) >= 0.99999
    assert w.hf.loads == []


def test_spec_addon_222_i7_a_picture_call_starts_no_process_and_writes_nothing_under_onnx(sig):  # noqa: F811
    w = sig
    _ready(w)
    before = w.tree(w.cache)

    for seed in range(3):
        assert image_call(w, some_image(seed))[0] == "onnx"

    assert w.spawned == []
    assert w.tree(w.cache) == before
