"""SPEC-ADDON-207 items 6-8, I3, I4 and I10 for the scene paths: in the moved state
the scene-segment search and ``/search`` with Scene search on read the frames from
the frame table by int8 KNN and score them from their float16 copy.

Frames are placed in the frame table as the spec's Definitions store them
(``tests.clip_frame_db``), so these tests do not depend on the startup move.
"""

from __future__ import annotations

import dataclasses

import pytest

import app.workers.embedder  # noqa: F401  (so the stand-in reaches every importer)
from app import search as search_mod
from app.config import SearchConfig
from tests.clip_drive_db import HOME, NULL, OTHER, THIRD
from tests.clip_frame_db import (
    FRAME_TABLE,
    Library,
    at_score,
    float_score,
    frame_rows,
    frame_score,
    has_frame_table,
    moved_flag,
    not_half_representable,
    reversed_pairs,
    set_moved,
    set_unmoved,
)
from tests.ocr_fixtures import pillow_real  # noqa: F401
from tests.search_endpoint_db import (  # noqa: F401
    api,
    patch_everywhere,
    search_index,
)
from tests.vec_partition_db import unit

PATH = "/search/scene-segments"
KNN_K = 4096

PERMISSIVE = dict(
    score_gap_threshold=0.0,
    min_score_clip_thumbnail=-1.0,
    min_score_clip=-1.0,
    score_cutoff_margin=10.0,
)


def _ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def _ids(body) -> list[str]:
    return [s["file_id"] for s in body["segments"]]


def _use_search_config(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**kwargs)),
    )


@pytest.fixture()
def lib(search_index, monkeypatch):  # noqa: F811
    """The moved state, and a CLIP text query at ``unit(dim, 0)``."""
    set_moved(search_index)
    f = Library(search_index)
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(f.dim, 0))
    return f


def _segments(api, lib, drive=HOME):  # noqa: F811
    lib.commit()
    return _ok(api(PATH, {"q": "cat"}, drive=drive))


def _crowd(lib, count, *, drive=OTHER, score=0.99, prefix="crowd", **kw):
    for i in range(count):
        lib.frame(f"{prefix}{i}", 10.0, at_score(lib.dim, score, 1000 + i), drive=drive, **kw)


# ---------------------------------------------------------------------------
# Item 6 / I3: the scene-segment seeds come from frame KNN(4096, drive)
# ---------------------------------------------------------------------------


def test_spec_addon_207_item_6_scene_segments_find_frames_held_only_in_the_frame_table(
    api, lib,  # noqa: F811
):
    q = unit(lib.dim, 0)
    v = not_half_representable(lib.dim, 0.70, 3)
    lib.frame("own", 10.0, v)
    for i in range(30):
        lib.frame(f"pad{i}", 10.0, at_score(lib.dim, 0.1, 100 + i))

    body = _segments(api, lib)

    assert _ids(body)[0] == "own"
    assert body["segments"][0]["score"] == pytest.approx(frame_score(q, v), abs=1e-4)
    assert body["segments"][0]["score"] != pytest.approx(float_score(q, v), abs=5e-5)


def test_spec_addon_207_i3_other_drives_nearer_frames_do_not_change_the_drives_scene_segments(
    api, lib,  # noqa: F811
):
    for i in range(30):
        lib.frame(f"own{i:02d}", 10.0, at_score(lib.dim, 0.5 - 0.001 * i, 10 + i))
    baseline = _segments(api, lib)
    assert baseline["segments"], baseline
    assert baseline["partial"] is False

    _crowd(lib, KNN_K)
    crowded = _segments(api, lib)

    assert crowded == baseline


def test_spec_addon_207_i3_seeds_are_ordered_by_float16_score_where_int8_order_disagrees(
    api, lib,  # noqa: F811
):
    """In each pair the int8 distance puts ``a`` first and the frame score ``b``."""
    q = unit(lib.dim, 0)
    pairs = reversed_pairs(lib.dim, q, 3)
    expected = {}
    for n, (a, b) in enumerate(pairs):
        lib.frame(f"a{n}", 10.0, a)
        lib.frame(f"b{n}", 10.0, b)
        expected[f"a{n}"] = frame_score(q, a)
        expected[f"b{n}"] = frame_score(q, b)
    for i in range(30):
        lib.frame(f"pad{i}", 10.0, at_score(lib.dim, 0.05, 200 + i))

    body = _segments(api, lib)

    got = [(s["file_id"], s["score"]) for s in body["segments"] if s["file_id"] in expected]
    assert len(got) >= 4
    assert [g[0] for g in got] == sorted(expected, key=lambda e: -expected[e])[:len(got)]
    for file_id, score in got:
        assert score == pytest.approx(expected[file_id], abs=1e-4), file_id


# ---------------------------------------------------------------------------
# I4: the drive and active filters, whatever the row drive
# ---------------------------------------------------------------------------


def test_spec_addon_207_i4_stale_and_null_frame_drives_never_show_another_drives_or_an_inactive_file(
    api, lib,  # noqa: F811
):
    lib.frame("stale_other", 10.0, at_score(lib.dim, 0.99, 1), drive=OTHER, row_drive=HOME)
    lib.frame("inactive_home", 10.0, at_score(lib.dim, 0.98, 2), active=False)
    lib.frame("null_home", 10.0, at_score(lib.dim, 0.97, 3), row_drive=NULL)
    lib.frame("own", 10.0, at_score(lib.dim, 0.96, 4))
    for i in range(30):
        lib.frame(f"pad{i}", 10.0, at_score(lib.dim, 0.1, 100 + i))

    home = _ids(_segments(api, lib))
    other = _ids(_segments(api, lib, drive=OTHER))

    assert home[0] == "own"
    assert not {"stale_other", "inactive_home", "null_home"} & set(home)
    assert "stale_other" not in other


# ---------------------------------------------------------------------------
# Item 6 with a floor: the image query's scenes
# ---------------------------------------------------------------------------


@pytest.fixture()
def image_query(search_index, monkeypatch, make_settings, pillow_real):  # noqa: F811
    import importlib

    import app.main  # noqa: F401
    from app.config import FeaturesConfig
    from tests import ocr_fixtures

    ocr_fixtures.install(monkeypatch, lines=())
    importlib.reload(importlib.import_module("app.image_query"))
    set_moved(search_index)
    f = Library(search_index)
    text_dim = search_index.dim("vec_text")
    patch_everywhere(monkeypatch, "embed_image", lambda *_a, **_k: unit(f.dim, 0))
    patch_everywhere(
        monkeypatch, "embed_texts",
        lambda texts, *_a, **_k: [unit(text_dim, 0) for _ in (
            [texts] if isinstance(texts, str) else list(texts))],
    )

    async def _hydrate(ids):
        return {fid: {"id": fid} for fid in ids}

    patch_everywhere(monkeypatch, "hydrate_files", _hydrate)
    settings = make_settings(
        search=SearchConfig(  # type: ignore[call-arg]
            min_score_image_query=0.70, min_score_text=0.50, score_cutoff_margin=0.20,
        ),
        features=FeaturesConfig(image_ocr="false"),  # type: ignore[call-arg]
    )
    patch_everywhere(monkeypatch, "settings", settings)
    return f


def _ask_image(lib):
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from app.main import app

    lib.commit()
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), (250, 250, 250)).save(buffer, "PNG")
    response = TestClient(app).post(
        "/search/by-image", content=buffer.getvalue(),
        headers={"Content-Type": "image/png", "X-Lit-Drive": HOME},
    )
    return _ok(response)


@pytest.mark.parametrize(
    "own, partial",
    [
        pytest.param(KNN_K, True, id="4096-rows-at-or-above-the-floor"),
        pytest.param(KNN_K - 1, False, id="4095-rows-the-knn-was-not-full"),
    ],
)
def test_spec_addon_207_item_6_scenes_partial_needs_a_full_knn_whose_lowest_score_is_at_or_above_the_floor(
    image_query, own, partial,
):
    _crowd(image_query, KNN_K, score=0.99)
    for i in range(own):
        image_query.frame(f"own{i}", 10.0, at_score(image_query.dim, 0.80, 5000 + i))

    body = _ask_image(image_query)

    assert body["scenes"]
    assert {h["file_id"] for h in body["scenes"]} <= {f"own{i}" for i in range(own)}
    assert body["scenes_partial"] is partial


def test_spec_addon_207_item_6_scenes_partial_is_false_when_the_lowest_frame_score_is_below_the_floor(
    image_query,
):
    _crowd(image_query, KNN_K, score=0.99)
    image_query.frame("own", 10.0, at_score(image_query.dim, 0.90, 1))
    for i in range(KNN_K + 4):
        image_query.frame(f"low{i}", 10.0, at_score(image_query.dim, 0.40, 5000 + i))

    body = _ask_image(image_query)

    assert [h["file_id"] for h in body["scenes"]] == ["own"]
    assert body["scenes_partial"] is False


# ---------------------------------------------------------------------------
# Item 7 / I3: /search with Scene search on, no scope
# ---------------------------------------------------------------------------


def _scene_on(index, limit, drive=HOME, constraint=None):
    kwargs = {} if constraint is None else {"file_id_constraint": constraint}
    return {
        m.embedding_id: m.score
        for m in search_mod._vector_search_clip(
            unit(index.dim("vec_clip"), 0), limit, mode="precision",
            include_scene_clip=True, drive=drive, **kwargs,
        )
    }


def _merged_layout(lib, q, *, own_drive=HOME):
    """Frames and thumbnails of the drive interleaved by score, other drives' rows and
    NULL-drive rows nearer than all of them, and a straggler nearest of all."""
    want = {}
    for i in range(12):
        s = 0.60 - 0.02 * i
        if i % 2:
            v = at_score(lib.dim, s, 10 + i)
            emb = lib.thumb(f"pic{i}", v, drive=own_drive)
            want[emb] = float_score(q, v)
        else:
            v = not_half_representable(lib.dim, s, 10 + i)
            emb = lib.frame(f"vid{i}", 1.0, v, drive=own_drive)
            want[emb] = frame_score(q, v)
    for i in range(15):
        lib.frame(f"far_vid{i}", 1.0, at_score(lib.dim, 0.95, 200 + i), drive=OTHER)
        lib.thumb(f"far_pic{i}", at_score(lib.dim, 0.95, 300 + i), drive=OTHER)
        lib.frame(f"null_vid{i}", 1.0, at_score(lib.dim, 0.94, 400 + i), row_drive=NULL)
    straggler = lib.frame("strag", 1.0, at_score(lib.dim, 0.99, 900), home="vec_clip")
    return want, straggler


def test_spec_addon_207_item_7_scene_on_with_a_drive_merges_the_drives_thumbnails_and_frames_by_score(
    search_index, lib, monkeypatch,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    q = unit(lib.dim, 0)
    want, straggler = _merged_layout(lib, q)
    lib.commit()
    limit = 8

    got = _scene_on(search_index, limit)

    nearest = sorted(want, key=lambda e: -want[e])[:limit]
    assert set(got) == set(nearest)
    for emb in nearest:
        assert got[emb] == pytest.approx(want[emb], abs=1e-6), emb
    assert straggler not in got


def test_spec_addon_207_item_7_scene_on_without_a_drive_merges_every_drives_rows_but_never_a_straggler(
    search_index, lib, monkeypatch,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    q = unit(lib.dim, 0)
    want = {}
    for i, drive in enumerate((HOME, OTHER, THIRD, None)):
        v = not_half_representable(lib.dim, 0.70 - 0.05 * i, 10 + i)
        kw = {"row_drive": NULL} if drive is None else {"drive": drive}
        want[lib.frame(f"vid{i}", 1.0, v, **kw)] = frame_score(q, v)
        t = at_score(lib.dim, 0.68 - 0.05 * i, 50 + i)
        want[lib.thumb(f"pic{i}", t, **kw)] = float_score(q, t)
    straggler = lib.frame("strag", 1.0, at_score(lib.dim, 0.99, 900), home="vec_clip")
    lib.commit()

    got = _scene_on(search_index, 20, drive=None)

    assert set(got) == set(want)
    for emb, score in want.items():
        assert got[emb] == pytest.approx(score, abs=1e-6), emb
    assert straggler not in got


def test_spec_addon_207_i4_search_with_scene_on_returns_a_file_through_its_frame_rows_alone(
    search_index, lib, monkeypatch,  # noqa: F811
):
    text_dim = search_index.dim("vec_text")
    monkeypatch.setattr(search_mod, "embed_text_clip", lambda *_a, **_k: unit(lib.dim, 0))
    monkeypatch.setattr(search_mod, "embed_query", lambda *_a, **_k: unit(text_dim, 0))
    _use_search_config(monkeypatch, **PERMISSIVE)
    lib.frame("stale_other", 1.0, at_score(lib.dim, 0.99, 1), drive=OTHER, row_drive=HOME)
    lib.frame("inactive_home", 1.0, at_score(lib.dim, 0.98, 2), active=False)
    lib.frame("home_scene", 1.0, at_score(lib.dim, 0.70, 3))
    lib.thumb("home_pic", at_score(lib.dim, 0.68, 4))
    for i in range(60):
        lib.frame(f"other{i}", 1.0, at_score(lib.dim, 0.97, 100 + i), drive=OTHER)
    lib.commit()

    response = search_mod.search("cat", drive=HOME, include_scene_clip=True)

    ids = {r.file_id if not isinstance(r, dict) else r["file_id"] for r in response.results}
    assert ids == {"home_scene", "home_pic"}


# ---------------------------------------------------------------------------
# Item 8 / I3: the scoped CLIP path with Scene search on
# ---------------------------------------------------------------------------


def test_spec_addon_207_item_8_a_small_scope_ranks_its_thumbnails_and_frames_of_both_homes_exactly(
    search_index, lib, monkeypatch,  # noqa: F811
):
    """At or below ``_SCOPE_EXACT_ROWS``: a straggler is scored from its float32
    vector, a frame-table row from its float16 copy."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    q = unit(lib.dim, 0)
    want = {}
    v = not_half_representable(lib.dim, 0.70, 1)
    want[lib.frame("vid", 1.0, v)] = frame_score(q, v)
    v = not_half_representable(lib.dim, 0.66, 2)
    want[lib.frame("vid", 2.0, v)] = frame_score(q, v)
    v = not_half_representable(lib.dim, 0.68, 3)
    want[lib.frame("vid", 3.0, v, home="vec_clip")] = float_score(q, v)
    v = at_score(lib.dim, 0.64, 4)
    want[lib.thumb("pic", v)] = float_score(q, v)
    for i in range(40):
        lib.frame(f"out{i}", 1.0, at_score(lib.dim, 0.95, 100 + i))
    lib.commit()

    got = _scene_on(search_index, 10, constraint=["vid", "pic"])

    assert set(got) == set(want)
    for emb, score in want.items():
        assert got[emb] == pytest.approx(score, abs=1e-6), emb


def test_spec_addon_207_item_8_a_small_scope_returns_its_limit_best_rows(
    search_index, lib, monkeypatch,  # noqa: F811
):
    _use_search_config(monkeypatch, **PERMISSIVE)
    q = unit(lib.dim, 0)
    want = {}
    for i in range(6):
        v = at_score(lib.dim, 0.70 - 0.02 * i, 10 + i)
        home = "vec_clip" if i == 2 else FRAME_TABLE
        want[lib.frame("vid", float(i), v, home=home)] = (
            float_score(q, v) if home == "vec_clip" else frame_score(q, v)
        )
    lib.commit()

    got = _scene_on(search_index, 3, constraint=["vid"])

    assert set(got) == set(sorted(want, key=lambda e: -want[e])[:3])


def test_spec_addon_207_item_8_a_scope_above_the_exact_size_returns_its_in_scope_rows_of_the_merged_legs(
    search_index, lib, monkeypatch,  # noqa: F811
):
    """``_SCOPE_EXACT_ROWS`` set to 10; the scope holds 40 rows, and 25 rows outside
    it are nearer than any of them."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    monkeypatch.setattr(search_mod, "_SCOPE_EXACT_ROWS", 10)
    q = unit(lib.dim, 0)
    want = {}
    scope = []
    for i in range(20):
        fid = f"in{i:02d}"
        scope.append(fid)
        v = at_score(lib.dim, 0.80 - 0.01 * i, 10 + i)
        want[lib.frame(fid, 1.0, v)] = frame_score(q, v)
        p = f"inpic{i:02d}"
        scope.append(p)
        t = at_score(lib.dim, 0.795 - 0.01 * i, 100 + i)
        want[lib.thumb(p, t)] = float_score(q, t)
    for i in range(25):
        lib.frame(f"out{i}", 1.0, at_score(lib.dim, 0.95, 300 + i))
    lib.commit()
    limit = 10

    got = _scene_on(search_index, limit, constraint=scope)

    nearest = sorted(want, key=lambda e: -want[e])[:limit]
    assert set(got) == set(nearest)
    for emb in nearest:
        assert got[emb] == pytest.approx(want[emb], abs=1e-6), emb


@pytest.mark.parametrize(
    "frames, found",
    [
        pytest.param(9, True, id="10-scope-rows-read-exactly"),
        pytest.param(10, False, id="11-scope-rows-take-the-knn-legs"),
    ],
)
def test_spec_addon_207_item_8_the_exact_read_ends_one_row_above_scope_exact_rows(
    search_index, lib, monkeypatch, frames, found,  # noqa: F811
):
    """``_SCOPE_EXACT_ROWS`` set to 10. A straggler in the scope is read by id on the
    exact path; no KNN leg finds it."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    monkeypatch.setattr(search_mod, "_SCOPE_EXACT_ROWS", 10)
    q = unit(lib.dim, 0)
    want = {}
    for i in range(frames):
        v = at_score(lib.dim, 0.80 - 0.01 * i, 10 + i)
        want[lib.frame("vid", float(i), v)] = frame_score(q, v)
    straggler = lib.frame("vid", 99.0, at_score(lib.dim, 0.90, 99), home="vec_clip")
    lib.commit()

    got = _scene_on(search_index, 20, constraint=["vid"])

    assert set(want) <= set(got)
    assert (straggler in got) is found
    if found:
        assert got[straggler] == pytest.approx(0.90, abs=1e-5)


# ---------------------------------------------------------------------------
# I10: the unmoved state, and the state read when a reader runs
# ---------------------------------------------------------------------------


def test_spec_addon_207_i10_each_scene_search_reads_the_state_when_it_runs(
    api, search_index, monkeypatch,  # noqa: F811
):
    """Frames of ``old`` in ``vec_clip`` and of ``new`` in the frame table, at once:
    the unmoved state finds only ``old``, the moved state only ``new``."""
    f = Library(search_index)
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(f.dim, 0))
    f.frame("old", 10.0, at_score(f.dim, 0.70, 1), home="vec_clip")
    f.frame("new", 10.0, at_score(f.dim, 0.70, 2))
    for i in range(30):
        f.frame(f"pad{i}", 10.0, at_score(f.dim, 0.05, 100 + i), home="vec_clip")
        f.frame(f"fpad{i}", 10.0, at_score(f.dim, 0.05, 200 + i))
    f.commit()

    set_unmoved(search_index)
    unmoved = _ids(_ok(api(PATH, {"q": "cat"}, drive=HOME)))
    set_moved(search_index)
    moved = _ids(_ok(api(PATH, {"q": "cat"}, drive=HOME)))

    assert unmoved[0] == "old" and "new" not in unmoved
    assert moved[0] == "new" and "old" not in moved


def test_spec_addon_207_i10_the_unmoved_state_keeps_todays_scene_search_with_an_empty_frame_table(
    api, search_index, monkeypatch,  # noqa: F811
):
    f = Library(search_index)
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(f.dim, 0))
    for i in range(30):
        f.frame(f"own{i:02d}", 10.0, at_score(f.dim, 0.5 - 0.001 * i, 10 + i), home="vec_clip")
    f.commit()
    set_unmoved(search_index)

    body = _ok(api(PATH, {"q": "cat"}, drive=HOME))

    assert has_frame_table(search_index)
    assert frame_rows(search_index) == {}
    assert moved_flag(search_index) is None
    assert _ids(body)[0] == "own00"
    assert body["segments"][0]["score"] == pytest.approx(0.5, abs=1e-4)
