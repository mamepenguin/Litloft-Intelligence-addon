"""SPEC-ADDON-204 items 1-3, I1, I2, I3 and the revised SPEC-ADDON-025 I2: on a keyed
``vec_clip`` the scene-segment search and ``/search`` with Scene search on read only
the request drive's frames.

Frames are unit vectors, so a frame placed at score ``s`` is at L2 distance
``sqrt(2 (1 - s))`` from the query and scores ``s`` back. ``hand_key`` puts the table
in the keyed state the spec defines, so each test fails on its own assertion until
the KNNs carry the drive.
"""

from __future__ import annotations

import dataclasses

import pytest

import app.workers.embedder  # noqa: F401  (so the stand-in reaches every importer)
from app import search as search_mod
from app.config import SearchConfig
from tests.clip_drive_db import (
    HOME,
    NULL,
    OTHER,
    Frames,
    hand_key,
    is_keyed,
    unkey,
)
from tests.ocr_fixtures import pillow_real  # noqa: F401
from tests.clip_frame_db import set_unmoved
from tests.search_endpoint_db import (  # noqa: F401
    api,
    patch_everywhere,
    search_index,
)
from tests.vec_partition_db import at_distance, unit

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


@pytest.fixture()
def frames(search_index, monkeypatch):  # noqa: F811
    """A keyed ``vec_clip`` and a CLIP text query at ``unit(dim, 0)``."""
    hand_key(search_index)
    set_unmoved(search_index)
    f = Frames(search_index)
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(f.dim, 0))
    return f


def _segments(api, frames, drive=HOME, params=None):  # noqa: F811
    frames.commit()
    return _ok(api(PATH, params or {"q": "cat"}, drive=drive))


def _crowd(frames, count, *, drive=OTHER, score=0.99, prefix="crowd", **kw):
    for i in range(count):
        frames.frame(f"{prefix}{i}", 10.0, score, drive=drive, **kw)


# ---------------------------------------------------------------------------
# Item 1 / I2: the scene-segment seeds are the drive's own nearest frames
# ---------------------------------------------------------------------------


def test_spec_addon_204_i2_other_drives_nearer_frames_do_not_change_the_drives_scene_segments(
    api, frames,  # noqa: F811
):
    for i in range(30):
        frames.frame(f"own{i:02d}", 10.0, 0.5 - 0.001 * i)
    baseline = _segments(api, frames)
    assert baseline["segments"], baseline
    assert baseline["partial"] is False

    _crowd(frames, KNN_K)
    crowded = _segments(api, frames)

    assert crowded == baseline


@pytest.mark.parametrize(
    "ineligible",
    [
        pytest.param(dict(active=False), id="inactive-file"),
        pytest.param(dict(t=None), id="frame-without-time"),
    ],
)
@pytest.mark.parametrize(
    "own_ineligible, partial, expected",
    [
        pytest.param(4094, True, ["own00", "own01"], id="4094-ineligible"),
        pytest.param(4093, False, ["own00", "own01", "own02"], id="4093-ineligible"),
    ],
)
def test_spec_addon_204_item_1_partial_counts_only_the_drives_own_ineligible_frames(
    api, frames, ineligible, own_ineligible, partial, expected,  # noqa: F811
):
    """``required_seeds`` at the default limit is the 041 boundary: 4,093 nearer
    ineligible frames leave three seeds, 4,094 leave two. The other drive's 4,096
    frames, nearer still, take no slot."""
    _crowd(frames, KNN_K, score=0.995)
    t = ineligible.get("t", 10.0)
    active = ineligible.get("active", True)
    for i in range(own_ineligible):
        frames.frame(f"bad{i}", t, 0.99, active=active)
    for i in range(30):
        frames.frame(f"own{i:02d}", 10.0, 0.5 - 0.001 * i)

    body = _segments(api, frames)

    assert body["partial"] is partial
    assert _ids(body) == expected


# ---------------------------------------------------------------------------
# I1 / states: a stale or NULL row drive can hide a file, never show another's
# ---------------------------------------------------------------------------


def test_spec_addon_204_i1_stale_and_null_row_drives_never_show_another_drives_file_and_null_rows_wait_for_the_repair(
    api, frames, search_index,  # noqa: F811
):
    from app.indexer import repair_unkeyed_vec_rows

    frames.frame("stale_other", 10.0, 0.99, drive=OTHER, row_drive=HOME)
    frames.frame("inactive_home", 10.0, 0.98, drive=HOME, active=False)
    frames.frame("null_home", 10.0, 0.97, drive=HOME, row_drive=NULL)
    frames.frame("own", 10.0, 0.97)
    for i in range(30):
        frames.frame(f"pad{i}", 10.0, 0.1)

    before = _ids(_segments(api, frames))

    assert "stale_other" not in before
    assert "inactive_home" not in before
    assert "null_home" not in before
    assert "own" in before
    assert "stale_other" not in _ids(_segments(api, frames, drive=OTHER))

    repair_unkeyed_vec_rows()

    after = _ids(_segments(api, frames))
    assert after[:2] == ["null_home", "own"]
    assert "stale_other" not in after
    assert "inactive_home" not in after


# ---------------------------------------------------------------------------
# Item 3: the unkeyed state runs today's all-drive KNN
# ---------------------------------------------------------------------------


def test_spec_addon_204_item_3_the_unkeyed_state_keeps_todays_all_drive_scene_knn(
    api, search_index, monkeypatch,  # noqa: F811
):
    """The same frames in both states: keyed, the crowd of another drive takes no
    slot; unkeyed, it fills the KNN as before the change."""
    set_unmoved(search_index)
    f = Frames(search_index)
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(f.dim, 0))
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    _crowd(f, KNN_K)
    for i in range(3):
        f.frame(f"own{i}", 10.0, 0.5)
    f.commit()

    keyed = _ok(api(PATH, {"q": "cat"}, drive=HOME))
    assert keyed["segments"] and keyed["partial"] is False

    unkey(search_index)
    unkeyed = _ok(api(PATH, {"q": "cat"}, drive=HOME))

    assert unkeyed == {"query": "cat", "segments": [], "partial": True}


# ---------------------------------------------------------------------------
# Item 2 / I3 / revised SPEC-ADDON-025 I2: /search with Scene search on
# ---------------------------------------------------------------------------


def _use_search_config(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**kwargs)),
    )


def _scene_on(index, limit, drive=HOME):
    return {
        m.embedding_id: m.score
        for m in search_mod._vector_search_clip(
            unit(index.dim("vec_clip"), 0), limit, mode="precision",
            include_scene_clip=True, drive=drive,
        )
    }


def _score(d: float) -> float:
    return 1.0 - d * d / 2.0


@pytest.mark.parametrize(
    "layout",
    [
        pytest.param(
            [("clip", 0.30), ("clip_thumbnail", 0.32), ("clip", 0.34), ("clip_thumbnail", 0.36),
             ("clip", 0.38), ("clip_thumbnail", 0.40), ("clip", 0.42), ("clip", 0.44),
             ("clip_thumbnail", 0.46), ("clip", 0.48), ("clip_thumbnail", 0.50),
             ("clip", 0.52), ("clip_thumbnail", 0.54)],
            id="both-types-interleaved",
        ),
        pytest.param(
            [("clip", 0.30 + 0.01 * i) for i in range(12)]
            + [("clip_thumbnail", 0.60 + 0.01 * i) for i in range(12)],
            id="one-type-holds-every-nearest-row",
        ),
        pytest.param(
            [("clip_thumbnail", 0.30 + 0.01 * i) for i in range(12)]
            + [("clip", 0.60 + 0.01 * i) for i in range(12)],
            id="the-other-type-holds-every-nearest-row",
        ),
        pytest.param([("clip", 0.30), ("clip_thumbnail", 0.31)], id="fewer-rows-than-limit"),
    ],
)
def test_spec_addon_204_i3_scene_on_with_a_drive_returns_the_drives_limit_nearest_frame_rows_of_either_type(
    search_index, monkeypatch, layout,  # noqa: F811
):
    """Every other drive's rows, and the drive's rows with a NULL row drive, are
    nearer than all of the drive's own."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    limit = 10
    hand_key(search_index)
    set_unmoved(search_index)
    f = Frames(search_index)
    dim = f.dim
    own = {}
    for i, (etype, d) in enumerate(layout):
        emb = f.frame(f"own{i}", 1.0, None, etype=etype,
                      vector=at_distance(dim, d, 10 + i))
        own[emb] = _score(d)
    for i in range(limit + 5):
        for etype in ("clip", "clip_thumbnail"):
            f.frame(f"far_{etype}{i}", 1.0, None, etype=etype, drive=OTHER,
                    vector=at_distance(dim, 0.05 + 0.005 * i, 200 + i))
            f.frame(f"null_{etype}{i}", 1.0, None, etype=etype, row_drive=NULL,
                    vector=at_distance(dim, 0.06 + 0.005 * i, 300 + i))
    f.commit()

    got = _scene_on(search_index, limit)

    nearest = sorted(own, key=lambda e: -own[e])[:limit]
    assert set(got) == set(nearest)
    for emb in nearest:
        assert got[emb] == pytest.approx(own[emb], abs=1e-4)


def test_spec_addon_204_i3_scene_on_in_the_unkeyed_state_keeps_todays_all_drive_rows(
    search_index, monkeypatch,  # noqa: F811
):
    """The same rows in both states: keyed, the drive's own nearest; unkeyed, the
    nearest rows of every drive, as before the change."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    assert is_keyed(search_index), search_index.create_sql("vec_clip")
    limit = 10
    set_unmoved(search_index)
    f = Frames(search_index)
    dim = f.dim
    own, foreign = {}, {}
    for i in range(limit + 2):
        d = 0.40 + 0.01 * i
        own[f.frame(f"own{i}", 1.0, None, vector=at_distance(dim, d, 10 + i))] = _score(d)
        d = 0.05 + 0.01 * i
        etype = ("clip", "clip_thumbnail")[i % 2]
        foreign[f.frame(f"far{i}", 1.0, None, etype=etype, drive=OTHER,
                        vector=at_distance(dim, d, 100 + i))] = _score(d)
    f.commit()

    keyed = _scene_on(search_index, limit)
    unkey(search_index)
    unkeyed = _scene_on(search_index, limit)

    assert set(keyed) == set(sorted(own, key=lambda e: -own[e])[:limit])
    assert set(unkeyed) == set(sorted(foreign, key=lambda e: -foreign[e])[:limit])
    for emb, score in unkeyed.items():
        assert score == pytest.approx(foreign[emb], abs=1e-4)


def test_spec_addon_204_i1_search_with_scene_on_returns_only_the_drives_active_files_whatever_the_row_drive(
    search_index, monkeypatch,  # noqa: F811
):
    hand_key(search_index)
    set_unmoved(search_index)
    f = Frames(search_index)
    dim = f.dim
    text_dim = search_index.dim("vec_text")
    monkeypatch.setattr(search_mod, "embed_text_clip", lambda *_a, **_k: unit(dim, 0))
    monkeypatch.setattr(search_mod, "embed_query", lambda *_a, **_k: unit(text_dim, 0))
    _use_search_config(monkeypatch, **PERMISSIVE)
    f.frame("stale_other", 1.0, None, drive=OTHER, row_drive=HOME,
            vector=at_distance(dim, 0.10, 1))
    f.frame("inactive_home", 1.0, None, active=False, vector=at_distance(dim, 0.11, 2))
    f.frame("home_scene", 1.0, None, vector=at_distance(dim, 0.30, 3))
    f.frame("home_pic", None, None, etype="clip_thumbnail", vector=at_distance(dim, 0.32, 4))
    for i in range(60):
        f.frame(f"other{i}", 1.0, None, drive=OTHER, vector=at_distance(dim, 0.05, 100 + i))
    f.commit()

    response = search_mod.search("cat", drive=HOME, include_scene_clip=True)

    ids = {r.file_id if not isinstance(r, dict) else r["file_id"] for r in response.results}
    assert ids == {"home_scene", "home_pic"}


# ---------------------------------------------------------------------------
# Item 1 with a floor: the image query's scenes
# ---------------------------------------------------------------------------


@pytest.fixture()
def image_query(search_index, monkeypatch, make_settings, pillow_real):  # noqa: F811
    import importlib

    import app.main  # noqa: F401
    from app.config import FeaturesConfig
    from tests import ocr_fixtures

    ocr_fixtures.install(monkeypatch, lines=())
    importlib.reload(importlib.import_module("app.image_query"))
    hand_key(search_index)
    set_unmoved(search_index)
    f = Frames(search_index)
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


def _ask_image(frames):
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from app.main import app

    frames.commit()
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20), (250, 250, 250)).save(buffer, "PNG")
    response = TestClient(app).post(
        "/search/by-image", content=buffer.getvalue(),
        headers={"Content-Type": "image/png", "X-Lit-Drive": HOME},
    )
    return _ok(response)


def test_spec_addon_204_item_1_the_image_querys_scenes_come_from_the_drives_frames_behind_another_drives_crowd(
    image_query,
):
    _crowd(image_query, KNN_K, score=0.99)
    image_query.frame("own", 10.0, 0.80)

    body = _ask_image(image_query)

    assert [h["file_id"] for h in body["scenes"]] == ["own"]
    assert body["scenes_partial"] is False


def test_spec_addon_204_item_1_scenes_partial_is_true_when_the_drives_4096th_frame_is_at_or_above_the_floor(
    image_query,
):
    _crowd(image_query, KNN_K, score=0.99)
    for i in range(KNN_K):
        image_query.frame(f"own{i}", 10.0, 0.80)

    body = _ask_image(image_query)

    assert body["scenes"]
    assert {h["file_id"] for h in body["scenes"]} <= {f"own{i}" for i in range(KNN_K)}
    assert body["scenes_partial"] is True


def test_spec_addon_204_item_1_scenes_partial_is_false_when_the_drives_4096th_frame_is_below_the_floor(
    image_query,
):
    _crowd(image_query, KNN_K, score=0.99)
    image_query.frame("own", 10.0, 0.90)
    for i in range(KNN_K + 4):
        image_query.frame(f"low{i}", 10.0, 0.40)

    body = _ask_image(image_query)

    assert [h["file_id"] for h in body["scenes"]] == ["own"]
    assert body["scenes_partial"] is False
