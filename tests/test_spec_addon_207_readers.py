"""SPEC-ADDON-207 items 9-10, the reads by id, I3, I4, I6 and I9: tag kNN, similar
files and the scene-candidate reads in the moved state, and the thumbnail readers
before and after the move.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from app import search as search_mod
from app.config import SearchConfig
from tests.clip_drive_db import HOME, NULL, OTHER, THIRD, Frames
from tests.clip_frame_db import (
    FRAME_TABLE,
    Library,
    at_score,
    float_score,
    frame_rows,
    frame_score,
    homes,
    moved_flag,
    not_half_representable,
    set_moved,
    set_unmoved,
)
from tests.scene_sections_db import Video, basis
from tests.search_endpoint_db import DRIVE, api, patch_everywhere  # noqa: F401
from tests.vec_partition_db import (  # noqa: F401
    at_distance,
    search_index,
    start,
    unit,
)

PERMISSIVE = dict(
    score_gap_threshold=0.0,
    min_score_clip_thumbnail=-1.0,
    min_score_clip=-1.0,
    score_cutoff_margin=10.0,
)


def _use_search_config(monkeypatch, **kwargs) -> None:
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**kwargs)),
    )


# ---------------------------------------------------------------------------
# Item 9 / I3 / I4: tag kNN
# ---------------------------------------------------------------------------


def _tag_knn(index, k, drive=HOME):
    from app.workers import tag_knn

    return tag_knn._query_nearest_file_ids(unit(index.dim("vec_clip"), 0), "src", k, drive)


def test_spec_addon_207_item_9_tag_knn_merges_thumbnails_and_frame_table_frames_by_score(
    search_index,
):
    set_moved(search_index)
    lib = Library(search_index)
    q = unit(lib.dim, 0)
    want = {}
    lib.thumb("src", q)
    for i in range(6):
        s = 0.70 - 0.02 * i
        if i % 2:
            v = at_score(lib.dim, s, 10 + i)
            lib.thumb(f"pic{i}", v)
            want[f"pic{i}"] = float_score(q, v)
        else:
            v = not_half_representable(lib.dim, s, 10 + i)
            lib.frame(f"vid{i}", 1.0, v)
            want[f"vid{i}"] = frame_score(q, v)
    lib.frame("strag", 1.0, at_score(lib.dim, 0.99, 900), home="vec_clip")
    lib.commit()

    got = dict(_tag_knn(search_index, 4))

    nearest = sorted(want, key=lambda f: -want[f])[:4]
    assert set(got) == set(nearest)
    for file_id in nearest:
        assert got[file_id] == pytest.approx(want[file_id], abs=1e-6), file_id
    assert "strag" not in got


def test_spec_addon_207_i4_tag_knn_returns_the_drives_active_files_through_frames_alone_behind_other_drives(
    search_index,
):
    """Other drives' frames, nearer than all of the drive's own, fill more than the
    first fetch; a stale frame drive never shows another drive's file."""
    set_moved(search_index)
    lib = Library(search_index)
    q = unit(lib.dim, 0)
    lib.thumb("src", q)
    for i in range(60):
        lib.frame(f"far{i}", 1.0, at_score(lib.dim, 0.95, 1000 + i),
                  drive=(OTHER, THIRD)[i % 2])
    lib.frame("stale", 1.0, at_score(lib.dim, 0.94, 3), drive=OTHER, row_drive=HOME)
    lib.frame("asleep", 1.0, at_score(lib.dim, 0.94, 4), active=False)
    want = {}
    for i in range(5):
        v = at_score(lib.dim, 0.60 - 0.01 * i, 20 + i)
        lib.frame(f"own{i}", 1.0, v)
        want[f"own{i}"] = frame_score(q, v)
    lib.commit()

    got = _tag_knn(search_index, 5)

    assert {f for f, _ in got} == set(want)


# ---------------------------------------------------------------------------
# Item 10 / I3: similar files by scene frames (the debug endpoint)
# ---------------------------------------------------------------------------


def test_spec_addon_207_item_10_similar_files_by_clip_average_the_sources_frames_and_scan_the_frame_table(
    search_index,
):
    set_moved(search_index)
    lib = Library(search_index)
    dim = lib.dim
    lib.frame("src", 1.0, basis(dim, 0))
    lib.frame("src", 2.0, basis(dim, 1))
    q = (basis(dim, 0) + basis(dim, 1)) / np.float32(np.sqrt(2.0))
    want = {}
    for i, cos in enumerate((0.95, 0.93, 0.91, 0.80)):
        v = (cos * q + np.sqrt(1.0 - cos * cos) * basis(dim, 10 + i)).astype(np.float32)
        lib.frame(f"c{i}", 1.0, v)
        want[f"c{i}"] = frame_score(q, v)
    for i in range(40):
        lib.frame(f"n{i}", 1.0, at_score(dim, 0.99, 200 + i), drive=OTHER)
    lib.commit()

    got = {
        r["file_id"]: r["score"]
        for r in search_mod._find_similar_by_embedding("src", "clip", 4, HOME)
    }

    nearest = sorted(want, key=lambda f: -want[f])[:3]
    assert set(got) == set(nearest)
    for file_id in nearest:
        assert got[file_id] == pytest.approx(want[file_id], abs=1e-5), file_id


def test_spec_addon_207_item_10_a_source_with_a_straggler_frame_is_read_from_its_home(
    search_index,
):
    set_moved(search_index)
    lib = Library(search_index)
    dim = lib.dim
    lib.frame("src", 1.0, basis(dim, 0), home="vec_clip")
    for i in range(3):
        lib.frame(f"c{i}", 1.0, at_score(dim, 0.90 - 0.02 * i, 10 + i))
    lib.frame("low", 1.0, at_score(dim, 0.60, 30))
    lib.commit()

    got = [r["file_id"] for r in search_mod._find_similar_by_embedding("src", "clip", 5, HOME)]

    assert got == ["c0", "c1", "c2"]


# ---------------------------------------------------------------------------
# Reads by id / I6: the scene candidates of the representative-frame selection
# ---------------------------------------------------------------------------


EVERY_10S = [5.0 + 10 * k for k in range(60)]


def _scenes(api, file_id):  # noqa: F811
    response = api(f"/files/{file_id}/scenes", {}, drive=DRIVE)
    assert response.status_code == 200, response.text
    return response.json()


def test_spec_addon_207_i6_scene_candidates_read_from_the_frame_table_give_the_same_sections_as_before_the_move(
    api, search_index,  # noqa: F811
):
    """Basis vectors are exact in float16, so the widened copy equals the vector."""
    set_unmoved(search_index)
    video = Video(search_index, "blocks8")
    for t in EVERY_10S:
        video.clip(t, basis(video.clip_dim, int(t // 75.0)))
    video.commit()
    before = _scenes(api, "blocks8")
    assert before["candidate_count"] == 60

    start()

    assert moved_flag(search_index) == "1"
    assert set(homes(search_index).values()) == {FRAME_TABLE}
    assert len(frame_rows(search_index)) == 60
    assert _scenes(api, "blocks8") == before


def test_spec_addon_207_i6_a_straggler_is_still_a_scene_candidate_read_from_vec_clip(
    api, search_index,  # noqa: F811
):
    set_moved(search_index)
    lib = Library(search_index)
    dim = lib.dim
    lib.file("vid", drive=DRIVE, duration=600.0)
    for n, t in enumerate(EVERY_10S[:30]):
        lib.frame("vid", t, basis(dim, n), drive=DRIVE)
    lib.frame("vid", 305.0, basis(dim, 40), drive=DRIVE, home="vec_clip")
    lib.commit()

    body = _scenes(api, "vid")

    assert body["candidate_count"] == 31


# ---------------------------------------------------------------------------
# I9: thumbnail readers return the same rows and scores after the move
# ---------------------------------------------------------------------------


@pytest.fixture()
def thumbs(search_index, monkeypatch):  # noqa: F811
    """Thumbnails of three drives and scene frames, written in the unmoved state."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    set_unmoved(search_index)
    f = Frames(search_index)
    dim = f.dim
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(dim, 0))

    import app.main  # noqa: F401

    async def _hydrate(ids):
        return {fid: {"id": fid} for fid in ids}

    patch_everywhere(monkeypatch, "hydrate_files", _hydrate)
    f.frame("src", None, None, etype="clip_thumbnail", emb_id="e_src", vector=unit(dim, 0))
    n = 0
    for drive in (HOME, OTHER, THIRD):
        for i in range(30):
            n += 1
            kw = {"row_drive": NULL} if i % 7 == 0 else {}
            f.frame(f"{drive}_pic{i}", None, None, etype="clip_thumbnail", drive=drive,
                    vector=at_distance(dim, 0.2 + 0.01 * (n % 50), n), **kw)
            f.frame(f"{drive}_vid{i // 4}", float(i), None, drive=drive,
                    vector=at_distance(dim, 0.15 + 0.01 * (n % 50), 400 + n))
    f.commit()
    return search_index


def _before_and_after_the_move(index, read):
    before = read()
    start()
    assert moved_flag(index) == "1"
    assert len(frame_rows(index)) == 90
    return before, read()


def _matches(ms):
    return sorted((m.embedding_id, round(m.score, 6)) for m in ms)


def test_spec_addon_207_i9_the_thumbnail_only_clip_path_is_the_same_after_the_move(thumbs):
    def read():
        return _matches(search_mod._vector_search_clip(
            unit(thumbs.dim("vec_clip"), 0), 20, mode="precision",
            include_scene_clip=False, drive=HOME,
        ))

    before, after = _before_and_after_the_move(thumbs, read)

    assert before
    assert after == before


def test_spec_addon_207_i9_similar_files_by_thumbnail_are_the_same_after_the_move(thumbs):
    def read():
        return [
            (r["file_id"], round(r["score"], 6))
            for r in search_mod._find_similar_by_embedding("src", "clip_thumbnail", 6, HOME)
        ]

    before, after = _before_and_after_the_move(thumbs, read)

    assert before
    assert after == before


def test_spec_addon_207_i9_search_images_is_the_same_after_the_move(thumbs, api):  # noqa: F811
    def read():
        response = api("/search/images", {"q": "cat"}, drive=HOME)
        assert response.status_code == 200, response.text
        return response.json()

    before, after = _before_and_after_the_move(thumbs, read)

    assert before
    assert after == before
