"""SPEC-ADDON-208, summary and item 7: ``/search`` with Scene search on and
``/search/scene-segments`` for the same query and drive, overlapping as the search
page sends them, read the frame partition once and each answer as it does alone.
"""

from __future__ import annotations

import dataclasses

import pytest

import app.workers.embedder  # noqa: F401  (so the stand-in reaches every importer)
from app import search as search_mod
from app.config import SearchConfig
from tests.clip_drive_db import HOME, OTHER
from tests.clip_frame_db import Library, at_score, int8_distance, set_moved
from tests.frame_knn_gate import Call, FrameGate, arrive
from tests.search_endpoint_db import (  # noqa: F401
    api,
    patch_everywhere,
    search_index,
)
from tests.vec_partition_db import unit

PATH = "/search/scene-segments"

PERMISSIVE = dict(
    score_gap_threshold=0.0,
    min_score_clip_thumbnail=-1.0,
    min_score_clip=-1.0,
    score_cutoff_margin=10.0,
)


@pytest.fixture()
def lib(search_index, monkeypatch):  # noqa: F811
    set_moved(search_index)
    f = Library(search_index)
    text_dim = search_index.dim("vec_text")
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(f.dim, 0))
    patch_everywhere(monkeypatch, "embed_query", lambda *_a, **_k: unit(text_dim, 0))
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(**PERMISSIVE)),
    )
    return f


@pytest.fixture()
def gate(search_index):  # noqa: F811
    g = FrameGate(search_index.engine)
    try:
        yield g
    finally:
        g.close()


def _plain(result) -> tuple:
    row = result if isinstance(result, dict) else (
        result.model_dump() if hasattr(result, "model_dump") else vars(result)
    )
    return row["file_id"], row.get("score")


def _segments(api):  # noqa: F811
    response = api(PATH, {"q": "cat"}, drive=HOME)
    assert response.status_code == 200, response.text
    return response.json()


def _scene_search():
    return [_plain(r) for r in search_mod.search("cat", drive=HOME, include_scene_clip=True).results]


def _seed(lib):
    """The drive's 60 nearest frames belong to inactive files, so a KNN at
    ``/search``'s 50 leaves scene-segments nothing, and a KNN at 4096 hands
    ``/search`` more than its 50. Nearer frames sit on another drive."""
    q = unit(lib.dim, 0)
    vectors = [at_score(lib.dim, 0.95 - 0.008 * i, 10 + i) for i in range(90)]
    distances = [int8_distance(q, v) for v in vectors]
    assert len(set(distances)) == len(distances), "the layout ties on int8 distance"
    for i, v in enumerate(vectors):
        lib.frame(f"vid{i:03d}", 10.0, v, active=i >= 60)
    lib.thumb("pic", at_score(lib.dim, 0.995, 900))
    for i in range(20):
        lib.frame(f"far{i:02d}", 10.0, at_score(lib.dim, 0.99, 500 + i), drive=OTHER)
    lib.commit()


@pytest.mark.parametrize("first", ["scene-segments-first", "search-first"])
def test_spec_addon_208_overlapping_search_and_scene_segments_read_the_frames_once_and_answer_as_alone(
    api, lib, gate, first,  # noqa: F811
):
    _seed(lib)
    alone_segments = _segments(api)
    assert gate.count == 1
    alone_search = _scene_search()
    assert gate.count == 2
    assert alone_segments["segments"]
    assert alone_search

    before = gate.count
    gate.hold(before + 1)
    calls = {
        "scene-segments": Call(lambda: _segments(api)),
        "search": Call(_scene_search),
    }
    runner_name = first.removesuffix("-first")
    waiter_name = "search" if runner_name == "scene-segments" else "scene-segments"
    calls[runner_name].start()
    gate.entered(before + 1)
    waiter = calls[waiter_name]
    arrive(waiter, lambda: gate.count)
    assert waiter.is_alive(), f"{waiter_name} returned while the other request's KNN ran"
    assert gate.count == before + 1, f"{waiter_name} ran its own frame KNN"
    gate.release(before + 1)

    assert calls["scene-segments"].outcome() == alone_segments
    assert calls["search"].outcome() == alone_search
    assert gate.count == before + 1
