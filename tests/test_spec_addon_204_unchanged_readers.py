"""SPEC-ADDON-204 item 4 and I10: the ``vec_clip`` readers outside the two scene KNNs
return the same rows and distances in the keyed state as in the unkeyed state.

Each reader runs on a keyed table, then on the same rows with the key removed. The
rows span three drives and NULL row drives, with more rows of each kind than any
``k`` asked for, so a reader that started constraining by drive would differ.
"""

from __future__ import annotations

import dataclasses

import pytest

from app import search as search_mod
from app.config import SearchConfig
from tests.clip_drive_db import (
    HOME,
    NULL,
    OTHER,
    THIRD,
    Frames,
    is_keyed,
    unkey,
)
from tests.search_endpoint_db import api, patch_everywhere  # noqa: F401
from tests.vec_partition_db import (  # noqa: F401
    at_distance,
    search_index,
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


@pytest.fixture()
def seeded(search_index, monkeypatch):  # noqa: F811
    """``vec_clip`` as ``init_search_db`` created it, holding scene frames and thumbnails of three drives;
    a fifth of each drive's rows carry a NULL row drive, and one HOME row a stale
    OTHER row drive."""
    _use_search_config(monkeypatch, **PERMISSIVE)
    f = Frames(search_index)
    dim = f.dim
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: unit(dim, 0))

    import app.main  # noqa: F401  (so the stand-in reaches the route's module)

    async def _hydrate(ids):
        return {fid: {"id": fid} for fid in ids}

    patch_everywhere(monkeypatch, "hydrate_files", _hydrate)
    f.frame("src", None, None, etype="clip_thumbnail", emb_id="e_src",
            vector=unit(dim, 0))
    n = 0
    for drive in (HOME, OTHER, THIRD):
        for i in range(40):
            n += 1
            row_drive = NULL if i % 5 == 0 else None
            kwargs = {} if row_drive is None else {"row_drive": row_drive}
            f.frame(f"{drive}_pic{i}", None, None, etype="clip_thumbnail", drive=drive,
                    vector=at_distance(dim, 0.2 + 0.01 * (n % 50), n), **kwargs)
            f.frame(f"{drive}_vid{i // 4}", float(i), None, drive=drive,
                    vector=at_distance(dim, 0.15 + 0.01 * (n % 50), 400 + n), **kwargs)
    f.frame("stale_pic", None, None, etype="clip_thumbnail", drive=HOME, row_drive=OTHER,
            vector=at_distance(dim, 0.21, 900))
    f.commit()
    return search_index


def _both_states(index, read):
    keyed = read()
    unkey(index)
    unkeyed = read()
    return keyed, unkeyed


def _matches(ms):
    return sorted((m.embedding_id, round(m.score, 6)) for m in ms)


def test_spec_addon_204_i10_the_thumbnail_only_clip_path_is_the_same_in_both_states(seeded):
    assert is_keyed(seeded), seeded.create_sql("vec_clip")
    def read():
        return _matches(search_mod._vector_search_clip(
            unit(seeded.dim("vec_clip"), 0), 20, mode="precision",
            include_scene_clip=False, drive=HOME,
        ))

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed


def test_spec_addon_204_i10_the_scoped_clip_path_is_the_same_in_both_states(seeded):
    assert is_keyed(seeded), seeded.create_sql("vec_clip")
    constraint = [f"{HOME}_vid0", f"{HOME}_pic0", f"{HOME}_pic1", f"{OTHER}_vid1"]

    def read():
        return _matches(search_mod._vector_search_clip(
            unit(seeded.dim("vec_clip"), 0), 20, mode="precision",
            include_scene_clip=True, drive=HOME, file_id_constraint=constraint,
        ))

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed


def test_spec_addon_204_i10_similar_files_are_the_same_in_both_states(seeded):
    assert is_keyed(seeded), seeded.create_sql("vec_clip")
    def read():
        return [
            (r["file_id"], round(r["score"], 6))
            for r in search_mod._find_similar_by_embedding("src", "clip_thumbnail", 6, HOME)
        ]

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed


def test_spec_addon_204_i10_tag_knn_neighbours_are_the_same_in_both_states(seeded):
    assert is_keyed(seeded), seeded.create_sql("vec_clip")
    from app.workers import tag_knn

    def read():
        return tag_knn._query_nearest_file_ids(
            unit(seeded.dim("vec_clip"), 0), "src", 15, HOME,
        )

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed


def test_spec_addon_204_i10_reads_by_id_are_the_same_in_both_states(seeded):
    assert is_keyed(seeded), seeded.create_sql("vec_clip")
    from app.vec_partition import read_vectors

    wanted = [f"e{n:05d}" for n in range(2, 61)] + ["e_src", "missing"]

    def read():
        with seeded.engine.connect() as conn:
            return {k: bytes(v) for k, v in dict(read_vectors(conn, "vec_clip", wanted)).items()}

    keyed, unkeyed = _both_states(seeded, read)

    assert len(keyed) == 60
    assert keyed == unkeyed


def test_spec_addon_204_i10_search_images_is_the_same_in_both_states(seeded, api):  # noqa: F811
    assert is_keyed(seeded), seeded.create_sql("vec_clip")
    def read():
        response = api("/search/images", {"q": "cat"}, drive=HOME)
        assert response.status_code == 200, response.text
        return response.json()

    keyed, unkeyed = _both_states(seeded, read)

    assert keyed
    assert keyed == unkeyed
