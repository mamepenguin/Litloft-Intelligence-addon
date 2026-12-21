"""SPEC-ADDON-222, Revises: SPEC-ADDON-049 I6 for search. ``search_images`` and
``find_segments`` called without the new arguments return what they returned before, now
with the query vector coming from the ONNX text tower. The index holds frames placed at exact
scores from the vector the ONNX encoder gives for the query, and the endpoints must rank
them in that order; the real ``embed_text_clip`` runs, and the fake session must have run."""

from __future__ import annotations

import numpy as np
import pytest
from sqlalchemy import text

import app.database as database
from app.models import Embedding, IndexedFile
from tests.clip_frame_db import set_unmoved
from tests.onnx_siglip_doubles import (
    at_score,
    clip_dim,
    configure,
    ready_siglip,
    sig,  # noqa: F401
    text_call,
    world,  # noqa: F401
)
from tests.search_endpoint_db import DRIVE, api, patch_everywhere  # noqa: F401
from tests.vec_partition_db import search_index  # noqa: F401


def _ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()


def _write_frames(index, rows, *, mime, file_type, ext, duration=None):
    """rows: (embedding_id, file_id, embedding_type, timestamp, vector or None)."""
    files = sorted({r[1] for r in rows})
    with database.get_search_db() as s:
        s.add_all(
            [
                IndexedFile(
                    file_id=f, drive=DRIVE, filename=f"{f}.{ext}", file_path=f"/drives/{DRIVE}/{f}.{ext}",
                    file_type=file_type, mime_type=mime, file_size=1, duration=duration, active=True,
                )
                for f in files
            ]
        )
        s.add_all(
            [
                Embedding(id=e, file_id=f, embedding_type=t, vector_table="vec_clip", timestamp_start=ts, content_preview="x")
                for e, f, t, ts, _ in rows
            ]
        )
    vectors = [
        {"i": e, "t": t, "d": DRIVE, "v": np.asarray(v, dtype=np.float32).tobytes()}
        for e, _f, t, _ts, v in rows
        if v is not None
    ]
    with index.engine.begin() as conn:
        conn.execute(
            text("INSERT INTO vec_clip(embedding_id, embedding_type, drive, vector) VALUES (:i, :t, :d, :v)"),
            vectors,
        )


@pytest.fixture()
def hydration(monkeypatch):
    async def _hydrate(ids):
        return {fid: {"id": fid} for fid in ids}

    patch_everywhere(monkeypatch, "hydrate_files", _hydrate)


def test_spec_addon_222_revises_049_i6_search_images_ranks_by_the_onnx_query_vector_as_before(sig, search_index, api, hydration):  # noqa: F811
    w = sig
    configure(w)
    ready_siglip(w)
    path, query = text_call(w, "cat")
    assert path == "onnx"
    assert search_index.dim("vec_clip") == clip_dim()
    q = np.asarray(query, dtype=np.float32)
    scores = {"best": 0.90, "second": 0.80, "third": 0.70}
    _write_frames(
        search_index,
        [(f"e{n}", fid, "clip_thumbnail", None, at_score(q, s, n + 1)) for n, (fid, s) in enumerate(scores.items())],
        mime="image/jpeg",
        file_type="image",
        ext="jpg",
    )

    body = _ok(api("/search/images", {"q": "cat"}))

    assert [r["file_id"] for r in body["results"]] == ["best", "second", "third"]
    assert len(w.ort.body_inputs) >= 1
    assert w.hf.loads == []


def test_spec_addon_222_revises_049_i6_find_segments_builds_the_same_segments_from_the_onnx_query_vector(sig, search_index, api, hydration):  # noqa: F811
    w = sig
    configure(w)
    ready_siglip(w)
    set_unmoved(search_index)
    path, query = text_call(w, "cat")
    assert path == "onnx"
    q = np.asarray(query, dtype=np.float32)
    frames = [(10.0, 0.93), (25.0, 0.20), (40.0, 0.95), (85.0, 0.90), (130.0, None), (176.0, 0.97)]
    rows = [
        (f"a{n}", "A", "clip", t, None if s is None else at_score(q, s, n + 1))
        for n, (t, s) in enumerate(frames)
    ]
    rows += [(f"p{i}", f"pad{i}", "clip", 5.0, at_score(q, 0.1, 40 + i)) for i in range(28)]
    _write_frames(search_index, rows, mime="video/mp4", file_type="video", ext="mp4", duration=100.0)

    body = _ok(api("/search/scene-segments", {"q": "cat"}))

    assert body == {
        "query": "cat",
        "segments": [
            {"file_id": "A", "filename": "A.mp4", "start": 176.0, "end": 206.0, "peak": 176.0, "score": pytest.approx(0.97, abs=1e-4)},
            {"file_id": "A", "filename": "A.mp4", "start": 10.0, "end": 100.0, "peak": 40.0, "score": pytest.approx(0.95, abs=1e-4)},
        ],
        "partial": False,
    }
    assert len(w.ort.body_inputs) >= 1
    assert w.hf.loads == []
