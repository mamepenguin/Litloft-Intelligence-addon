"""SPEC-ADDON-212 items 6-8, I5, I6, I9 and the revised SPEC-ADDON-022 I3 / I9: every
writer of a text row stores its file drive in the keyed state, a cross-drive move
carries the rows to the new drive, and the repair keys rows an older build left
without one.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import sqlite3
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

import app.config as config
import app.database as database
from app import search as search_mod
from app.config import SearchConfig
from app.models import TranscriptChunk, VideoVisualRun, VideoVisualScene
from app.workers import metadata as metadata_worker
from app.workers import whisper as whisper_worker
from app.workers.transcription import ProviderCapabilities
from app.workers.transcription.base import TranscriptionSegment, WordToken
from tests.search_endpoint_db import patch_everywhere, search_index  # noqa: F401
from tests.ocr_fixtures import pillow_real  # noqa: F401
from tests.youtube_frame_doubles import needs_ffmpeg, youtube  # noqa: F401
from tests.text_drive_db import (
    HOME,
    NULL,
    OTHER,
    THIRD,
    VIDEO,
    Texts,
    hand_key,
    is_keyed,
    rows,
    unkey,
)
from tests.vec_partition_db import at_distance, random_vector, unit


def _repair():
    from app.indexer import repair_unkeyed_vec_rows

    return repair_unkeyed_vec_rows()


# ---------------------------------------------------------------------------
# Item 6 / I5: every writer
# ---------------------------------------------------------------------------


@pytest.fixture()
def embedders(monkeypatch, search_index):  # noqa: F811
    text_dim = search_index.dim("vec_text")

    def _text(arg, *args, **kwargs):
        if isinstance(arg, str):
            return unit(text_dim, 1)
        return [unit(text_dim, i + 1) for i, _ in enumerate(arg)]

    import app.workers.embedder as embedder

    for name in ("embed_passages", "embed_query", "embed_texts"):
        monkeypatch.setattr(embedder, name, _text)
    monkeypatch.setattr(metadata_worker, "embed_passages", _text)
    monkeypatch.setattr(whisper_worker, "embed_passages", _text)
    monkeypatch.setattr(config, "validate_file_path", lambda _path: True)
    return search_index


def _provider(segments):
    provider = MagicMock()
    provider.name = "whisper_local"
    provider.capabilities = ProviderCapabilities(
        sends_audio_offhost=False,
        supports_diarization=False,
        supports_hotwords=False,
        supports_word_timestamps=True,
    )
    provider.transcribe = AsyncMock(return_value=segments)
    return provider


def _write_text_content(index, tmp_path, file_id, drive):
    doc = tmp_path / f"{file_id}.txt"
    doc.write_text("fermenting koji at home, step by step.\n" * 20, encoding="utf-8")
    index.add_file(file_id, drive=drive, mime_type="text/plain", file_path=str(doc))
    assert metadata_worker.index_text_content(file_id) is True


def _write_metadata(index, tmp_path, file_id, drive):
    index.add_file(file_id, drive=drive, mime_type="video/mp4")
    metadata_worker.index_metadata_batch([file_id])


def _write_tfidf(index, tmp_path, file_id, drive):
    import app.tfidf as tfidf_mod

    with patch.object(
        tfidf_mod, "extract_top_keywords",
        lambda text_arg, filename, *, drive, k=30: ["カレー", "玉ねぎ"],
    ):
        index.add_file(file_id, drive=drive, mime_type="video/mp4")
        whisper_worker._index_tfidf_keywords(file_id, ["今日はカレーを作ります。" * 3])


def _write_transcript(index, tmp_path, file_id, drive):
    index.add_file(file_id, drive=drive, mime_type="video/mp4",
                   file_path=f"/drives/{drive}/{file_id}.mp4")
    words = "we deployed it on the cluster and it worked fine".split()
    segments = [
        TranscriptionSegment(
            text=" ".join(words), start=0.0, end=float(len(words)), language="en",
            words=[
                WordToken(text=w, start=float(i), end=float(i) + 0.9)
                for i, w in enumerate(words)
            ],
        )
    ]
    with (
        patch.object(whisper_worker, "get_provider", return_value=_provider(segments)),
        patch.object(whisper_worker, "validate_file_path", return_value=True),
        patch("app.policy_client.is_feature_enabled", new=AsyncMock(return_value=True)),
    ):
        asyncio.run(whisper_worker.index_whisper(file_id))


def _write_loft_vtt(index, tmp_path, file_id, drive):
    folder = tmp_path / f"dir_{file_id}"
    folder.mkdir()
    loft = folder / "Talk.loft"
    loft.write_text("{}", encoding="utf-8")
    (folder / "Talk.vtt").write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nthe transcript of the talk\n",
        encoding="utf-8",
    )
    index.add_file(file_id, drive=drive, mime_type=whisper_worker.LOFT_MIME, file_path=str(loft))
    with (
        patch.object(whisper_worker, "validate_file_path", return_value=True),
        patch("app.policy_client.is_feature_enabled", new=AsyncMock(return_value=True)),
    ):
        asyncio.run(whisper_worker.index_whisper(file_id))


def _write_refine(index, tmp_path, file_id, drive):
    from app.workers import refine

    index.add_file(file_id, drive=drive, mime_type="video/mp4")
    with database.get_search_db() as s:
        chunks = [
            TranscriptChunk(
                file_id=file_id, chunk_index=i, text=body, language="en",
                timestamp_start=4.0 * i, timestamp_end=4.0 * (i + 1),
            )
            for i, body in enumerate(["We deployed it on Kubernetes.", "It worked fine."])
        ]
        s.add_all(chunks)
        s.flush()
        chunk_ids = [c.id for c in chunks]
    asyncio.run(refine.recompute_chunk_embeddings(chunk_ids))


def _write_vision(index, tmp_path, file_id, drive):
    from app.workers import vision

    index.add_file(file_id, drive=drive, mime_type="image/jpeg")
    vision._embed_and_store(file_id, "A black cat sleeping on a sofa")


def _write_video_visual(index, tmp_path, file_id, drive):
    from app.workers import video_visual

    index.add_file(file_id, drive=drive, mime_type="video/mp4", duration=600.0)
    with database.get_search_db() as s:
        s.add(VideoVisualRun(
            id=f"vvr_{file_id}", file_id=file_id, status="running", is_active=False,
            requested_by="manual", priority=100, vision_model="llava:13b",
            pipeline_version=2, candidate_fingerprint="fp", selected_count=1,
        ))
        scene = VideoVisualScene(
            run_id=f"vvr_{file_id}", ordering=0, clip_embedding_id="c0", start_time=5.0,
            status="pending",
        )
        s.add(scene)
        s.flush()
        scene_id = scene.id
    video_visual._embed_scene(file_id, scene_id, "Chicken marinade added", "", 5.0, None)


WRITERS = [
    pytest.param(_write_text_content, "text_content", id="store_embedding-text_content"),
    pytest.param(_write_metadata, "metadata", id="store_embedding-metadata"),
    pytest.param(_write_tfidf, "tfidf_keywords", id="whisper-tfidf_keywords"),
    pytest.param(_write_transcript, "whisper", id="whisper-transcript"),
    pytest.param(_write_loft_vtt, "whisper", id="whisper-loft_vtt"),
    pytest.param(_write_refine, "whisper", id="refine"),
    pytest.param(_write_vision, None, id="vision"),
    pytest.param(_write_video_visual, None, id="video_visual"),
]


def _text_rows_of(index, file_id) -> dict[str, str]:
    """embedding_id -> embedding type, for the file's ``vec_text`` embeddings."""
    return {e: t for e, t, table in index.embeddings(file_id) if table == "vec_text"}


@pytest.mark.parametrize("write, etype", WRITERS)
def test_spec_addon_212_i5_a_writer_stores_the_file_drive_keyed_and_todays_row_unkeyed(
    embedders, tmp_path, write, etype,
):
    hand_key(embedders)
    write(embedders, tmp_path, "keyed_file", OTHER)

    mine = _text_rows_of(embedders, "keyed_file")
    assert mine, "the writer wrote no vec_text embedding"
    if etype is not None:
        assert etype in mine.values()
    got = rows(embedders)
    for emb_id, emb_type in mine.items():
        assert emb_id in got, f"{emb_id} has no vec_text row"
        partition, drive, _ = got[emb_id]
        assert partition == emb_type, (emb_id, partition, emb_type)
        assert drive == OTHER, (emb_id, drive)

    unkey(embedders)
    write(embedders, tmp_path, "unkeyed_file", THIRD)

    embedders.assert_partition_matches_type("unkeyed_file")


@pytest.fixture(scope="module")
def gradient(tmp_path_factory):
    from tests.test_spec_addon_111_frame_scan_task import _encode

    return _encode(tmp_path_factory.mktemp("text-drive-frame-text") / "switches.mp4")


@pytest.fixture()
def world(search_index, youtube, monkeypatch, tmp_path, make_settings):  # noqa: F811
    from tests.loft_media_world import LoftWorld

    return LoftWorld(search_index, youtube, monkeypatch, tmp_path, make_settings)


@needs_ffmpeg
@pytest.mark.usefixtures("pillow_real")
def test_spec_addon_212_i5_the_frame_text_builder_writes_frame_text_rows_in_the_files_drive(
    world, gradient,
):
    from app.workers import frame_ocr

    hand_key(world.index)
    world.configure(frame_ocr="on_index")
    world.add_native("native000001", gradient, frame_scan_indexed=True,
                     frame_ocr_read=False, frame_ocr_indexed=False)

    assert frame_ocr.index_frame_ocr("native000001") is True

    ids = {
        e for e, t, table in world.index.embeddings("native000001")
        if table == "vec_text" and t == "text_content"
    }
    assert ids, "the read wrote no text_content vector"
    got = rows(world.index)
    assert {got[i][:2] for i in ids} == {("frame_text", _file_drive(world.index, "native000001"))}


# ---------------------------------------------------------------------------
# Item 8 / I9 / revised SPEC-ADDON-022 I9: the repair keys NULL-drive rows
# ---------------------------------------------------------------------------


def test_spec_addon_212_item_8_the_repair_keys_null_drive_and_null_type_rows_in_one_info_line(
    search_index, caplog,  # noqa: F811
):
    hand_key(search_index)
    t = Texts(search_index)
    seed = iter(range(1, 1000))

    def vec():
        return random_vector(t.dim, next(seed))

    null_drive = t.row("dh", "text_content", vec(), drive=HOME, row_drive=NULL)
    null_drive_other = t.row("vo", "whisper", vec(), mime=VIDEO, drive=OTHER, row_drive=NULL)
    null_drive_frame = t.row("vo", "text_content", vec(), mime=VIDEO, drive=OTHER,
                             row_drive=NULL)
    no_file = t.row(None, "metadata", vec(), row_drive=NULL)
    keyed_ok = t.row("vo", "metadata", vec(), mime=VIDEO, drive=OTHER)
    t.commit()
    null_type = "late_untyped"
    late = vec()
    search_index.add_embedding(null_type, "dh", "metadata", "vec_text")
    search_index.sql(
        "INSERT INTO vec_text(embedding_id, drive, vector) VALUES (:i, :d, :v)",
        i=null_type, d=HOME, v=late.tobytes(),
    )
    before = rows(search_index)

    caplog.set_level(logging.INFO)
    _repair()

    got = rows(search_index)
    assert got[null_drive] == ("text_content", HOME, before[null_drive][2])
    assert got[null_drive_other] == ("whisper", OTHER, before[null_drive_other][2])
    assert got[null_drive_frame] == ("frame_text", OTHER, before[null_drive_frame][2])
    assert got[null_type] == ("metadata", HOME, late.tobytes())
    assert got[no_file] == before[no_file]
    assert got[keyed_ok] == before[keyed_ok]
    assert set(got) == set(before)
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 1, infos
    assert re.search(r"(?<![\d.])4(?![\d.])", infos[0]), infos

    probe = random_vector(t.dim, 1)
    with search_index.engine.connect() as conn:
        found = [
            r[0] for r in conn.execute(
                text(
                    "SELECT embedding_id FROM vec_text WHERE vector MATCH :v AND k = 10 "
                    "AND embedding_type = 'text_content' AND drive = :d"
                ),
                {"v": probe.tobytes(), "d": HOME},
            )
        ]
    assert null_drive in found


@pytest.mark.parametrize("stored,etype,mime", [
    ("frame_text", "text_content", None),
    ("text_content", "text_content", VIDEO),
])
def test_spec_addon_212_i9_the_repair_keeps_a_null_drive_rows_stored_partition(
    search_index, stored, etype, mime,  # noqa: F811
):
    hand_key(search_index)
    t = Texts(search_index)
    vec = random_vector(t.dim, 7)
    kw = {} if mime is None else {"mime": mime}
    row = t.row("fp", etype, vec, drive=OTHER, row_drive=NULL, partition=stored, **kw)
    t.commit()
    assert rows(search_index)[row] == (stored, None, vec.tobytes())

    _repair()

    assert rows(search_index)[row] == (stored, OTHER, vec.tobytes())


def test_spec_addon_212_item_8_a_row_with_neither_type_nor_drive_gains_both(
    search_index,  # noqa: F811
):
    hand_key(search_index)
    dim = search_index.dim("vec_text")
    vec = random_vector(dim, 1)
    search_index.add_file("vh", drive=OTHER, mime_type="video/mp4")
    search_index.add_embedding("both_null", "vh", "text_content", "vec_text")
    search_index.put_vector("vec_text", "both_null", vec)

    _repair()

    assert rows(search_index)["both_null"] == ("frame_text", OTHER, vec.tobytes())


def test_spec_addon_212_item_8_a_null_drive_row_without_a_file_is_left_and_logs_nothing(
    search_index, caplog,  # noqa: F811
):
    assert is_keyed(search_index), search_index.create_sql("vec_text")
    t = Texts(search_index)
    lone = t.row(None, "text_content", random_vector(t.dim, 1), row_drive=NULL)
    t.row("dh", "text_content", random_vector(t.dim, 2))
    t.commit()
    before = rows(search_index)
    assert before[lone][1] is None

    caplog.set_level(logging.INFO)
    _repair()

    assert rows(search_index) == before
    assert [r for r in caplog.records if r.levelno == logging.INFO] == []


def test_spec_addon_212_i9_a_repair_that_raises_loses_no_null_drive_row_and_the_next_one_keys_them(
    search_index, monkeypatch,  # noqa: F811
):
    """NULL-drive rows over more than two transactions of the repair; one file's drive
    is a value vec0 cannot take as a partition value, so its re-insert fails."""
    monkeypatch.setattr("app.vec_partition._REPAIR_BATCH", 50)
    hand_key(search_index)
    t = Texts(search_index)
    for i in range(123):
        t.row(f"d{i // 10}", "text_content", random_vector(t.dim, 10_000 + i), row_drive=NULL)
    bad = t.row("bad", "text_content", random_vector(t.dim, 1), row_drive=NULL)
    expected = t.expected()
    t.commit()
    search_index.sql("UPDATE indexed_files SET drive = x'00' WHERE file_id = 'bad'")

    try:
        _repair()
    except Exception:  # noqa: BLE001  raising is allowed; losing a vector is not
        pass

    after = rows(search_index)
    assert set(after) == set(expected)
    assert {i: (p, v) for i, (p, _, v) in after.items()} == {
        i: (p, v) for i, (p, _, v) in expected.items()
    }
    assert after[bad][1] is None
    assert all(d in (None, HOME) for _, d, _ in after.values())

    search_index.sql(f"UPDATE indexed_files SET drive = '{HOME}' WHERE file_id = 'bad'")
    _repair()

    assert rows(search_index) == expected


# ---------------------------------------------------------------------------
# Item 7 / I6: a cross-drive move carries the text rows
# ---------------------------------------------------------------------------


@pytest.fixture()
def litloft(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'litloft.db'}", connect_args={"check_same_thread": False},
    )
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE files (id TEXT PRIMARY KEY, drive TEXT NOT NULL, "
            "file_path TEXT NOT NULL, filename TEXT NOT NULL, title TEXT, "
            "folder_path TEXT, description TEXT, file_size INTEGER, file_type TEXT, "
            "mime_type TEXT, duration REAL, deleted_at TEXT, missing_since TEXT)"
        ))
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    @contextmanager
    def _get_litloft_db():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    monkeypatch.setattr("app.database.get_litloft_db", _get_litloft_db)
    monkeypatch.setattr("app.indexer.get_litloft_db", _get_litloft_db)
    monkeypatch.setattr(
        "app.indexer.resolve_file_path", lambda drive, rel: f"/drives/{drive}/{rel}",
    )

    async def _open(*_args, **_kwargs):
        return True

    monkeypatch.setattr("app.policy_client.is_feature_enabled", _open)

    def place(file_id, drive, *, file_type="video", mime="video/mp4"):
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO files (id, drive, file_path, filename, title, folder_path, "
                "description, file_size, file_type, mime_type, duration) VALUES "
                "(:i, :d, :p, :n, 'T', '', '', 1, :ft, :mt, 60.0)"
            ), {"i": file_id, "d": drive, "p": f"moved/{file_id}.mp4", "n": f"{file_id}.mp4",
                "ft": file_type, "mt": mime})

    return place


def _move(file_ids):
    from app.indexer import IndexManager

    asyncio.run(IndexManager.__new__(IndexManager).handle_files_moved(file_ids))


def _file_drive(index, file_id):
    with index.engine.connect() as conn:
        return conn.execute(
            text("SELECT drive FROM indexed_files WHERE file_id = :f"), {"f": file_id},
        ).scalar()


def _seed_mover(index) -> tuple[set[str], dict]:
    """``mv``, a HOME video, with a transcript, metadata, a frame-text row and one row
    on a stale drive; ``stay`` on HOME is not moved."""
    hand_key(index)
    t = Texts(index)
    dim = t.dim
    mine = {
        t.row("mv", "whisper", at_distance(dim, 0.20, 1), mime=VIDEO),
        t.row("mv", "whisper", at_distance(dim, 0.21, 2), mime=VIDEO),
        t.row("mv", "metadata", at_distance(dim, 0.22, 3), mime=VIDEO),
        t.row("mv", "text_content", at_distance(dim, 0.23, 4), mime=VIDEO),
        t.row("mv", "whisper", at_distance(dim, 0.24, 5), mime=VIDEO, row_drive=THIRD),
    }
    t.row("stay", "whisper", at_distance(dim, 0.25, 6), mime=VIDEO)
    for i in range(30):
        t.row(f"pad{i}", "whisper", at_distance(dim, 1.2, 100 + i), mime=VIDEO)
        t.row(f"opad{i}", "whisper", at_distance(dim, 1.2, 200 + i), mime=VIDEO, drive=OTHER)
    t.commit()
    return mine, rows(index)


def test_spec_addon_212_i6_a_cross_drive_move_carries_every_text_row_to_the_new_drive(
    search_index, litloft, monkeypatch,  # noqa: F811
):
    mine, before = _seed_mover(search_index)
    assert "frame_text" in {before[e][0] for e in mine}
    litloft("mv", OTHER)

    _move(["mv"])

    after = rows(search_index)
    assert _file_drive(search_index, "mv") == OTHER
    for emb in mine:
        assert after[emb] == (before[emb][0], OTHER, before[emb][2]), emb
    assert {k: v for k, v in after.items() if k not in mine} == {
        k: v for k, v in before.items() if k not in mine
    }

    patch_everywhere(
        monkeypatch, "embed_query", lambda *_a, **_k: unit(search_index.dim("vec_text"), 0),
    )
    patch_everywhere(monkeypatch, "embed_text_clip", lambda *_a, **_k: None)
    monkeypatch.setattr(
        search_mod, "settings",
        dataclasses.replace(search_mod.settings, search=SearchConfig(
            score_gap_threshold=0.0, min_score_text=-1.0, score_cutoff_margin=10.0,
        )),
    )

    def ids(drive):
        return {r.file_id for r in search_mod.search("deploy", drive=drive).results}

    assert "mv" in ids(OTHER)
    assert "mv" not in ids(HOME)

    unkey(search_index)
    plain_before = search_index.keyed("vec_text")
    litloft("stay", THIRD)

    _move(["stay"])

    assert _file_drive(search_index, "stay") == THIRD
    assert search_index.keyed("vec_text") == plain_before


def test_spec_addon_212_i6_a_move_that_also_changes_the_file_type_keeps_each_rows_partition(
    search_index, litloft,  # noqa: F811
):
    """The frame-text row stays in ``frame_text`` though the synced file is no longer
    a video, and the other rows keep their partitions."""
    mine, before = _seed_mover(search_index)
    litloft("mv", OTHER, file_type="document", mime="text/plain")

    _move(["mv"])

    after = rows(search_index)
    assert _file_drive(search_index, "mv") == OTHER
    for emb in mine:
        assert after[emb] == (before[emb][0], OTHER, before[emb][2]), emb
    assert "frame_text" in {after[e][0] for e in mine}


class _DenyVecTextInsert:
    def _authorize(self, action, arg1, arg2, dbname, source):
        if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE) and arg1 == "vec_text":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _on_connect(self, dbapi_conn, _record):
        dbapi_conn.set_authorizer(self._authorize)

    def __enter__(self):
        event.listen(Engine, "connect", self._on_connect)
        database._search_engine.dispose()
        return self

    def __exit__(self, *exc):
        event.remove(Engine, "connect", self._on_connect)
        database._search_engine.dispose()


def test_spec_addon_212_i6_a_move_whose_rekey_fails_leaves_the_file_and_its_rows_as_they_were(
    search_index, litloft,  # noqa: F811
):
    _, before = _seed_mover(search_index)
    litloft("mv", OTHER)

    with _DenyVecTextInsert():
        try:
            _move(["mv"])
        except Exception:  # noqa: BLE001  raising is allowed; a half-applied move is not
            pass

    assert _file_drive(search_index, "mv") == HOME
    assert rows(search_index) == before
