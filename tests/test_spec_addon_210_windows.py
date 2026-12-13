"""SPEC-ADDON-210, build: a video's frame-text vectors are windows of the lines new on
screen. Item 1 (build), §2 (embedding failure), I1-I4.

The rebuild-only task (a stored read with ``frame_ocr_indexed`` false) is the path most
tests take, with an engine that raises on any call; one test takes a fresh read.
"""

from __future__ import annotations

import random

import pytest

from app.models import VideoFrameText  # noqa: F401 - registers the table
from tests.frame_box_doubles import DirectEngine
from tests.frame_window_model import (
    ID,
    Embedder,
    Segment,
    Window,
    parse_id,
    vector_for,
    windows,
)
from tests.ocr_fixtures import (
    build_search_db,
    pillow_real,  # noqa: F401  - the usefixtures marker resolves it
    seed_indexed_file,
)
from tests.test_frame_page_ocr_readers import media  # noqa: F401 - fixture
from tests.test_spec_addon_133_frame_ocr_reread import wire_reader
from tests.test_spec_addon_133_frame_ocr_reread_text import _seed as seed_earlier_read
from tests.test_spec_addon_133_frame_ocr_reread_text import scene  # noqa: F401 - fixture

pytestmark = pytest.mark.usefixtures("pillow_real")

FILE = "vid1"
DIM = 4
OLD = ("old one", "old two")


@pytest.fixture()
def db(tmp_path, monkeypatch):
    return build_search_db(tmp_path, monkeypatch)


@pytest.fixture()
def reader(db, monkeypatch):
    module, source = wire_reader(db, monkeypatch)
    embedder = Embedder(DIM)
    monkeypatch.setattr(module, "embed_passages", embedder)
    return module, source, embedder


def _seed(db, path, segments: list[Segment], *, old: bool = True) -> None:
    seed_indexed_file(
        db, FILE, "video/mp4", path, file_type="video",
        frame_ocr_read=True, frame_ocr_indexed=False,
    )
    for seg in segments:
        db.execute(
            "INSERT INTO video_frame_texts(file_id, chunk_index, start_time, end_time, text) "
            "VALUES (:f, :c, :s, :e, :t)",
            f=FILE, c=seg.chunk, s=seg.start, e=seg.end, t=seg.text,
        )
    if old:
        for i, line in enumerate(OLD):
            emb = f"txt_{FILE}_{i}"
            db.execute(
                "INSERT INTO embeddings(id, file_id, embedding_type, vector_table, "
                "content_preview, chunk_index, timestamp_start, timestamp_end, created_at) "
                "VALUES (:i, :f, 'text_content', 'vec_text', :p, :c, :s, :e, CURRENT_TIMESTAMP)",
                i=emb, f=FILE, p=line, c=i, s=float(i), e=float(i) + 1.0,
            )
            db.execute(
                "INSERT INTO vec_text(embedding_id, embedding_type, vector) "
                "VALUES (:i, 'frame_text', :v)",
                i=emb, v=vector_for(line, DIM).tobytes(),
            )


def _embeddings(db) -> list[tuple]:
    """(id, chunk_index, start, end, preview, page, vector_table), in window order."""
    rows = db.rows(
        "SELECT id, chunk_index, timestamp_start, timestamp_end, content_preview, page, "
        "vector_table FROM embeddings WHERE file_id = :f AND embedding_type = 'text_content'",
        f=FILE,
    )
    def order(row):
        return (parse_id(row[0])[2], row[0]) if ID.match(row[0]) else (-1, row[0])

    return sorted((tuple(r) for r in rows), key=order)


def _fts(db) -> list[tuple[int, str]]:
    return [(r[0], r[2]) for r in db.ocr_fts(FILE)]


def _vec_rows(db) -> dict[str, tuple[str, bytes]]:
    return {
        r[0]: (r[1], bytes(r[2])) for r in db.rows(
            "SELECT embedding_id, embedding_type, vector FROM vec_text "
            "WHERE embedding_id LIKE :p", p=f"txt_{FILE}_%",
        )
    }


def _frames(db) -> list[tuple]:
    return db.rows(
        "SELECT chunk_index, start_time, end_time, text FROM video_frame_texts "
        "WHERE file_id = :f ORDER BY chunk_index", f=FILE,
    )


def _assert_windows(db, embedder: Embedder, expected: list[Window]) -> None:
    assert embedder.texts == [w.text for w in expected]
    rows = _embeddings(db)
    assert [(r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows] == [
        (w.chunk, w.start, w.end, w.text[:200], None, "vec_text") for w in expected
    ]
    ids = [r[0] for r in rows]
    assert len(set(ids)) == len(ids)
    for ordinal, (emb, w) in enumerate(zip(ids, expected)):
        assert parse_id(emb) == (FILE, w.chunk, ordinal)
    vecs = _vec_rows(db)
    assert set(vecs) == set(ids)
    for emb, w in zip(ids, expected):
        assert vecs[emb] == ("frame_text", vector_for(w.text, DIM).tobytes())


def _rebuild(db, reader, media, segments, **kw):  # noqa: F811
    module, source, embedder = reader
    _seed(db, media["landscape"], segments, **kw)
    module.index_frame_ocr(FILE)
    assert source.engine.calls == 0
    return embedder


# ---------------------------------------------------------------------------
# Item 1 steps 1-4, I1, I3, I4: the normal flow
# ---------------------------------------------------------------------------


def test_spec_addon_210_i1_a_rebuild_writes_one_embedding_per_window_of_new_lines(
    db, reader, media,  # noqa: F811
):
    segments = [
        Segment(0, 0.0, 5.0, "CHAT\nhello"),
        Segment(1, 5.0, 10.0, "CHAT\nworld"),
        Segment(2, 10.0, 15.0, "CHAT\nworld"),
        Segment(3, 70.0, 75.0, "fresh"),
    ]

    embedder = _rebuild(db, reader, media, segments)

    _assert_windows(db, embedder, [
        Window("CHAT\nhello\nworld", 0.0, 10.0, 0),
        Window("fresh", 70.0, 75.0, 3),
    ])
    assert len(embedder.calls) == 1


def test_spec_addon_210_i3_i4_a_rebuild_keeps_the_stored_read_and_fts_and_sets_the_vector_rule(
    db, reader, media,  # noqa: F811
):
    segments = [
        Segment(0, 0.0, 5.0, "CHAT\nhello"),
        Segment(1, 5.0, 10.0, "CHAT\nworld"),
    ]
    module, _source, embedder = reader
    _seed(db, media["landscape"], segments)
    frames = _frames(db)

    module.index_frame_ocr(FILE)

    assert _frames(db) == frames
    assert _fts(db) == [(s.chunk, s.text) for s in segments]
    assert db.flag(FILE, "frame_text_vector_rule") == 2
    assert bool(db.flag(FILE, "frame_ocr_indexed")) is True
    assert bool(db.flag(FILE, "frame_ocr_read")) is True
    assert embedder.texts == ["CHAT\nhello\nworld"]


def test_spec_addon_210_i1_the_old_per_chunk_rows_are_replaced(db, reader, media):  # noqa: F811
    embedder = _rebuild(db, reader, media, [Segment(0, 0.0, 5.0, "only line")])

    ids = [r[0] for r in _embeddings(db)]
    assert len(ids) == 1
    assert not {f"txt_{FILE}_0", f"txt_{FILE}_1"} & set(ids)
    assert parse_id(ids[0]) == (FILE, 0, 0)
    assert set(_vec_rows(db)) == set(ids)
    assert embedder.texts == ["only line"]
    assert db.flag(FILE, "frame_text_vector_rule") == 2


# ---------------------------------------------------------------------------
# Item 1 step 2: the 60 s and 1,000-character limits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("second_start", "expected"),
    [
        pytest.param(59.999, [Window("first\nsecond", 0.0, 60.999, 0)], id="under-sixty"),
        pytest.param(60.0, [
            Window("first", 0.0, 1.0, 0), Window("second", 60.0, 61.0, 1),
        ], id="exactly-sixty-opens-a-new-window"),
    ],
)
def test_spec_addon_210_i1_a_window_takes_a_segment_starting_under_60_s_after_it(
    second_start, expected, db, reader, media,  # noqa: F811
):
    segments = [
        Segment(0, 0.0, 1.0, "first"),
        Segment(1, second_start, second_start + 1.0, "second"),
    ]

    embedder = _rebuild(db, reader, media, segments)

    _assert_windows(db, embedder, expected)


@pytest.mark.parametrize("total", [1000, 1001])
def test_spec_addon_210_i1_a_window_holds_at_most_1000_characters(
    total, db, reader, media,  # noqa: F811
):
    first = "a" * 500
    second = "b" * (total - 501)
    segments = [Segment(0, 0.0, 1.0, first), Segment(1, 1.0, 2.0, second)]

    embedder = _rebuild(db, reader, media, segments)

    if total == 1000:
        expected = [Window(first + "\n" + second, 0.0, 2.0, 0)]
    else:
        expected = [Window(first, 0.0, 1.0, 0), Window(second, 1.0, 2.0, 1)]
    _assert_windows(db, embedder, expected)
    assert all(len(t) <= 1000 for t in embedder.texts)


@pytest.mark.parametrize(
    ("length", "cuts"),
    [
        pytest.param(1000, [1000], id="one-piece"),
        pytest.param(1001, [1000, 1], id="two-pieces"),
        pytest.param(2500, [1000, 1000, 500], id="three-pieces"),
    ],
)
def test_spec_addon_210_i2_a_long_line_is_cut_into_1000_character_pieces_in_consecutive_windows(
    length, cuts, db, reader, media,  # noqa: F811
):
    line = ("0123456789" * 300)[:length]
    segments = [Segment(0, 0.0, 4.0, line + "\ntail")]

    embedder = _rebuild(db, reader, media, segments)

    parts, at = [], 0
    for n in cuts:
        parts.append(line[at:at + n])
        at += n
    expected = [Window(p, 0.0, 4.0, 0) for p in parts[:-1]]
    last = parts[-1]
    expected.append(
        Window(last + "\ntail", 0.0, 4.0, 0) if len(last) + 5 <= 1000
        else Window(last, 0.0, 4.0, 0)
    )
    if len(last) + 5 > 1000:
        expected.append(Window("tail", 0.0, 4.0, 0))
    _assert_windows(db, embedder, expected)


# ---------------------------------------------------------------------------
# Definitions: new lines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gap", "second"),
    [
        pytest.param(60.0, "two", id="repeated-at-sixty"),
        pytest.param(60.001, "CHANNEL\ntwo", id="new-after-sixty"),
    ],
)
def test_spec_addon_210_i2_a_line_shown_within_60_s_is_not_embedded_again(
    gap, second, db, reader, media,  # noqa: F811
):
    segments = [
        Segment(0, 0.0, 10.0, "CHANNEL\none"),
        Segment(1, 10.0 + gap, 20.0 + gap, "CHANNEL\ntwo"),
    ]

    embedder = _rebuild(db, reader, media, segments)

    _assert_windows(db, embedder, [
        Window("CHANNEL\none", 0.0, 10.0, 0),
        Window(second, 10.0 + gap, 20.0 + gap, 1),
    ])


def test_spec_addon_210_i2_blank_parts_and_a_part_repeated_inside_a_segment_are_dropped(
    db, reader, media,  # noqa: F811
):
    segments = [Segment(0, 0.0, 3.0, "  A  \n\nB\nA\n   ")]

    embedder = _rebuild(db, reader, media, segments)

    _assert_windows(db, embedder, [Window("A\nB", 0.0, 3.0, 0)])


def test_spec_addon_210_i1_a_segment_with_no_new_lines_does_not_extend_the_window(
    db, reader, media,  # noqa: F811
):
    segments = [
        Segment(0, 0.0, 5.0, "SAME"),
        Segment(1, 5.0, 30.0, "SAME"),
    ]

    embedder = _rebuild(db, reader, media, segments)

    _assert_windows(db, embedder, [Window("SAME", 0.0, 5.0, 0)])


def test_spec_addon_210_i1_a_segment_of_several_chunks_is_read_merged_and_starts_at_its_first_chunk(
    db, reader, media,  # noqa: F811
):
    segments = [
        Segment(0, 0.0, 10.0, "L0"),
        Segment(1, 70.0, 80.0, "M1\nM2"),
        Segment(2, 70.0, 80.0, "M3"),
    ]

    embedder = _rebuild(db, reader, media, segments)

    _assert_windows(db, embedder, [
        Window("L0", 0.0, 10.0, 0),
        Window("M1\nM2\nM3", 70.0, 80.0, 1),
    ])


def test_spec_addon_210_i1_a_video_whose_stored_text_has_no_line_gets_no_embedding(
    db, reader, media,  # noqa: F811
):
    embedder = _rebuild(db, reader, media, [Segment(0, 0.0, 5.0, "  \n \t ")])

    assert _embeddings(db) == []
    assert _vec_rows(db) == {}
    assert embedder.texts == []
    assert bool(db.flag(FILE, "frame_ocr_indexed")) is True
    assert db.flag(FILE, "frame_text_vector_rule") == 2


def test_spec_addon_210_i1_i2_a_long_mixed_video_gets_exactly_the_windows_the_rule_defines(
    db, reader, media,  # noqa: F811
):
    rng = random.Random(210)
    vocabulary = [f"line {i}" for i in range(12)] + ["PANEL", "MENU"]
    segments, t = [], 0.0
    for chunk in range(60):
        lines = rng.sample(vocabulary, rng.randint(1, 4))
        if rng.random() < 0.1:
            lines.append(chr(65 + chunk % 26) * rng.choice([400, 999, 1000, 1500]))
        end = t + rng.choice([0.5, 2.0, 5.0])
        segments.append(Segment(chunk, t, end, "\n".join(lines)))
        t = end + rng.choice([0.0, 3.0, 20.0, 61.0])

    embedder = _rebuild(db, reader, media, segments)

    expected = windows(segments)
    assert len(expected) > 5
    _assert_windows(db, embedder, expected)
    for w in expected:
        assert len(w.text) <= 1000


# ---------------------------------------------------------------------------
# §2: embedding fails during a build
# ---------------------------------------------------------------------------


def test_spec_addon_210_failure_an_embedding_failure_during_a_build_writes_nothing(
    db, reader, media,  # noqa: F811
):
    module, _source, embedder = reader
    segments = [Segment(0, 0.0, 5.0, "x"), Segment(1, 5.0, 9.0, "y")]
    _seed(db, media["landscape"], segments)
    before = (_embeddings(db), _vec_rows(db))
    embedder.error = RuntimeError("embedder down")

    module.index_frame_ocr(FILE)

    assert (_embeddings(db), _vec_rows(db)) == before
    assert bool(db.flag(FILE, "frame_ocr_indexed")) is False
    assert db.flag(FILE, "frame_text_vector_rule") is None

    embedder.error = None
    embedder.calls.clear()
    module.index_frame_ocr(FILE)

    _assert_windows(db, embedder, [Window("x\ny", 0.0, 9.0, 0)])
    assert db.flag(FILE, "frame_text_vector_rule") == 2


# ---------------------------------------------------------------------------
# Item 1: a fresh read goes through the same build
# ---------------------------------------------------------------------------


def test_spec_addon_210_i4_a_fresh_read_writes_windows_and_the_vector_rule(
    db, reader, scene, monkeypatch,  # noqa: F811
):
    module, _source, embedder = reader
    monkeypatch.setattr(module, "_get_engine", lambda: DirectEngine())
    path, _fake = scene
    seed_indexed_file(db, FILE, "video/x-matroska", path, file_type="video")

    assert module.index_frame_ocr(FILE) is True

    stored = _frames(db)
    assert [r[3] for r in stored] == ["A#0\ntick#0", "A#0\ntick#1", "A#0\ntick#2"]
    expected = windows([Segment(c, s, e, t) for c, s, e, t in stored])
    assert [w.text for w in expected] == ["A#0\ntick#0\ntick#1\ntick#2"]
    _assert_windows(db, embedder, expected)
    assert db.flag(FILE, "frame_text_vector_rule") == 2
    assert _fts(db) == [(r[0], r[3]) for r in stored]


def test_spec_addon_210_i4_a_reread_replaces_the_earlier_vectors_with_windows(
    db, reader, scene, monkeypatch,  # noqa: F811
):
    module, _source, embedder = reader
    monkeypatch.setattr(module, "_get_engine", lambda: DirectEngine())
    path, _fake = scene
    seed_earlier_read(db, path, earlier=True)

    module.index_frame_ocr(FILE)

    stored = _frames(db)
    assert [r[3] for r in stored] == ["A#0\ntick#0", "A#0\ntick#1", "A#0\ntick#2"]
    expected = windows([Segment(c, s, e, t) for c, s, e, t in stored])
    _assert_windows(db, embedder, expected)
    assert db.flag(FILE, "frame_text_vector_rule") == 2
