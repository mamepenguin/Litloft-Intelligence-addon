"""SPEC-ADDON-207 items 1-5, the failure cases, I1 and I2: the frame table, and the
one-time startup move of the scene frames out of ``vec_clip``.

Every test sets the moved / unmoved state itself: a fresh database is in the moved
state once ``init_search_db`` has run on it (item 3).
"""

from __future__ import annotations

import collections
import logging
import re
import shutil
import sqlite3
import subprocess
import sys
import textwrap

import numpy as np
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

import app.vec_partition as vec_partition
from tests.clip_drive_db import (
    HOME,
    NO_TYPE,
    NULL,
    OTHER,
    THIRD,
    Frames,
    is_keyed,
    rows,
    unkey,
)
from tests.clip_frame_db import (
    FRAME_TABLE,
    MOVED_KEY,
    clip_partition_ids,
    expected_frame_row,
    frame_dim,
    frame_rows,
    has_frame_table,
    homes,
    moved_flag,
    set_unmoved,
)
from tests.vec_partition_db import (  # noqa: F401
    random_vector,
    search_index,
    start,
)

_Usage = collections.namedtuple("_Usage", "total used free")

_FRAME_DDL = re.compile(
    r"embedding_id\s+text\s+primary\s+key.*drive\s+text\s+partition\s+key.*"
    r"vector\s+int8\[(\d+)\]\s+distance_metric\s*=\s*l2.*\+vector16\s+blob",
    re.IGNORECASE | re.DOTALL,
)


def _int_in(message: str, value: int) -> bool:
    return re.search(rf"(?<![\d.]){value}(?![\d.])", message) is not None


class Seeded:
    """What an unmoved database holds, and what the move must make of it."""

    def __init__(self, index):
        self.index = index
        self.frames: dict[str, tuple] = {}      # id -> expected frame-table row
        self.kept: dict[str, tuple] = {}        # id -> (type, drive, vector bytes) in vec_clip
        self.orphans: set[str] = set()
        self.stay_home: set[str] = set()        # frame rows the move leaves homed in vec_clip


def _seed_unmoved(index, *, extra=None) -> Seeded:
    """Every kind of row the move meets, written in the unmoved state."""
    set_unmoved(index)
    out = Seeded(index)
    f = Frames(index)
    dim = f.dim
    seed = iter(range(1, 100_000))

    def vec():
        return random_vector(dim, next(seed))

    def frame(file_id, t, drive, **kw):
        v = vec()
        emb = f.frame(file_id, t, None, drive=drive, vector=v, **kw)
        return emb, v

    for t in (1.0, 2.0, 3.0):
        emb, v = frame("vidA", t, HOME)
        out.frames[emb] = expected_frame_row(HOME, v)
    for t in (4.0, 5.0):
        emb, v = frame("vidB", t, OTHER)
        out.frames[emb] = expected_frame_row(OTHER, v)
    # a frame whose row drive is stale: the move takes the file drive
    emb, v = frame("vidC", 6.0, THIRD, row_drive=HOME)
    out.frames[emb] = expected_frame_row(THIRD, v)
    # a frame whose file has no indexed_files row
    emb, v = frame(None, 7.0, None)
    out.frames[emb] = expected_frame_row(None, v)
    # thumbnails stay, as they are stored
    emb, v = frame("vidA", None, HOME, etype="clip_thumbnail")
    out.kept[emb] = ("clip_thumbnail", HOME, v.tobytes())
    emb, v = frame("picB", None, OTHER, etype="clip_thumbnail")
    out.kept[emb] = ("clip_thumbnail", OTHER, v.tobytes())
    # a thumbnail stored on a stale drive and one with a NULL drive stay as stored
    emb, v = frame("picC", None, HOME, etype="clip_thumbnail", row_drive=OTHER)
    out.kept[emb] = ("clip_thumbnail", OTHER, v.tobytes())
    emb, v = frame("picD", None, HOME, etype="clip_thumbnail", row_drive=NULL)
    out.kept[emb] = ("clip_thumbnail", None, v.tobytes())
    # an orphan thumbnail (no embeddings row) stays
    emb, v = frame(None, None, None, etype="clip_thumbnail", embedding=False,
                   emb_id="orph_thumb")
    out.kept[emb] = ("clip_thumbnail", None, v.tobytes())
    # a frame row stored without a type: outside the clip partition, kept as stored
    emb, v = frame("vidA", 8.0, HOME, partition=NO_TYPE)
    out.kept[emb] = (None, HOME, v.tobytes())
    out.stay_home.add(emb)
    # rows of the clip partition that are not frame rows homed in vec_clip: orphans
    emb, _ = frame(None, 0.0, None, embedding=False, emb_id="orph_none")
    out.orphans.add(emb)
    emb, _ = frame("picB", None, OTHER, etype="clip_thumbnail", partition="clip",
                   emb_id="orph_type")
    out.orphans.add(emb)
    f.commit()
    index.add_file("doc", drive=HOME, mime_type="text/plain")
    index.add_embedding("orph_home", "doc", "clip", "vec_text")
    index.put_vector("vec_clip", "orph_home", vec(), partition="clip", drive=HOME)
    out.orphans.add("orph_home")
    if extra is not None:
        extra(out, f, vec)
    assert moved_flag(index) is None
    return out


def _seed_bulk(index, n: int, *, thumbs: int = 0, orphans: int = 0) -> dict[str, tuple]:
    set_unmoved(index)
    f = Frames(index)
    expected = {}
    for i in range(n):
        drive = HOME if (i // 10) % 3 else OTHER
        v = random_vector(f.dim, 50_000 + i)
        emb = f.frame(f"v{i // 10}", float(i), None, drive=drive, vector=v)
        expected[emb] = expected_frame_row(drive, v)
    for i in range(thumbs):
        f.frame(f"p{i}", None, None, etype="clip_thumbnail",
                vector=random_vector(f.dim, 90_000 + i))
    for i in range(orphans):
        f.frame(None, 0.0, None, embedding=False, emb_id=f"orph{i}",
                vector=random_vector(f.dim, 95_000 + i))
    f.commit()
    return expected


def _state(index) -> dict:
    """Everything a skipped or failed move must leave row for row."""
    out = {"vec_clip": rows(index), "flag": moved_flag(index)}
    with index.engine.connect() as conn:
        out["embeddings"] = sorted(
            tuple(r) for r in conn.execute(text("SELECT * FROM embeddings"))
        )
        out["index_meta"] = sorted(
            tuple(r) for r in conn.execute(text("SELECT * FROM index_meta"))
        )
    out[FRAME_TABLE] = frame_rows(index)
    return out


def _assert_moved(index, seeded: Seeded) -> None:
    assert moved_flag(index) == "1"
    assert is_keyed(index), index.create_sql("vec_clip")
    assert frame_rows(index) == seeded.frames
    assert rows(index) == seeded.kept
    assert clip_partition_ids(index) == set()
    home_of = homes(index)
    for emb in seeded.frames:
        assert home_of[emb] == FRAME_TABLE, emb
    for emb in seeded.stay_home:
        assert home_of[emb] == "vec_clip", emb


class _Writes:
    """Records every write to ``vec_clip`` or ``vec_clip_frame`` (and their shadow
    tables), on any connection the engine opens."""

    WRITES = {
        sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_DROP_VTABLE, sqlite3.SQLITE_DROP_TABLE,
        sqlite3.SQLITE_CREATE_VTABLE, sqlite3.SQLITE_CREATE_TABLE,
    }

    def __init__(self):
        self.seen: list[tuple[int, str]] = []

    def _authorize(self, action, arg1, arg2, dbname, source):
        name = str(arg1 or "")
        if action in self.WRITES and name.startswith("vec_clip") and not name.startswith(
            "vec_clip_change"
        ):
            self.seen.append((action, name))
        return sqlite3.SQLITE_OK

    def _on_connect(self, dbapi_conn, _record):
        dbapi_conn.set_authorizer(self._authorize)

    def __enter__(self):
        event.listen(Engine, "connect", self._on_connect)
        return self

    def __exit__(self, *exc):
        event.remove(Engine, "connect", self._on_connect)


class _DenyFrameInsert:
    def _authorize(self, action, arg1, arg2, dbname, source):
        if action == sqlite3.SQLITE_INSERT and str(arg1 or "") == FRAME_TABLE:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _on_connect(self, dbapi_conn, _record):
        dbapi_conn.set_authorizer(self._authorize)

    def __enter__(self):
        event.listen(Engine, "connect", self._on_connect)
        return self

    def __exit__(self, *exc):
        event.remove(Engine, "connect", self._on_connect)


# ---------------------------------------------------------------------------
# Item 1: the frame table
# ---------------------------------------------------------------------------


def test_spec_addon_207_item_1_a_start_creates_the_frame_table_at_the_clip_dimension_as_defined(
    search_index,
):
    assert has_frame_table(search_index), "init_search_db created no vec_clip_frame"
    sql = search_index.create_sql(FRAME_TABLE)
    match = _FRAME_DDL.search(sql)
    assert match, sql
    assert int(match.group(1)) == search_index.dim("vec_clip")
    assert frame_rows(search_index) == {}


def test_spec_addon_207_item_1_the_frame_table_is_recreated_at_every_start_even_for_the_eval_harness(
    search_index, monkeypatch,
):
    if has_frame_table(search_index):
        search_index.sql(f"DROP TABLE {FRAME_TABLE}")
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(search_index.path))

    start()

    assert has_frame_table(search_index)
    assert frame_dim(search_index) == search_index.dim("vec_clip")


# ---------------------------------------------------------------------------
# Item 3: nothing to move
# ---------------------------------------------------------------------------


def test_spec_addon_207_item_3_a_fresh_database_is_in_the_moved_state(search_index):
    assert moved_flag(search_index) == "1"
    assert frame_rows(search_index) == {}


def test_spec_addon_207_i2_a_start_with_no_frame_row_in_vec_clip_writes_the_flag_copies_nothing_and_logs_no_move_line(
    search_index, caplog,
):
    set_unmoved(search_index)
    f = Frames(search_index)
    for i in range(3):
        f.frame(f"pic{i}", None, None, etype="clip_thumbnail",
                vector=random_vector(f.dim, i + 1))
    f.commit()
    before = rows(search_index)

    caplog.clear()
    caplog.set_level(logging.INFO)
    with _Writes() as writes:
        search_index.engine.dispose()
        start()

    assert moved_flag(search_index) == "1"
    assert writes.seen == []
    assert rows(search_index) == before
    assert frame_rows(search_index) == {}
    assert not [
        r.getMessage() for r in caplog.records
        if r.levelno >= logging.INFO and "frame" in r.getMessage().lower()
        and "move" in r.getMessage().lower()
    ]


# ---------------------------------------------------------------------------
# Item 4 / I1: the committed move
# ---------------------------------------------------------------------------


def test_spec_addon_207_i1_the_move_puts_every_frame_row_in_the_frame_table_quantized_with_its_file_drive(
    search_index,
):
    seeded = _seed_unmoved(search_index)
    text_before = search_index.keyed("vec_text")
    change_before = search_index.keyed("vec_clip_change")

    start()

    _assert_moved(search_index, seeded)
    assert search_index.keyed("vec_text") == text_before
    assert search_index.keyed("vec_clip_change") == change_before


def test_spec_addon_207_i1_the_move_drops_partition_rows_that_are_not_frame_rows_and_keeps_their_embeddings(
    search_index,
):
    seeded = _seed_unmoved(search_index)
    with search_index.engine.connect() as conn:
        before = {
            r[0]: tuple(r) for r in conn.execute(text(
                "SELECT id, embedding_type, vector_table FROM embeddings "
                "WHERE id IN ('orph_type', 'orph_home')"
            ))
        }

    start()

    frames = frame_rows(search_index)
    kept = rows(search_index)
    for emb in seeded.orphans:
        assert emb not in frames, emb
        assert emb not in kept, emb
    with search_index.engine.connect() as conn:
        after = {
            r[0]: tuple(r) for r in conn.execute(text(
                "SELECT id, embedding_type, vector_table FROM embeddings "
                "WHERE id IN ('orph_type', 'orph_home')"
            ))
        }
    assert after == before


def test_spec_addon_207_i1_quantization_saturates_nothing_on_a_unit_axis_and_keeps_signs(
    search_index,
):
    set_unmoved(search_index)
    f = Frames(search_index)
    dim = f.dim
    plus = np.zeros(dim, dtype=np.float32)
    plus[0] = 1.0
    minus = np.zeros(dim, dtype=np.float32)
    minus[1] = -1.0
    f.frame("v", 1.0, None, emb_id="plus", vector=plus)
    f.frame("v", 2.0, None, emb_id="minus", vector=minus)
    f.commit()

    start()

    got = frame_rows(search_index)
    assert np.frombuffer(got["plus"][1], dtype=np.int8)[0] == 127
    assert np.frombuffer(got["minus"][1], dtype=np.int8)[1] == -127
    assert np.frombuffer(got["plus"][2], dtype="<f2")[0] == 1.0
    assert got["plus"] == expected_frame_row(HOME, plus)
    assert got["minus"] == expected_frame_row(HOME, minus)


def test_spec_addon_207_i1_the_move_crosses_its_10000_row_batch_and_keeps_every_frame(
    search_index,
):
    expected = _seed_bulk(search_index, 10_005, thumbs=3)

    start()

    assert moved_flag(search_index) == "1"
    got = frame_rows(search_index)
    assert len(got) == 10_005
    assert got == expected
    assert clip_partition_ids(search_index) == set()
    assert len(rows(search_index)) == 3


def test_spec_addon_207_i1_a_single_frame_row_is_moved(search_index):
    expected = _seed_bulk(search_index, 1)

    start()

    assert frame_rows(search_index) == expected
    assert rows(search_index) == {}
    assert set(homes(search_index).values()) == {FRAME_TABLE}


def test_spec_addon_207_i1_after_the_move_a_drive_constrained_int8_scan_finds_exactly_that_drives_frames(
    search_index,
):
    seeded = _seed_unmoved(search_index)

    start()

    probe = np.clip(
        np.round(127 * random_vector(search_index.dim("vec_clip"), 3)), -127, 127,
    ).astype(np.int8).tobytes()
    for drive in (HOME, OTHER, THIRD):
        with search_index.engine.connect() as conn:
            found = [
                r[0] for r in conn.execute(
                    text(
                        f"SELECT embedding_id FROM {FRAME_TABLE} WHERE vector MATCH "
                        "vec_int8(:v) AND k = 50 AND drive = :d"
                    ),
                    {"v": probe, "d": drive},
                )
            ]
        assert sorted(found) == sorted(
            i for i, (d, _, _) in seeded.frames.items() if d == drive
        ), drive


def test_spec_addon_207_item_8_the_move_logs_a_start_line_and_an_end_line_with_its_counts(
    search_index, caplog,
):
    """37 frame rows, 5 orphans of the clip partition, 4 thumbnails kept."""
    expected = _seed_bulk(search_index, 37, thumbs=4, orphans=5)
    dim = search_index.dim("vec_clip")

    caplog.set_level(logging.INFO)
    start()

    assert frame_rows(search_index) == expected
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    start_lines = [m for m in infos if _int_in(m, 37) and _int_in(m, 37 * dim * 4)]
    end_lines = [
        m for m in infos
        if _int_in(m, 37) and _int_in(m, 5) and _int_in(m, 4) and m not in start_lines
    ]
    assert len(start_lines) == 1, infos
    assert len(end_lines) == 1, infos
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_spec_addon_207_i2_the_move_leaves_a_zero_byte_wal(search_index):
    _seed_unmoved(search_index)
    search_index.engine.dispose()

    start()

    assert moved_flag(search_index) == "1"
    assert search_index.wal_bytes() == 0


def test_spec_addon_207_i2_a_start_that_only_writes_the_flag_leaves_a_zero_byte_wal(search_index):
    set_unmoved(search_index)
    search_index.engine.dispose()

    start()

    assert moved_flag(search_index) == "1"
    assert search_index.wal_bytes() == 0


def test_spec_addon_207_i2_a_second_start_in_the_moved_state_writes_no_vector_table(
    search_index, caplog,
):
    seeded = _seed_unmoved(search_index)
    start()
    _assert_moved(search_index, seeded)

    caplog.clear()
    caplog.set_level(logging.INFO)
    with _Writes() as writes:
        search_index.engine.dispose()
        start()

    assert writes.seen == []
    _assert_moved(search_index, seeded)


# ---------------------------------------------------------------------------
# Item 5 / stragglers
# ---------------------------------------------------------------------------


def test_spec_addon_207_item_5_a_null_type_frame_row_is_moved_at_the_start_after_the_repair(
    search_index,
):
    from app.indexer import repair_unkeyed_vec_rows

    seeded = _seed_unmoved(search_index)
    untyped = next(iter(seeded.stay_home))
    vector = seeded.kept[untyped][2]

    start()

    assert moved_flag(search_index) == "1"
    assert homes(search_index)[untyped] == "vec_clip"
    assert untyped not in frame_rows(search_index)

    repair_unkeyed_vec_rows()
    start()

    v = np.frombuffer(vector, dtype=np.float32)
    assert frame_rows(search_index)[untyped] == expected_frame_row(HOME, v)
    assert homes(search_index)[untyped] == FRAME_TABLE
    assert untyped not in rows(search_index)


def test_spec_addon_207_state_a_straggler_written_in_the_moved_state_is_moved_at_the_next_start(
    search_index,
):
    seeded = _seed_unmoved(search_index)
    start()
    _assert_moved(search_index, seeded)
    f = Frames(search_index)
    v = random_vector(f.dim, 4242)
    late = f.frame("vidA", 30.0, None, drive=HOME, vector=v, emb_id="late")
    f.commit()
    assert homes(search_index)[late] == "vec_clip"

    start()

    assert frame_rows(search_index)[late] == expected_frame_row(HOME, v)
    assert homes(search_index)[late] == FRAME_TABLE
    assert late not in rows(search_index)


def test_spec_addon_207_failure_a_frame_row_homed_in_vec_clip_without_a_vector_is_left_as_it_is(
    search_index,
):
    set_unmoved(search_index)
    search_index.add_file("bare", drive=HOME)
    search_index.add_embedding("bare_0", "bare", "clip", "vec_clip")
    expected = _seed_bulk(search_index, 4)

    start()

    assert moved_flag(search_index) == "1"
    assert frame_rows(search_index) == expected
    assert homes(search_index)["bare_0"] == "vec_clip"

    start()

    assert frame_rows(search_index) == expected


# ---------------------------------------------------------------------------
# Failure cases / I2
# ---------------------------------------------------------------------------


def test_spec_addon_207_i2_one_byte_short_of_the_free_disk_rule_writes_nothing_and_the_next_start_moves(
    search_index, monkeypatch, caplog,
):
    expected = _seed_bulk(search_index, 30)
    before = _state(search_index)
    estimate = 30 * search_index.dim("vec_clip") * 4
    required = vec_partition._FREE_SPACE_FACTOR * estimate
    free = required - 1
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, free))

    caplog.set_level(logging.INFO)
    start()

    assert _state(search_index) == before
    assert moved_flag(search_index) is None
    refusals = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.ERROR
        and _int_in(r.getMessage(), int(free)) and _int_in(r.getMessage(), int(required))
    ]
    assert len(refusals) == 1, [r.getMessage() for r in caplog.records]

    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10**12, 0, required))
    start()

    assert moved_flag(search_index) == "1"
    assert frame_rows(search_index) == expected


def test_spec_addon_207_i2_an_error_during_the_move_rolls_back_logs_does_not_raise_and_the_next_start_moves(
    search_index, caplog,
):
    seeded = _seed_unmoved(search_index)
    before = _state(search_index)
    names_before = search_index.table_names()

    caplog.set_level(logging.INFO)
    with _DenyFrameInsert():
        search_index.engine.dispose()
        start()
    search_index.engine.dispose()

    assert _state(search_index) == before
    assert search_index.table_names() == names_before
    assert any(
        r.levelno == logging.ERROR and r.exc_info is not None for r in caplog.records
    ) or any(
        r.levelno == logging.ERROR and "not authorized" in r.getMessage()
        for r in caplog.records
    ), [r.getMessage() for r in caplog.records]
    assert search_index.wal_bytes() == 0

    start()

    _assert_moved(search_index, seeded)


def test_spec_addon_207_failure_a_process_killed_before_the_commit_leaves_everything_as_it_was(
    search_index,
):
    """The process dies at the first write to ``embeddings`` or ``index_meta`` after
    the move has inserted into the frame table, inside its transaction."""
    seeded = _seed_unmoved(search_index)
    before = _state(search_index)
    search_index.engine.dispose()

    script = textwrap.dedent(f"""
        import os
        import sqlite3
        import sys
        from pathlib import Path
        sys.path.insert(0, "/app")
        import tests.conftest
        from sqlalchemy import event
        from sqlalchemy.engine import Engine
        import app.database as database

        inserted = []

        def authorize(action, arg1, arg2, dbname, source):
            if action == sqlite3.SQLITE_INSERT and arg1 == "{FRAME_TABLE}":
                inserted.append(arg1)
            if (
                inserted
                and action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE)
                and arg1 in ("embeddings", "index_meta")
            ):
                os._exit(37)
            return sqlite3.SQLITE_OK

        real_connect = sqlite3.connect

        def connect(*args, **kwargs):
            conn = real_connect(*args, **kwargs)
            conn.set_authorizer(authorize)
            return conn

        sqlite3.connect = connect
        event.listen(
            Engine, "connect", lambda dbapi_conn, _r: dbapi_conn.set_authorizer(authorize),
        )
        path = Path({str(search_index.path)!r})
        database._resolve_search_db_path = lambda: path
        database.init_search_db()
    """)
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd="/app", capture_output=True, text=True,
        timeout=300,
    )

    assert proc.returncode == 37, proc.stderr[-2000:]
    assert _state(search_index) == before

    start()

    _assert_moved(search_index, seeded)


def test_spec_addon_207_i2_the_eval_snapshot_is_never_moved(search_index, monkeypatch):
    seeded = _seed_unmoved(search_index)
    before = _state(search_index)
    monkeypatch.setenv("INTELLIGENCE_SEARCH_DB_PATH", str(search_index.path))

    start()

    assert _state(search_index) == before

    monkeypatch.delenv("INTELLIGENCE_SEARCH_DB_PATH")
    start()

    _assert_moved(search_index, seeded)


def test_spec_addon_207_i2_an_unkeyed_vec_clip_skips_the_move_with_one_warning_and_the_next_start_does_both(
    search_index, caplog,
):
    """An embedding type vec0 cannot take as a partition value makes the drive
    rebuild fail, so ``vec_clip`` stays unkeyed for this start."""
    expected = _seed_bulk(search_index, 12)
    unkey(search_index)
    plain_before = search_index.keyed("vec_clip")
    victim = sorted(expected)[3]
    search_index.sql(f"UPDATE embeddings SET embedding_type = x'00' WHERE id = '{victim}'")

    caplog.set_level(logging.INFO)
    start()

    assert not is_keyed(search_index)
    assert moved_flag(search_index) is None
    assert frame_rows(search_index) == {}
    assert search_index.keyed("vec_clip") == plain_before
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len([m for m in warnings if "next start" in m.lower() or "retry" in m.lower()]) == 1, (
        warnings
    )

    search_index.sql(f"UPDATE embeddings SET embedding_type = 'clip' WHERE id = '{victim}'")
    start()

    assert is_keyed(search_index)
    assert moved_flag(search_index) == "1"
    assert frame_rows(search_index) == expected


def test_spec_addon_207_state_a_moved_database_stays_moved_across_starts(search_index):
    seeded = _seed_unmoved(search_index)
    start()
    start()

    with search_index.engine.connect() as conn:
        assert conn.execute(
            text("SELECT value FROM index_meta WHERE key = :k"), {"k": MOVED_KEY},
        ).fetchall() == [("1",)]
    _assert_moved(search_index, seeded)
