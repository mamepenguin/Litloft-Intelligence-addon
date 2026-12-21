"""SPEC-ADDON-226: a rejection is recorded, and the tag is never suggested again for
that file. Invariants I1 to I5 and I10 (and I9, shared with SPEC-ADDON-227).

Real search DB and real ``suggested_tags`` / ``rejected_tags`` rows; the core DB is the
stand-in of ``ai_tag_index_db``. Failures are injected with SQLite triggers, a dropped
table, and an unreadable core, never with a stub of the code under test.
"""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from app.workers.auto_tags import TagCandidates
from tests.ai_tag_index_db import DRIVE, OTHER, world  # noqa: F401
from tests.ai_tag_rejection_db import (  # noqa: F401
    FILE, OTHER_FILE, THIRD_FILE, rw, warnings_naming,
)
from tests.vec_partition_db import search_index, start  # noqa: F401


# ---------------------------------------------------------------------------
# I1: per-tag Dismiss
# ---------------------------------------------------------------------------


def test_per_tag_dismiss_records_the_tag_trimmed_and_lower_case(rw):
    """SPEC-ADDON-226 I1: the candidate leaves the row and is recorded for that file."""
    rw.suggest(FILE, ["Beach", "sunset"])

    response = rw.dismiss_tag(FILE, "BEACH")

    assert response.status_code == 200
    assert rw.row(FILE) == (["sunset"], "pending")
    assert rw.rej.all() == {(FILE, "beach")}


def test_per_tag_dismiss_of_the_last_candidate_records_it_and_dismisses_the_row(rw):
    """SPEC-ADDON-226 I1."""
    rw.suggest(FILE, ["beach"])

    assert rw.dismiss_tag(FILE, "beach").status_code == 200

    assert rw.row(FILE) == ([], "dismissed")
    assert rw.rej.all() == {(FILE, "beach")}


def test_per_tag_dismiss_twice_leaves_one_record(rw):
    """SPEC-ADDON-226 I1: an existing pair is ignored, not an error."""
    rw.suggest(FILE, ["beach", "sunset"])

    first = rw.dismiss_tag(FILE, "beach")
    second = rw.dismiss_tag(FILE, "beach")

    assert (first.status_code, second.status_code) == (200, 200)
    assert rw.rej.all() == {(FILE, "beach")}


def test_per_tag_dismiss_of_a_tag_that_is_not_a_candidate_records_nothing(rw):
    """SPEC-ADDON-226 I1: success, no change, no record."""
    rw.suggest(FILE, ["sunset"])
    assert rw.dismiss_tag(FILE, "sunset").status_code == 200
    rw.suggest(OTHER_FILE, ["beach"])
    before = rw.rows()
    recorded = rw.rej.all()
    assert recorded == {(FILE, "sunset")}

    absent = rw.dismiss_tag(OTHER_FILE, "never-suggested")

    assert absent.status_code == 200
    assert rw.rows() == before
    assert rw.rej.all() == recorded


@pytest.mark.parametrize(
    "case",
    ["file of another drive", "file not active in the index", "file with no row",
     "file the index never saw"],
)
def test_per_tag_dismiss_answers_404_and_records_nothing(rw, case):
    """SPEC-ADDON-226 I1."""
    rw.suggest(FILE, ["beach", "sunset"])
    assert rw.dismiss_tag(FILE, "beach").status_code == 200
    target = "f00000000099"
    if case == "file of another drive":
        rw.suggest(target, ["beach"], drive=OTHER)
    elif case == "file not active in the index":
        rw.suggest(target, ["beach"], active=False)
    elif case == "file with no row":
        rw.index.add_file(target, drive=DRIVE, mime_type="text/markdown")
    before = rw.rows()

    response = rw.dismiss_tag(target, "beach")

    assert response.status_code == 404
    assert rw.rows() == before
    assert rw.rej.all() == {(FILE, "beach")}


def test_per_tag_dismiss_with_auto_tags_off_records_nothing(rw):
    """SPEC-ADDON-226 I1: the 400 of a disabled feature stays and writes no record."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.set_auto_tags("false")

    response = rw.dismiss_tag(FILE, "beach")

    assert response.status_code == 400
    assert rw.row(FILE) == (["beach", "sunset"], "pending")
    assert rw.rej.all() == set()


@pytest.mark.parametrize("failing", ["the record insert", "the row write", "a missing table"])
def test_a_failed_per_tag_write_leaves_neither_the_row_nor_the_record(rw, caplog, failing):
    """SPEC-ADDON-226 I1: the removal and the record are one transaction; the caller
    sees the existing error (a 500) and the failure is logged with the file id."""
    rw.suggest(FILE, ["beach", "sunset"])
    if failing == "the record insert":
        rw.rej.fail_inserts()
    elif failing == "the row write":
        rw.rej.add(THIRD_FILE, "control")
        rw.rej.fail_row_writes()
    else:
        rw.rej.drop_table()
    caplog.set_level(logging.WARNING)

    response = rw.dismiss_tag(FILE, "beach")

    assert response.status_code == 500
    assert rw.row(FILE) == (["beach", "sunset"], "pending")
    if failing != "a missing table":
        assert rw.rej.all() == ({(THIRD_FILE, "control")} if failing == "the row write" else set())
    assert warnings_naming(caplog, FILE, DRIVE)


def test_per_tag_dismiss_does_not_read_core_and_records_a_tag_the_file_carries(rw):
    """SPEC-ADDON-226 I1 and Checked-no-action: no core read, so no 503 case; a stale
    page can record a tag the file already carries."""
    rw.suggest(FILE, ["beach", "sunset"], applied=["beach"])
    rw.core.mode = "raises"

    response = rw.dismiss_tag(FILE, "beach")

    assert response.status_code == 200
    assert rw.rej.all() == {(FILE, "beach")}


# ---------------------------------------------------------------------------
# I2: whole-row Dismiss
# ---------------------------------------------------------------------------

WHOLE_ROW = [
    pytest.param(["beach", "sunset"], [], {"beach", "sunset"}, id="plain"),
    pytest.param([" Beach ", "SUNSET"], [], {"beach", "sunset"}, id="trimmed-lower-case"),
    pytest.param(["Beach", "beach", " BEACH "], [], {"beach"}, id="case-variants-are-one"),
    pytest.param(
        ["beach", 42, None, "", "   ", ["x"], {"a": 1}, True, "sunset"], [],
        {"beach", "sunset"}, id="non-strings-and-blanks-skipped",
    ),
    pytest.param(
        ["a/b", "tag with spaces", "x" * 300, "日本語", "#hash"], [],
        {"a/b", "tag with spaces", "x" * 300, "日本語", "#hash"},
        id="not-valid-as-a-tag-still-recorded",
    ),
    pytest.param(["beach", "sunset"], ["Beach"], {"sunset"}, id="carried-other-case"),
    pytest.param(["BEACH", "sunset"], ["beach"], {"sunset"}, id="carried-other-case-reversed"),
    pytest.param(["beach"], ["beach"], set(), id="all-carried"),
    pytest.param([], [], set(), id="empty-list"),
    pytest.param("not json at all", [], set(), id="unparsable"),
    pytest.param('{"tags": ["beach"]}', [], set(), id="not-a-list"),
]


@pytest.mark.parametrize(("stored", "carried", "expected"), WHOLE_ROW)
def test_whole_row_dismiss_records_the_candidates_the_file_does_not_carry(
    rw, stored, carried, expected,
):
    """SPEC-ADDON-226 I2."""
    rw.suggest(FILE, stored, applied=carried)

    response = rw.dismiss_row(FILE)

    assert response.status_code == 200
    assert rw.rej.all() == {(FILE, tag) for tag in expected}


def test_whole_row_dismiss_sets_the_status_and_keeps_the_candidates(rw):
    """SPEC-ADDON-226 I2: the status change is as it was; the record is added."""
    rw.suggest(FILE, ["beach", "sunset"])

    assert rw.dismiss_row(FILE).status_code == 200

    assert rw.row(FILE) == (["beach", "sunset"], "dismissed")
    assert rw.rej.all() == {(FILE, "beach"), (FILE, "sunset")}


def test_a_tag_labelled_for_another_drive_still_counts_as_carried(rw):
    """SPEC-ADDON-226 I2: the file's tags are every ``file_tags`` row of its id."""
    rw.suggest(FILE, ["beach", "sunset"], applied=["beach"], applied_tags_drive=OTHER)

    assert rw.dismiss_row(FILE).status_code == 200

    assert rw.rej.all() == {(FILE, "sunset")}


@pytest.mark.parametrize("mode", ["false", "manual", "on_index"])
def test_whole_row_dismiss_records_in_every_auto_tags_mode(rw, mode):
    """SPEC-ADDON-226 I2: there is no mode gate."""
    rw.suggest(FILE, ["beach"])
    rw.set_auto_tags(mode)

    assert rw.dismiss_row(FILE).status_code == 200

    assert rw.rej.all() == {(FILE, "beach")}


def test_whole_row_dismiss_of_an_already_dismissed_row_records_what_it_still_lists(rw):
    """SPEC-ADDON-226 I2: a row dismissed before this change is not backfilled by
    anything else, so pressing Dismiss again records it."""
    rw.suggest(FILE, ["beach", "sunset"], status="dismissed")

    response = rw.dismiss_row(FILE)

    assert response.status_code == 200
    assert rw.row(FILE) == (["beach", "sunset"], "dismissed")
    assert rw.rej.all() == {(FILE, "beach"), (FILE, "sunset")}


def test_whole_row_dismiss_twice_leaves_one_record_each(rw):
    """SPEC-ADDON-226 I2."""
    rw.suggest(FILE, ["beach", "sunset"])

    assert rw.dismiss_row(FILE).status_code == 200
    assert rw.dismiss_row(FILE).status_code == 200

    assert rw.rej.all() == {(FILE, "beach"), (FILE, "sunset")}


@pytest.mark.parametrize("mode", ["raises", "tables-missing"])
def test_whole_row_dismiss_with_an_unreadable_core_answers_503_and_changes_nothing(
    rw, caplog, mode,
):
    """SPEC-ADDON-226 I2: not through a reader that falls back to an empty list."""
    rw.suggest(FILE, ["beach", "sunset"], applied=["beach"])
    rw.core.mode = mode
    caplog.set_level(logging.WARNING)

    response = rw.dismiss_row(FILE)

    assert response.status_code == 503
    assert rw.row(FILE) == (["beach", "sunset"], "pending")
    assert rw.rej.all() == set()
    assert warnings_naming(caplog, FILE, DRIVE)


@pytest.mark.parametrize("failing", ["the record insert", "the status write", "a missing table"])
def test_a_failed_whole_row_write_leaves_neither_the_status_nor_the_records(
    rw, caplog, failing,
):
    """SPEC-ADDON-226 I2: one transaction; the error is re-raised, a 500."""
    rw.suggest(FILE, ["beach", "sunset"])
    if failing == "the record insert":
        rw.rej.fail_inserts()
    elif failing == "the status write":
        rw.rej.add(THIRD_FILE, "control")
        rw.rej.fail_row_writes()
    else:
        rw.rej.drop_table()
    caplog.set_level(logging.WARNING)

    response = rw.dismiss_row(FILE)

    assert response.status_code == 500
    assert rw.row(FILE) == (["beach", "sunset"], "pending")
    if failing != "a missing table":
        assert rw.rej.all() == ({(THIRD_FILE, "control")} if failing == "the status write" else set())
    assert warnings_naming(caplog, FILE, DRIVE)


@pytest.mark.parametrize(
    "case",
    ["file of another drive", "file not active in the index", "file with no row",
     "file the index never saw"],
)
def test_whole_row_dismiss_answers_404_and_records_nothing(rw, case):
    """SPEC-ADDON-226 I2."""
    rw.suggest(FILE, ["beach"])
    assert rw.dismiss_row(FILE).status_code == 200
    target = "f00000000099"
    if case == "file of another drive":
        rw.suggest(target, ["beach"], drive=OTHER)
    elif case == "file not active in the index":
        rw.suggest(target, ["beach"], active=False)
    elif case == "file with no row":
        rw.index.add_file(target, drive=DRIVE, mime_type="text/markdown")
    before = rw.rows()

    response = rw.dismiss_row(target)

    assert response.status_code == 404
    assert rw.rows() == before
    assert rw.rej.all() == {(FILE, "beach")}


# ---------------------------------------------------------------------------
# I9: a rejection touches only its own file's row, no tag and no core data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["per-tag", "whole-row"])
def test_a_rejection_changes_no_other_row_and_nothing_in_core(rw, how):
    """SPEC-ADDON-226 / SPEC-ADDON-227 I9: a neighbour holding the same pending tag is
    left alone."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach", "sunset"])
    other_row = rw.row(OTHER_FILE)
    core_before = rw.core.snapshot()
    rw.core.statements.clear()

    response = (
        rw.dismiss_tag(FILE, "beach") if how == "per-tag" else rw.dismiss_row(FILE)
    )

    assert response.status_code == 200
    assert rw.rej.of(FILE) >= {"beach"}
    assert rw.row(OTHER_FILE) == other_row
    assert rw.rej.of(OTHER_FILE) == set()
    assert rw.core.snapshot() == core_before
    assert rw.core.writes() == []


# ---------------------------------------------------------------------------
# I3, I4: the worker
# ---------------------------------------------------------------------------


def _unprocessed(rw, file_id=FILE, *, core_tags=(), mime_type="text/markdown"):
    """An indexed, core-known file that has no suggestion row yet."""
    rw.index.add_file(file_id, drive=DRIVE, mime_type=mime_type)
    rw.core.add_file(file_id, DRIVE)
    for name in core_tags:
        rw.core.apply_tag(file_id, name)


def _no_llm():
    llm = MagicMock(spec=[])
    llm.enabled = False
    return llm


async def _run_worker(monkeypatch, rw, use_llm, candidates, *, file_id=FILE, llm=None):
    from app.workers import auto_tags as at

    rw.set_auto_tags("on_index")
    monkeypatch.setattr(at, "_build_context", lambda *a, **k: "")
    monkeypatch.setattr(at, "_generate_candidates", lambda *a, **k: candidates)
    use_llm(llm if llm is not None else _no_llm())
    await at.AutoTagsWorker()._process_file(file_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["knn", "clip", "tfidf"])
async def test_the_worker_drops_a_rejected_tag_whichever_channel_produced_it(
    monkeypatch, rw, use_llm, channel,
):
    """SPEC-ADDON-226 I3: compared trimmed and case-insensitively."""
    _unprocessed(rw)
    rw.rej.add(FILE, "beach")
    candidates = TagCandidates(**{
        "clip": [], "tfidf": [], "knn": [], channel: [" Beach ", "sunset"],
    })

    await _run_worker(monkeypatch, rw, use_llm, candidates)

    assert rw.row(FILE) == (["sunset"], "pending")


@pytest.mark.asyncio
async def test_the_worker_drops_a_rejected_tag_the_llm_returned(monkeypatch, rw, use_llm):
    """SPEC-ADDON-226 I3: the final list is filtered whoever produced it."""
    _unprocessed(rw)
    rw.rej.add(FILE, "beach")
    llm = MagicMock()
    llm.enabled = True

    async def generate_json(system, user):
        return ["Beach", "sunset", "ocean"]

    llm.generate_json = generate_json

    await _run_worker(
        monkeypatch, rw, use_llm, TagCandidates(clip=["sunset"], tfidf=[]), llm=llm,
    )

    assert rw.row(FILE) == (["sunset", "ocean"], "pending")


@pytest.mark.asyncio
async def test_a_dismissed_tag_does_not_come_back_after_regenerate(monkeypatch, rw, use_llm):
    """SPEC-ADDON-226 I3 and I5: Regenerate deletes the row and runs the worker again;
    the rejection survives it."""
    rw.suggest(FILE, ["beach", "sunset"])
    assert rw.dismiss_tag(FILE, "beach").status_code == 200
    rw.index.sql("DELETE FROM suggested_tags WHERE file_id = :f", f=FILE)

    await _run_worker(
        monkeypatch, rw, use_llm,
        TagCandidates(clip=["beach", "sunset", "ocean"], tfidf=[]),
    )

    assert rw.row(FILE) == (["sunset", "ocean"], "pending")
    assert rw.rej.all() == {(FILE, "beach")}


@pytest.mark.asyncio
async def test_a_dismissed_row_is_replaced_without_the_whole_rows_candidates(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-226 I2 and I3: after the file page's Dismiss and a Regenerate."""
    rw.suggest(FILE, ["beach", "sunset"])
    assert rw.dismiss_row(FILE).status_code == 200
    rw.index.sql("DELETE FROM suggested_tags WHERE file_id = :f", f=FILE)

    await _run_worker(
        monkeypatch, rw, use_llm,
        TagCandidates(clip=["beach", "sunset", "ocean"], tfidf=[]),
    )

    assert rw.row(FILE) == (["ocean"], "pending")


@pytest.mark.asyncio
async def test_only_the_files_own_rejections_shape_its_suggestions(monkeypatch, rw, use_llm):
    """SPEC-ADDON-226 I3: another file's rejection of the same tag is not used here."""
    _unprocessed(rw)
    rw.index.add_file(OTHER_FILE, drive=DRIVE, mime_type="text/markdown")
    rw.rej.add(OTHER_FILE, "beach")
    rw.rej.add(FILE, "control")

    await _run_worker(
        monkeypatch, rw, use_llm,
        TagCandidates(clip=["beach", "control", "sunset"], tfidf=[]),
    )

    assert rw.row(FILE) == (["beach", "sunset"], "pending")


@pytest.mark.asyncio
async def test_a_rejection_survives_the_file_carrying_the_tag_and_applies_again(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-226 I5 and States: carrying the tag deletes nothing; once the tag is
    removed the rejection applies again."""
    _unprocessed(rw, core_tags=["beach"])
    rw.rej.add(FILE, "beach")

    await _run_worker(
        monkeypatch, rw, use_llm, TagCandidates(clip=["beach", "sunset"], tfidf=[]),
    )

    assert rw.row(FILE) == (["sunset"], "pending")
    assert rw.rej.all() == {(FILE, "beach")}

    with rw.core.engine.begin() as conn:
        conn.execute(text("DELETE FROM file_tags WHERE file_id = :f"), {"f": FILE})
    rw.index.sql("DELETE FROM suggested_tags WHERE file_id = :f", f=FILE)

    await _run_worker(
        monkeypatch, rw, use_llm, TagCandidates(clip=["beach", "sunset"], tfidf=[]),
    )

    assert rw.row(FILE) == (["sunset"], "pending")
    assert rw.rej.all() == {(FILE, "beach")}


@pytest.mark.asyncio
async def test_when_every_candidate_is_rejected_no_row_is_written(monkeypatch, rw, use_llm):
    """SPEC-ADDON-226 Failure cases: as for a run with no candidates today."""
    _unprocessed(rw)
    rw.rej.add(FILE, "beach")
    rw.rej.add(FILE, "sunset")

    await _run_worker(
        monkeypatch, rw, use_llm, TagCandidates(clip=["Beach"], tfidf=["sunset"]),
    )

    assert rw.row(FILE) is None


@pytest.mark.asyncio
async def test_a_file_without_rejections_gets_its_candidates_and_an_unreadable_table_none(
    monkeypatch, rw, use_llm, caplog,
):
    """SPEC-ADDON-226 I4: the worker writes nothing for a file whose rejections it
    cannot read, and warns with the file id; the same run writes a row when it can."""
    _unprocessed(rw, FILE)
    _unprocessed(rw, OTHER_FILE)
    candidates = TagCandidates(clip=["beach", "sunset"], tfidf=[])
    await _run_worker(monkeypatch, rw, use_llm, candidates, file_id=FILE)
    assert rw.row(FILE) == (["beach", "sunset"], "pending")

    rw.rej.drop_table()
    caplog.set_level(logging.WARNING)
    await _run_worker(monkeypatch, rw, use_llm, candidates, file_id=OTHER_FILE)

    assert rw.row(OTHER_FILE) is None
    assert warnings_naming(caplog, OTHER_FILE, DRIVE)


@pytest.mark.asyncio
async def test_a_rejection_leaves_room_for_the_next_knn_candidate(
    monkeypatch, rw, use_llm,
):
    """SPEC-ADDON-226 I3: the k-NN channel drops the file's rejections before its cut
    to ten, so the eleventh tag takes the rejected tag's place.

    The neighbour lookup and the neighbours' tags are the seams ``test_tag_knn`` stubs;
    the worker's own rejections come from the real table.
    """
    import numpy as np

    from app.workers import tag_knn

    _unprocessed(rw, mime_type="video/mp4")
    neighbours = [(f"n{i:02d}", 0.99 - 0.01 * i) for i in range(14)]
    names = [f"t{j:02d}" for j in range(12)]
    tags_by_file = {
        fid: [name for j, name in enumerate(names) if i <= 13 - j]
        for i, (fid, _sim) in enumerate(neighbours)
    }
    monkeypatch.setattr(
        tag_knn, "_average_clip_vector",
        lambda fid, vectors=None: np.array([1.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(tag_knn, "_query_nearest_file_ids", lambda q, src, k, drive: neighbours)
    monkeypatch.setattr(tag_knn, "_load_tags_for_files", lambda ids, drive: tags_by_file)
    rw.rej.add(FILE, "t00")

    from app.workers import auto_tags as at

    rw.set_auto_tags("on_index")
    monkeypatch.setattr(at, "_build_context", lambda *a, **k: "")
    use_llm(_no_llm())
    await at.AutoTagsWorker()._process_file(FILE)

    row = rw.row(FILE)
    assert row is not None
    assert row[0][:10] == [f"t{j:02d}" for j in range(1, 11)]


# ---------------------------------------------------------------------------
# I5: purge
# ---------------------------------------------------------------------------


def test_purging_a_file_deletes_its_rejections_and_only_its_own(rw):
    """SPEC-ADDON-226 I5."""
    from app.indexer import _purge_file

    rw.suggest(FILE, ["beach"])
    rw.suggest(OTHER_FILE, ["beach"])
    rw.rej.add(FILE, "beach")
    rw.rej.add(FILE, "sunset")
    rw.rej.add(OTHER_FILE, "beach")

    _purge_file(FILE)

    assert rw.row(FILE) is None
    assert rw.rej.all() == {(OTHER_FILE, "beach")}


def test_purging_a_drive_deletes_the_rejections_of_its_files_only(rw, monkeypatch):
    """SPEC-ADDON-226 I5."""
    from app import purge

    monkeypatch.setattr("app.search.invalidate_similar_cache", lambda: 0)
    rw.suggest(FILE, ["beach"])
    rw.suggest(OTHER_FILE, ["beach"])
    rw.suggest(THIRD_FILE, ["beach"], drive=OTHER)
    for file_id in (FILE, OTHER_FILE, THIRD_FILE):
        rw.rej.add(file_id, "beach")

    assert purge.purge_drive(DRIVE) == 2

    assert rw.rej.all() == {(THIRD_FILE, "beach")}


def test_a_purge_completes_whether_or_not_the_table_exists(rw):
    """SPEC-ADDON-226 I5: an older database without ``rejected_tags`` still purges.

    The first purge, with the table, is the control: it must delete the record.
    """
    from app.indexer import _purge_file

    rw.suggest(FILE, ["beach"])
    rw.suggest(OTHER_FILE, ["beach"])
    rw.rej.add(FILE, "beach")
    _purge_file(FILE)
    assert rw.rej.all() == set()

    rw.rej.drop_table()
    _purge_file(OTHER_FILE)

    assert rw.row(OTHER_FILE) is None


# ---------------------------------------------------------------------------
# I10: startup
# ---------------------------------------------------------------------------


def _schema(index):
    """Every object but ``rejected_tags`` itself, as SQLite stores its definition."""
    with index.engine.connect() as conn:
        return sorted(
            tuple(r) for r in conn.execute(
                text(
                    "SELECT type, name, sql FROM sqlite_master "
                    "WHERE name NOT LIKE 'sqlite\\_%' ESCAPE '\\' "
                    "AND name NOT LIKE '%rejected\\_tags%' ESCAPE '\\'"
                )
            )
        )


def _other_rows(index):
    out = {}
    with index.engine.connect() as conn:
        for table in ("indexed_files", "suggested_tags"):
            out[table] = sorted(map(tuple, conn.execute(text(f"SELECT * FROM {table}"))))
    return out


def test_startup_creates_rejected_tags_with_the_columns_and_key_the_spec_names(rw):
    """SPEC-ADDON-226 I10."""
    with rw.index.engine.connect() as conn:
        info = {
            r[1]: r[5]
            for r in conn.execute(text("PRAGMA table_info(rejected_tags)"))
        }

    assert set(info) == {"file_id", "tag", "rejected_at"}
    assert info["file_id"] == 1 and info["tag"] == 2 and info["rejected_at"] == 0


def test_startup_adds_the_table_when_absent_and_changes_nothing_else_twice_over(rw):
    """SPEC-ADDON-226 I10: an existing database gains the table; running it again
    changes nothing, rejections included."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.rej.drop_table()
    schema_before = _schema(rw.index)
    rows_before = _other_rows(rw.index)

    start()

    assert "rejected_tags" in rw.index.table_names()
    assert _schema(rw.index) == schema_before
    assert _other_rows(rw.index) == rows_before

    rw.rej.add(FILE, "beach")
    start()
    start()

    assert rw.rej.all() == {(FILE, "beach")}
    assert _schema(rw.index) == schema_before
    assert _other_rows(rw.index) == rows_before


def test_json_candidates_of_the_row_are_never_changed_by_recording(rw):
    """SPEC-ADDON-226 I9 and the data table: ``tags`` of the row keeps the stored text."""
    stored = [" Beach ", "sunset"]
    rw.suggest(FILE, stored)

    assert rw.dismiss_row(FILE).status_code == 200

    with rw.index.engine.connect() as conn:
        raw = conn.execute(
            text("SELECT tags FROM suggested_tags WHERE file_id = :f"), {"f": FILE},
        ).scalar()
    assert json.loads(raw) == stored
    assert rw.rej.of(FILE) == {"beach", "sunset"}
