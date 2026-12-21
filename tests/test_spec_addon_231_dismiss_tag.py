"""SPEC-ADDON-231: ``POST /suggested-tag-index/dismiss-tag``, the server half of
"Dismiss all". Invariants I5, I6, I7 and I10 (the body limits and the feature gate).

Real search DB and real ``suggested_tags`` / ``rejected_tags`` rows; the core DB is the
stand-in of ``ai_tag_index_db``. Failures are injected with SQLite triggers and a dropped
table, never with a stub of the code under test.
"""

from __future__ import annotations

import logging

import pytest

from tests.ai_tag_name_db import (  # noqa: F401
    DRIVE, FILE, OTHER, OTHER_FILE, THIRD_FILE, dismiss_tag_all, rw, search_index, world,
)

TAG = "beach"


def _files(n: int) -> list[str]:
    return [f"f{i:011d}" for i in range(1, n + 1)]


def _traced_warnings(caplog):
    return [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and r.exc_info is not None
    ]


# ---------------------------------------------------------------------------
# I5: exactly the named rows of the list, and only the tag
# ---------------------------------------------------------------------------


def test_spec_addon_231_i5_dismisses_the_named_files_and_no_other(rw):
    """SPEC-ADDON-231 I5: the tag leaves each named row and is recorded for it; a
    neighbour holding the same pending tag but not named is left alone."""
    for file_id in (FILE, OTHER_FILE, THIRD_FILE):
        rw.suggest(file_id, ["beach", "sunset"])
    core_before = rw.core.snapshot()
    rw.core.statements.clear()

    response = dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE])

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 2}
    assert rw.row(FILE) == (["sunset"], "pending")
    assert rw.row(OTHER_FILE) == (["sunset"], "pending")
    assert rw.row(THIRD_FILE) == (["beach", "sunset"], "pending")
    assert rw.rej.all() == {(FILE, "beach"), (OTHER_FILE, "beach")}
    assert rw.core.snapshot() == core_before
    assert rw.core.writes() == []


def test_spec_addon_231_i5_the_tag_is_matched_trimmed_and_case_insensitively_and_recorded_lower_case(
    rw,
):
    """SPEC-ADDON-231 I5: every spelling of the tag leaves the row; the other
    candidates keep their order and spelling."""
    rw.suggest(FILE, ["Zed", " Beach ", "alpha", "BEACH", "beach"])

    response = dismiss_tag_all(rw, "  BeAch ", [FILE])

    assert response.json() == {"status": "ok", "dismissed": 1}
    assert rw.row(FILE) == (["Zed", "alpha"], "pending")
    assert rw.rej.all() == {(FILE, "beach")}


def test_spec_addon_231_i5_the_row_is_dismissed_only_when_no_candidate_remains(rw):
    """SPEC-ADDON-231 I5."""
    rw.suggest(FILE, ["beach"])
    rw.suggest(OTHER_FILE, ["Beach", "sunset"])

    response = dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE])

    assert response.json()["dismissed"] == 2
    assert rw.row(FILE) == ([], "dismissed")
    assert rw.row(OTHER_FILE) == (["sunset"], "pending")


def test_spec_addon_231_i5_a_repeated_id_counts_once(rw):
    """SPEC-ADDON-231 item 3: repeats are allowed in the body and count once."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach"])

    response = dismiss_tag_all(rw, TAG, [FILE, FILE, OTHER_FILE, FILE])

    assert response.json() == {"status": "ok", "dismissed": 2}
    assert rw.rej.all() == {(FILE, "beach"), (OTHER_FILE, "beach")}


def test_spec_addon_231_i5_other_tags_and_other_drives_are_untouched(rw):
    """SPEC-ADDON-231 I5 and Privacy: a file of another drive holding the same tag is
    not changed, even when the request names it."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach"], drive=OTHER)
    rw.suggest(THIRD_FILE, ["sunset"])
    others = {OTHER_FILE: rw.row(OTHER_FILE), THIRD_FILE: rw.row(THIRD_FILE)}

    response = dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE, THIRD_FILE])

    assert response.json() == {"status": "ok", "dismissed": 1}
    assert rw.row(FILE) == (["sunset"], "pending")
    assert {f: rw.row(f) for f in others} == others
    assert rw.rej.all() == {(FILE, "beach")}


def test_spec_addon_231_i5_a_request_for_another_drive_changes_nothing(rw):
    """SPEC-ADDON-231 I5 and item 6: the drive comes from the header."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach"], drive=OTHER)
    rw.suggest(THIRD_FILE, ["beach"])
    before = rw.rows()

    wrong_drive = dismiss_tag_all(rw, TAG, [FILE], drive=OTHER)
    no_drive = dismiss_tag_all(rw, TAG, [FILE], drive=None)
    right_drive = dismiss_tag_all(rw, TAG, [THIRD_FILE])

    assert wrong_drive.json() == {"status": "ok", "dismissed": 0}
    assert no_drive.status_code == 400
    assert right_drive.json() == {"status": "ok", "dismissed": 1}
    after = rw.rows()
    assert {k: v for k, v in after.items() if k != THIRD_FILE} == {
        k: v for k, v in before.items() if k != THIRD_FILE
    }
    assert rw.rej.all() == {(THIRD_FILE, "beach")}


def test_spec_addon_231_i5_the_dismissed_rows_leave_the_tag_index(rw):
    """SPEC-ADDON-231 item 7: the index no longer lists a tag whose rows are dismissed."""
    rw.suggest(FILE, ["beach"])
    rw.suggest(OTHER_FILE, ["beach", "sunset"])
    assert rw.api.files(TAG).json()["file_ids"] == [FILE, OTHER_FILE]

    assert dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE]).status_code == 200

    assert rw.api.files(TAG).json()["file_ids"] == []
    assert [t["tag"] for t in rw.api.tags().json()["tags"]] == ["sunset"]


# ---------------------------------------------------------------------------
# I7: a file the list does not hold is left alone, whatever the reason
# ---------------------------------------------------------------------------

NOT_IN_THE_LIST = [
    pytest.param({"status": "dismissed"}, id="row-is-dismissed"),
    pytest.param({"active": False}, id="indexed-row-inactive"),
    pytest.param({"drive": OTHER, "core_drive": DRIVE}, id="indexed-row-of-another-drive"),
    pytest.param({"core_drive": OTHER}, id="core-row-of-another-drive"),
    pytest.param({"core": "trash"}, id="core-trash"),
    pytest.param({"core": "missing"}, id="core-missing"),
    pytest.param({"core": "absent"}, id="core-has-no-row"),
    pytest.param({"applied": ["beach"]}, id="carries-the-tag"),
    pytest.param({"applied": ["BEACH"]}, id="carries-the-tag-in-another-case"),
]


@pytest.mark.parametrize("kwargs", NOT_IN_THE_LIST)
def test_spec_addon_231_i7_a_file_the_list_does_not_hold_is_unchanged_and_not_rejected(
    rw, kwargs,
):
    """SPEC-ADDON-231 I7: the same request dismisses the file the list does hold."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach", "sunset"], **kwargs)
    target_before = rw.row(OTHER_FILE)

    response = dismiss_tag_all(rw, TAG, [OTHER_FILE, FILE])

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 1}
    assert rw.row(FILE) == (["sunset"], "pending")
    assert rw.row(OTHER_FILE) == target_before
    assert rw.rej.all() == {(FILE, "beach")}


def test_spec_addon_231_i7_a_file_with_no_suggestion_row_or_unknown_to_the_index_is_unchanged(rw):
    """SPEC-ADDON-231 I7."""
    rw.suggest(FILE, ["beach"])
    rw.index.add_file(OTHER_FILE, drive=DRIVE, mime_type="text/markdown")
    rw.core.add_file(OTHER_FILE, DRIVE)

    response = dismiss_tag_all(rw, TAG, [OTHER_FILE, "f00000000999", FILE])

    assert response.json() == {"status": "ok", "dismissed": 1}
    assert rw.rows().keys() == {FILE}
    assert rw.rej.all() == {(FILE, "beach")}


@pytest.mark.parametrize(
    ("tag", "accepted"),
    [
        pytest.param("a/b", False, id="slash"),
        pytest.param("tag with spaces", False, id="spaces"),
        pytest.param("あ" * 31, False, id="31-characters"),
        pytest.param("あ" * 30, True, id="30-characters"),
        pytest.param("x" * 30, True, id="30-ascii"),
        pytest.param("x" * 31, False, id="31-ascii"),
        pytest.param("sea_side-1", True, id="underscore-and-hyphen"),
    ],
)
def test_spec_addon_231_i7_a_tag_savefiletags_does_not_accept_dismisses_nothing(
    rw, tag, accepted,
):
    """SPEC-ADDON-231 I7: the list endpoints never list such a tag, so no file holds it.
    The boundary is 30 UTF-16 units, as ``saveFileTags`` counts them."""
    rw.suggest(FILE, [tag, "sunset"])

    response = dismiss_tag_all(rw, tag, [FILE])

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 1 if accepted else 0}
    if accepted:
        assert rw.row(FILE) == (["sunset"], "pending")
        assert rw.rej.all() == {(FILE, tag.lower())}
    else:
        assert rw.row(FILE) == ([tag, "sunset"], "pending")
        assert rw.rej.all() == set()


def test_spec_addon_231_i7_a_repeat_of_the_request_changes_nothing(rw):
    """SPEC-ADDON-231 I7 and Failure cases: the retry of a lost response answers 0."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach"])

    first = dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE])
    after_first = (rw.rows(), rw.rej.all())
    second = dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE])

    assert first.json() == {"status": "ok", "dismissed": 2}
    assert second.status_code == 200
    assert second.json() == {"status": "ok", "dismissed": 0}
    assert (rw.rows(), rw.rej.all()) == after_first


def test_spec_addon_231_i7_a_tag_no_pending_file_lists_dismisses_nothing(rw):
    """SPEC-ADDON-231 I7."""
    rw.suggest(FILE, ["sunset"])
    before = rw.rows()

    response = dismiss_tag_all(rw, "never-suggested", [FILE])

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 0}
    assert rw.rows() == before
    assert rw.rej.all() == set()


def test_spec_addon_231_item_3_an_empty_list_answers_zero_and_changes_nothing(rw):
    """SPEC-ADDON-231 item 3."""
    rw.suggest(FILE, ["beach"])
    before = rw.rows()

    response = dismiss_tag_all(rw, TAG, [])

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 0}
    assert rw.rows() == before
    assert rw.rej.all() == set()


# ---------------------------------------------------------------------------
# The whole list, not the 10,000 the files endpoint returns; the body limit
# ---------------------------------------------------------------------------


def test_spec_addon_231_item_3_the_server_checks_the_whole_list_not_the_first_10000(rw):
    """SPEC-ADDON-231 item 3: the files endpoint returns 10,000 of a longer list; a
    request naming the files beyond them still dismisses them."""
    made = rw.bulk(10002, TAG)
    beyond = sorted(made)[10000:]
    assert rw.api.files(TAG).json()["file_ids"] == sorted(made)[:10000]

    response = dismiss_tag_all(rw, TAG, beyond)

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 2}
    assert {f for f, (_tags, status) in rw.rows().items() if status == "dismissed"} == set(beyond)
    assert rw.rej.all() == {(f, TAG) for f in beyond}


def test_spec_addon_231_item_3_ten_thousand_ids_are_accepted_in_one_request(rw):
    """SPEC-ADDON-231 item 3 and item 10: the boundary, in one write transaction."""
    made = rw.bulk(10000, TAG)

    response = dismiss_tag_all(rw, TAG, made)

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 10000}
    assert {status for _tags, status in rw.rows().values()} == {"dismissed"}
    assert len(rw.rej.all()) == 10000


def test_spec_addon_231_item_3_more_than_ten_thousand_entries_is_422_and_changes_nothing(rw):
    """SPEC-ADDON-231 item 3: repeats count toward the limit."""
    rw.suggest(FILE, ["beach"])
    before = rw.rows()

    distinct = dismiss_tag_all(rw, TAG, [FILE] + _files(10000))
    repeats = dismiss_tag_all(rw, TAG, [FILE] * 10001)

    assert distinct.status_code == 422
    assert repeats.status_code == 422
    assert rw.rows() == before
    assert rw.rej.all() == set()


def test_spec_addon_231_item_3_ten_thousand_repeats_of_one_id_are_accepted(rw):
    """SPEC-ADDON-231 item 3: the limit is on entries, repeats included, not on ids."""
    rw.suggest(FILE, ["beach"])

    response = dismiss_tag_all(rw, TAG, [FILE] * 10000)

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 1}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"file_ids": [FILE]}, id="no-tag"),
        pytest.param({"tag": TAG}, id="no-file-ids"),
        pytest.param({"tag": TAG, "file_ids": FILE}, id="file-ids-not-a-list"),
        pytest.param({"tag": TAG, "file_ids": [1, 2]}, id="file-ids-not-strings"),
        pytest.param({"tag": 5, "file_ids": [FILE]}, id="tag-not-a-string"),
    ],
)
def test_spec_addon_231_item_3_a_malformed_body_is_422_and_changes_nothing(rw, body):
    """SPEC-ADDON-231 item 3."""
    rw.suggest(FILE, ["beach"])
    before = rw.rows()

    response = rw.client.post(
        "/suggested-tag-index/dismiss-tag", json=body, headers={"X-Lit-Drive": DRIVE},
    )

    assert response.status_code == 422
    assert rw.rows() == before
    assert rw.rej.all() == set()


# ---------------------------------------------------------------------------
# I10: the feature gate
# ---------------------------------------------------------------------------


def test_spec_addon_231_i10_auto_tags_off_answers_400_and_writes_nothing(rw):
    """SPEC-ADDON-231 I10 and Failure cases: as per-tag Dismiss does."""
    rw.suggest(FILE, ["beach", "sunset"])
    before = rw.rows()
    rw.set_auto_tags("false")

    response = dismiss_tag_all(rw, TAG, [FILE])

    assert response.status_code == 400
    assert rw.rows() == before
    assert rw.rej.all() == set()


def test_spec_addon_231_i10_body_validation_comes_before_the_feature_gate(rw):
    """SPEC-ADDON-231 I10: with auto tags off, more than 10,000 entries is 422, not 400."""
    rw.suggest(FILE, ["beach"])
    rw.set_auto_tags("false")

    oversize = dismiss_tag_all(rw, TAG, _files(10001))
    valid = dismiss_tag_all(rw, TAG, [FILE])

    assert oversize.status_code == 422
    assert valid.status_code == 400


@pytest.mark.parametrize("mode", ["manual", "on_index"])
def test_spec_addon_231_i10_every_enabled_auto_tags_mode_dismisses(rw, mode):
    """SPEC-ADDON-231 I10: only ``"false"`` closes the route."""
    rw.suggest(FILE, ["beach"])
    rw.set_auto_tags(mode)

    assert dismiss_tag_all(rw, TAG, [FILE]).json() == {"status": "ok", "dismissed": 1}


# ---------------------------------------------------------------------------
# I6: all or nothing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["raises", "tables-missing"])
def test_spec_addon_231_i6_an_unreadable_core_answers_503_and_writes_nothing(
    rw, caplog, mode,
):
    """SPEC-ADDON-231 I6 and item 8: the list cannot be built, so nothing is dismissed,
    and the warning carries the traceback."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach"])
    before = rw.rows()
    rw.core.mode = mode
    caplog.set_level(logging.WARNING)

    response = dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE])

    assert response.status_code == 503
    assert rw.rows() == before
    assert rw.rej.all() == set()
    assert _traced_warnings(caplog)


FAILURES = ["the row write", "the record insert"]


@pytest.mark.parametrize("failing", FAILURES)
@pytest.mark.parametrize("position", [0, 1, 2])
def test_spec_addon_231_i6_a_failed_write_leaves_every_row_and_record_as_it_was(
    rw, caplog, failing, position,
):
    """SPEC-ADDON-231 I6 and item 8: the write fails on one file of three, whichever
    the server reaches first or last, and the others' changes are rolled back too."""
    names = [FILE, OTHER_FILE, THIRD_FILE]
    for file_id in names:
        rw.suggest(file_id, ["beach", "sunset"])
    other = "f00000000009"
    rw.suggest(other, ["control"])
    rw.rej.add(other, "control")
    victim = names[position]
    if failing == "the row write":
        rw.index.sql(
            "CREATE TRIGGER injected_one_row_failure BEFORE UPDATE ON suggested_tags "
            f"WHEN NEW.file_id = '{victim}' BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )
    else:
        rw.index.sql(
            "CREATE TRIGGER injected_one_record_failure BEFORE INSERT ON rejected_tags "
            f"WHEN NEW.file_id = '{victim}' BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )
    before = rw.rows()
    caplog.set_level(logging.WARNING)

    response = dismiss_tag_all(rw, TAG, names)

    assert response.status_code == 500
    assert rw.rows() == before
    assert rw.rej.all() == {(other, "control")}
    assert _traced_warnings(caplog)


def test_spec_addon_231_i6_a_missing_rejection_table_leaves_the_rows_as_they_were(
    rw, caplog,
):
    """SPEC-ADDON-231 I6: an older database without ``rejected_tags`` fails the whole
    request rather than dismissing without recording."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.suggest(OTHER_FILE, ["beach"])
    before = rw.rows()
    rw.rej.drop_table()
    caplog.set_level(logging.WARNING)

    response = dismiss_tag_all(rw, TAG, [FILE, OTHER_FILE])

    assert response.status_code == 500
    assert rw.rows() == before
    assert _traced_warnings(caplog)


def test_spec_addon_231_i6_a_request_that_matches_no_file_writes_no_record_and_answers_zero(
    rw,
):
    """SPEC-ADDON-231 I6 with I7: a request that matches no file records nothing, so
    it answers 0 even when every record insert would fail."""
    rw.suggest(FILE, ["sunset"])
    rw.rej.fail_inserts()

    response = dismiss_tag_all(rw, TAG, [FILE])

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "dismissed": 0}


def test_spec_addon_231_i6_the_failed_request_can_be_repeated_once_the_fault_is_gone(rw):
    """SPEC-ADDON-231 I6 and Failure cases: nothing was recorded, so the retry dismisses."""
    rw.suggest(FILE, ["beach", "sunset"])
    rw.index.sql(
        "CREATE TRIGGER injected_failure BEFORE INSERT ON rejected_tags "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )
    assert dismiss_tag_all(rw, TAG, [FILE]).status_code == 500
    rw.index.sql("DROP TRIGGER injected_failure")

    retry = dismiss_tag_all(rw, TAG, [FILE])

    assert retry.json() == {"status": "ok", "dismissed": 1}
    assert rw.row(FILE) == (["sunset"], "pending")
    assert rw.rej.all() == {(FILE, "beach")}
