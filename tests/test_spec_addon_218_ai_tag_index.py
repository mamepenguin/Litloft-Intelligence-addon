"""SPEC-ADDON-218: the AI tag index, read side.

``GET /suggested-tag-index/tags`` lists the pending suggested tags of one drive with the
number of files each is suggested for; ``GET /suggested-tag-index/files`` lists the ids
behind one tag. Invariants I1 to I5, I13 and I16 of SPEC-ADDON-218 to 220 are held here.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from tests.ai_tag_index_db import DRIVE, OTHER, world  # noqa: F401
from tests.search_endpoint_db import statements  # noqa: F401
from tests.vec_partition_db import search_index  # noqa: F401

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "ai_tag_validity_cases.json").read_text(
        encoding="utf-8"
    )
)


def rows(response) -> list[tuple[str, int]]:
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    return [(r["tag"], r["count"]) for r in body["tags"]]


def ids(response) -> list[str]:
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["total"] == len(body["file_ids"])
    return body["file_ids"]


def test_counts_distinct_files_most_files_first_then_name(world):
    """SPEC-ADDON-218 item 2 and I16."""
    world.suggest("f00000000001", ["beach", "sunset", "alpha"])
    world.suggest("f00000000002", ["beach", "sunset"])
    world.suggest("f00000000003", ["beach"])
    world.suggest("f00000000004", ["zeta", "mid"])
    world.suggest("f00000000005", ["zeta"])

    response = world.api.tags()

    assert rows(response) == [
        ("beach", 3), ("sunset", 2), ("zeta", 2), ("alpha", 1), ("mid", 1),
    ]
    assert response.json()["total_tags"] == 5


def test_each_drive_sees_only_its_own_files(world):
    """SPEC-ADDON-218 item 1 and I1: the drive of the request bounds every count."""
    world.suggest("f00000000001", ["shared", "mine"])
    world.suggest("f00000000002", ["shared"], drive=OTHER)
    world.suggest("f00000000003", ["theirs"], drive=OTHER)

    assert rows(world.api.tags(drive=DRIVE)) == [("mine", 1), ("shared", 1)]
    assert rows(world.api.tags(drive=OTHER)) == [("shared", 1), ("theirs", 1)]
    assert ids(world.api.files("shared", drive=DRIVE)) == ["f00000000001"]
    assert ids(world.api.files("shared", drive=OTHER)) == ["f00000000002"]
    assert ids(world.api.files("theirs", drive=DRIVE)) == []


def test_only_files_core_holds_in_the_drive_are_counted(world):
    """SPEC-ADDON-218 item 4 and I1: trash, missing, another drive and unknown to core."""
    world.suggest("f00000000001", ["kept"])
    world.suggest("f00000000002", ["in-trash"], core="trash")
    world.suggest("f00000000003", ["went-missing"], core="missing")
    world.suggest("f00000000004", ["unknown-to-core"], core="absent")
    world.suggest("f00000000005", ["core-says-elsewhere"], core_drive=OTHER)
    world.suggest("f00000000006", ["not-active-in-index"], active=False)

    assert rows(world.api.tags()) == [("kept", 1)]
    assert ids(world.api.files("kept")) == ["f00000000001"]
    for gone in (
        "in-trash", "went-missing", "unknown-to-core", "core-says-elsewhere",
        "not-active-in-index",
    ):
        assert ids(world.api.files(gone)) == [], gone


def test_a_tag_applied_under_another_tags_drive_column_is_still_applied(world):
    """SPEC-ADDON-218 item 4 and I1, I2: applied tags are read by ``files.drive``."""
    world.suggest("f00000000001", ["beach"], applied=["beach"], applied_tags_drive=OTHER)
    world.suggest("f00000000002", ["beach"])

    assert rows(world.api.tags()) == [("beach", 1)]
    assert ids(world.api.files("beach")) == ["f00000000002"]


def test_candidates_that_are_dismissed_applied_or_unreadable_are_not_counted(world):
    """SPEC-ADDON-218 I2, and the unparseable ``tags`` JSON of Checked, no action."""
    world.suggest("f00000000001", ["pending-one"])
    world.suggest("f00000000002", ["whole-row-dismissed"], status="dismissed")
    world.suggest("f00000000003", ["Applied", "still-pending"], applied=["applied"])
    world.suggest("f00000000004", ["another"], applied=["Another"])
    world.suggest("f00000000005", "this is not json")

    assert rows(world.api.tags()) == [("pending-one", 1), ("still-pending", 1)]
    assert ids(world.api.files("whole-row-dismissed")) == []
    assert ids(world.api.files("applied")) == []
    assert ids(world.api.files("another")) == []
    assert ids(world.api.files("still-pending")) == ["f00000000003"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_only_tags_the_save_path_accepts_are_counted(world, case):
    """SPEC-ADDON-218 I2: the shared validity case table."""
    world.suggest("f00000000001", ["anchor"])
    world.suggest("f00000000002", [case["tag"]])

    listed = [tag for tag, _ in rows(world.api.tags())]

    if case["valid"]:
        assert sorted(listed) == sorted(["anchor", case["tag"]])
        assert ids(world.api.files(case["tag"])) == ["f00000000002"]
    else:
        assert listed == ["anchor"]
        if case["tag"]:
            assert ids(world.api.files(case["tag"])) == []


def test_spellings_that_differ_in_case_are_one_row_of_distinct_files(world):
    """SPEC-ADDON-218 item 2 and I3."""
    world.suggest("f00000000001", ["Foo"])
    world.suggest("f00000000002", ["Foo"])
    world.suggest("f00000000003", ["foo"])
    world.suggest("f00000000004", ["Foo", "foo"])

    assert rows(world.api.tags()) == [("Foo", 4)]
    for spelling in ("foo", "FOO", "fOO"):
        assert ids(world.api.files(spelling)) == [
            "f00000000001", "f00000000002", "f00000000003", "f00000000004",
        ], spelling


def test_a_tag_is_identified_after_trimming(world):
    """SPEC-ADDON-218 item 2: ``"Foo"`` and ``" foo "`` are one row."""
    world.suggest("f00000000001", ["foo"])
    world.suggest("f00000000002", [" foo "])

    assert rows(world.api.tags()) == [("foo", 2)]


def test_search_matches_by_case_insensitive_substring_over_all_tags(world):
    """SPEC-ADDON-218 item 2 and I16."""
    world.suggest("f00000000001", ["Beachball", "seabeast", "other"])
    world.suggest("f00000000002", ["Beachball"])

    found = rows(world.api.tags(q="EA"))

    assert found == [("Beachball", 2), ("seabeast", 1)]
    assert rows(world.api.tags(q="nothing-like-this")) == []


def test_the_list_holds_a_thousand_rows_and_a_search_finds_the_rest(world):
    """SPEC-ADDON-218 item 2, I16."""
    world.suggest("f00000000001", [f"a{n:04d}" for n in range(1001)])

    listed = world.api.tags()

    body = listed.json()
    assert listed.status_code == 200
    assert body["total_tags"] == 1001
    assert [r["tag"] for r in body["tags"]] == [f"a{n:04d}" for n in range(1000)]
    assert rows(world.api.tags(q="A1000")) == [("a1000", 1)]


def test_the_ids_come_in_file_id_order(world):
    """SPEC-ADDON-218 item 3."""
    for file_id in ("f00000000030", "f00000000010", "f00000000020"):
        world.suggest(file_id, ["beach"])

    assert ids(world.api.files("beach")) == [
        "f00000000010", "f00000000020", "f00000000030",
    ]


def test_ids_stop_at_ten_thousand_and_the_total_stays_exact(world):
    """SPEC-ADDON-218 item 3 and section 10."""
    made = world.bulk(10002, "beach")

    body = world.api.files("beach").json()

    assert body["available"] is True
    assert body["total"] == 10002
    assert body["file_ids"] == sorted(made)[:10000]


def test_a_tag_with_no_remaining_files_answers_an_empty_list_not_an_error(world):
    """SPEC-ADDON-218 section 2: ``?tag=`` typed by hand."""
    world.suggest("f00000000001", ["beach"])

    body = world.api.files("nothing-here").json()

    assert body["available"] is True
    assert body["total"] == 0
    assert body["file_ids"] == []
    assert ids(world.api.files("beach")) == ["f00000000001"]


@pytest.mark.parametrize("failure", ["raises", "no_table"])
@pytest.mark.parametrize("endpoint", ["tags", "files"])
def test_an_unreadable_core_answers_503_and_no_list(world, caplog, failure, endpoint):
    """SPEC-ADDON-218 section 2 and I4: never treat applied tags as pending."""
    world.suggest("f00000000001", ["beach"], applied=["beach"])
    world.suggest("f00000000002", ["beach"])
    call = world.api.tags if endpoint == "tags" else (lambda: world.api.files("beach"))
    assert call().status_code == 200

    world.core.mode = failure
    with caplog.at_level(logging.WARNING):
        response = call()

    assert response.status_code == 503
    body = response.json()
    for leaked in ("tags", "file_ids", "total", "total_tags", "count"):
        assert leaked not in body
    assert any(
        r.levelno >= logging.WARNING and DRIVE in r.getMessage() for r in caplog.records
    )


def test_with_auto_tags_off_the_read_endpoints_say_unavailable(world):
    """SPEC-ADDON-218 section 6 and I13."""
    world.suggest("f00000000001", ["beach"])
    assert rows(world.api.tags()) == [("beach", 1)]

    world.set_auto_tags("false")

    assert world.api.tags().json() == {"available": False}
    assert world.api.files("beach").json() == {"available": False}
    world.set_auto_tags("on_index")
    assert rows(world.api.tags()) == [("beach", 1)]


def test_reading_writes_nothing_anywhere(world, statements):  # noqa: F811
    """SPEC-ADDON-218 I5: opening, searching and choosing change no store."""
    world.suggest("f00000000001", ["beach", "sunset"], applied=["sunset"])
    world.suggest("f00000000002", ["beach"])
    before_rows = world.rows()
    before_core = world.core.snapshot()
    statements.reset()
    world.core.statements.clear()

    assert rows(world.api.tags()) == [("beach", 2)]
    assert rows(world.api.tags(q="bea")) == [("beach", 2)]
    assert ids(world.api.files("beach")) == ["f00000000001", "f00000000002"]

    assert statements.writes() == []
    assert world.core.writes() == []
    assert world.rows() == before_rows
    assert world.core.snapshot() == before_core


def test_a_candidate_no_encoder_can_hold_is_not_a_tag():
    from app.routers.suggested_tag_index import valid_tag

    assert valid_tag("\ud800") is False
    assert valid_tag("a\udfffb") is False
