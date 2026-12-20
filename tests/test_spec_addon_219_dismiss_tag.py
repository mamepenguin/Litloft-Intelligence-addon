"""SPEC-ADDON-219: ``POST /suggested-tag-index/dismiss``.

Dismissing removes one candidate from one file's ``suggested_tags`` row. Invariants I12
and I13 of SPEC-ADDON-218 to 220 are held here.
"""

from __future__ import annotations

import pytest

from tests.ai_tag_index_db import DRIVE, OTHER, world  # noqa: F401
from tests.vec_partition_db import search_index  # noqa: F401

FILE = "f00000000001"
OTHER_FILE = "f00000000002"


def listed(world) -> list[tuple[str, int]]:
    response = world.api.tags()
    assert response.status_code == 200, response.text
    return [(r["tag"], r["count"]) for r in response.json()["tags"]]


def test_dismiss_removes_only_that_tag_ignoring_case_and_keeps_the_rest(world):
    """SPEC-ADDON-219 item 4 and I12."""
    world.suggest(FILE, ["Beach", "sunset"])
    world.suggest(OTHER_FILE, ["Beach"])

    response = world.api.dismiss(FILE, "beach")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert world.row(FILE) == (["sunset"], "pending")
    assert world.row(OTHER_FILE) == (["Beach"], "pending")
    assert listed(world) == [("Beach", 1), ("sunset", 1)]
    assert world.api.files("beach").json()["file_ids"] == [OTHER_FILE]


def test_dismissing_the_last_candidate_marks_the_row_dismissed(world):
    """SPEC-ADDON-219 section 3 and I12."""
    world.suggest(FILE, ["beach", "sunset"])
    world.suggest(OTHER_FILE, ["beach"])

    assert world.api.dismiss(FILE, "beach").status_code == 200
    assert world.row(FILE) == (["sunset"], "pending")
    assert world.api.dismiss(FILE, "sunset").status_code == 200

    assert world.row(FILE) == ([], "dismissed")
    assert listed(world) == [("beach", 1)]
    assert world.row(OTHER_FILE) == (["beach"], "pending")


def test_dismissing_a_tag_that_is_not_there_succeeds_and_changes_nothing(world):
    """SPEC-ADDON-219 section 2 and I12."""
    world.suggest(FILE, ["beach"])
    assert world.api.dismiss(FILE, "beach").status_code == 200
    world.suggest(OTHER_FILE, ["sunset"])
    before = world.rows()

    absent = world.api.dismiss(OTHER_FILE, "never-suggested")
    again = world.api.dismiss(FILE, "beach")

    assert absent.status_code == 200 and absent.json() == {"status": "ok"}
    assert again.status_code == 200 and again.json() == {"status": "ok"}
    assert world.rows() == before


def test_dismissing_from_a_row_dismissed_as_a_whole_leaves_it_dismissed(world):
    """SPEC-ADDON-219 section 3."""
    world.suggest(FILE, ["beach"])
    world.suggest(OTHER_FILE, ["sunset"], status="dismissed")
    assert world.api.dismiss(FILE, "beach").status_code == 200

    response = world.api.dismiss(OTHER_FILE, "sunset")

    assert response.status_code == 200
    assert world.row(OTHER_FILE)[1] == "dismissed"


@pytest.mark.parametrize(
    "case",
    ["file of another drive", "file not active in the index", "file with no row",
     "file the index never saw"],
)
def test_dismiss_answers_404_unless_the_file_is_an_active_indexed_file_of_the_drive(
    world, case,
):
    """SPEC-ADDON-219 section 6 and I12."""
    world.suggest(FILE, ["beach", "sunset"])
    assert world.api.dismiss(FILE, "beach").status_code == 200
    target = "f00000000099"
    if case == "file of another drive":
        world.suggest(target, ["beach"], drive=OTHER)
    elif case == "file not active in the index":
        world.suggest(target, ["beach"], active=False)
    elif case == "file with no row":
        world.index.add_file(target, drive=DRIVE, mime_type="text/markdown")
    before = world.rows()

    response = world.api.dismiss(target, "beach")

    assert response.status_code == 404
    assert world.rows() == before


def test_dismiss_changes_nothing_in_core(world):
    """SPEC-ADDON-219 section 4 and I12."""
    world.suggest(FILE, ["beach", "sunset"], applied=["sunset"])
    before = world.core.snapshot()
    world.core.statements.clear()

    assert world.api.dismiss(FILE, "beach").status_code == 200

    assert world.row(FILE) == (["sunset"], "pending")
    assert world.core.snapshot() == before
    assert world.core.writes() == []


def test_with_auto_tags_off_dismiss_answers_400_and_writes_nothing(world):
    """SPEC-ADDON-219 section 6 and I13."""
    world.suggest(FILE, ["beach", "sunset"])
    world.suggest(OTHER_FILE, ["beach"])
    assert world.api.dismiss(OTHER_FILE, "beach").status_code == 200
    before = world.rows()

    world.set_auto_tags("false")
    response = world.api.dismiss(FILE, "beach")

    assert response.status_code == 400
    assert world.rows() == before
