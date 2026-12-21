"""SPEC-ADDON-227: the k-NN channel treats a similar file's rejection as a vote against
the tag. Invariants I6 to I8 (and I9, shared with SPEC-ADDON-226).

The vote is checked on ``recommend_tags_by_similarity`` with the same seams
``test_tag_knn`` stubs (the neighbour lookup, the neighbours' tags, the query vector), so
every similarity is stated and no distance-to-similarity mapping is assumed. The
rejections are always real ``rejected_tags`` rows. Which files count as neighbours (I7) is
checked on the real partitioned vector tables instead.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from app.workers import tag_knn
from tests.ai_tag_index_db import DRIVE, OTHER, world  # noqa: F401
from tests.ai_tag_rejection_db import rw, warnings_naming  # noqa: F401
from tests.vec_partition_db import at_distance, search_index, unit  # noqa: F401

SOURCE = "src-file-77"
VOTE_DRIVE = "drive-xyz"


def vote(monkeypatch, rw, *, neighbours, tags, rejects=None, **kwargs):
    """Run the channel for ``SOURCE`` with stated neighbours, tags and rejections.

    ``rejects`` maps a file id to the tags it rejected, written as ``rejected_tags`` rows.
    """
    monkeypatch.setattr(
        tag_knn, "_average_clip_vector",
        lambda fid, vectors=None: np.array([1.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(tag_knn, "_query_nearest_file_ids", lambda q, src, k, drive: neighbours)
    monkeypatch.setattr(tag_knn, "_load_tags_for_files", lambda ids, drive: tags)
    for file_id, rejected in (rejects or {}).items():
        for tag in rejected:
            rw.rej.add(file_id, tag)
    kwargs.setdefault("min_support", 1)
    kwargs.setdefault("top_tags", 10)
    return tag_knn.recommend_tags_by_similarity(SOURCE, drive=VOTE_DRIVE, **kwargs)


def scored(result):
    return [(tag, pytest.approx(score, abs=1e-6)) for tag, score in result]


# ---------------------------------------------------------------------------
# I6: the vote
# ---------------------------------------------------------------------------

VOTES = [
    pytest.param(
        [("a", 0.9), ("b", 0.8), ("c", 0.7)],
        {"a": ["x", "y"]},
        {"b": ["x"], "c": ["x"]},
        {},
        [("y", 0.9)],
        id="rejecters-outnumber-carriers-drops-the-tag",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.5), ("c", 0.3), ("d", 0.2)],
        {"a": ["x"], "b": ["x"]},
        {"c": ["x"], "d": ["x"]},
        {},
        [("x", 0.9)],
        id="a-tie-keeps-the-tag-and-subtracts-the-rejecters",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.4)],
        {"a": ["x"], "b": ["x"], "c": ["x"]},
        {"d": ["x"]},
        {},
        [("x", 2.0)],
        id="fewer-rejecters-lower-the-score",
    ),
    pytest.param(
        [("a", 0.5), ("b", 0.5)],
        {"a": ["x", "y"]},
        {"b": ["x"]},
        {},
        [("y", 0.5)],
        id="a-score-of-exactly-zero-is-not-recommended",
    ),
    pytest.param(
        [("a", 0.2), ("b", 0.6)],
        {"a": ["x", "y"]},
        {"b": ["x"]},
        {},
        [("y", 0.2)],
        id="a-negative-score-is-not-recommended",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.8), ("c", 0.5)],
        {"a": ["p"], "b": ["q"]},
        {"c": ["p"]},
        {"top_tags": 1},
        [("q", 0.8)],
        id="ranked-by-the-lowered-score-before-the-cut",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.8), ("c", 0.5)],
        {"a": ["p"], "b": ["q"]},
        {"c": ["p"]},
        {"top_tags": 2},
        [("q", 0.8), ("p", 0.4)],
        id="the-lowered-tag-keeps-its-place-below-when-room-is-left",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.8), ("c", 0.3)],
        {"a": ["x", "y"], "b": ["x"]},
        {"c": ["x"]},
        {"min_support": 2},
        [("x", 1.4)],
        id="min-support-counts-carriers-only",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.8), ("c", 0.3), ("d", 0.2), ("e", 0.1)],
        {"a": ["x"], "b": ["x"]},
        {"c": ["x"], "d": ["x"], "e": ["x"]},
        {"min_support": 2},
        [],
        id="at-min-support-three-rejecters-outnumber-two-carriers",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.8), ("c", 0.7)],
        {"a": ["Foo"], "b": ["foo"], "c": ["bar"]},
        {"c": ["foo"]},
        {},
        [("bar", 0.7), ("Foo", 0.2), ("foo", 0.1)],
        id="every-spelling-entry-is-voted-against-by-the-lower-case-rejection",
    ),
    pytest.param(
        [("a", 0.9), ("c", 0.7)],
        {"a": ["Foo"], "c": ["FOO"]},
        {"c": ["foo"]},
        {},
        [("Foo", 0.9), ("FOO", 0.7)],
        id="a-neighbour-listing-another-spelling-is-not-a-rejecter",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.5)],
        {"a": ["foo"], "b": ["x"]},
        {"a": ["foo"]},
        {},
        [("foo", 0.9), ("x", 0.5)],
        id="a-carrier-that-also-rejected-it-is-not-a-rejecter",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.6)],
        {"a": ["BEACH"], "b": ["z"]},
        {"b": ["beach"]},
        {},
        [("z", 0.6), ("BEACH", 0.3)],
        id="the-lower-case-record-matches-an-upper-case-entry",
    ),
    pytest.param(
        [("a", 0.9), ("b", 0.4)],
        {"a": ["x"]},
        {"b": ["ghost"]},
        {},
        [("x", 0.9)],
        id="a-rejection-of-a-tag-no-neighbour-carries-changes-nothing",
    ),
]


@pytest.mark.parametrize(("neighbours", "tags", "rejects", "options", "expected"), VOTES)
def test_a_neighbours_rejection_is_a_vote_against_the_tag(
    monkeypatch, rw, neighbours, tags, rejects, options, expected,
):
    """SPEC-ADDON-227 I6."""
    result = vote(
        monkeypatch, rw, neighbours=neighbours, tags=tags, rejects=rejects, **options,
    )

    assert scored(result) == expected


def test_rejections_that_cannot_be_read_leave_the_channel_empty_and_warn(
    monkeypatch, rw, caplog,
):
    """SPEC-ADDON-227 I6: no tags as if there were no rejections; one warning with the
    file id or the drive. With the table present the same call recommends the tag."""
    neighbours = [("a", 0.9), ("b", 0.8)]
    tags = {"a": ["x"], "b": ["x"]}
    assert scored(vote(monkeypatch, rw, neighbours=neighbours, tags=tags)) == [("x", 1.7)]

    rw.rej.drop_table()
    caplog.set_level(logging.WARNING)
    result = vote(monkeypatch, rw, neighbours=neighbours, tags=tags)

    assert result == []
    assert warnings_naming(caplog, SOURCE, VOTE_DRIVE)


# ---------------------------------------------------------------------------
# I8: nothing changes without rejections
# ---------------------------------------------------------------------------

AS_BEFORE = [
    ([("a", 0.9), ("b", 0.5)], {"a": ["料理", "和食"], "b": ["料理", "レシピ"]},
     [("料理", 1.4), ("和食", 0.9), ("レシピ", 0.5)]),
]


@pytest.mark.parametrize(("neighbours", "tags", "expected"), AS_BEFORE)
def test_without_a_neighbour_rejection_the_scores_and_order_are_unchanged(
    monkeypatch, rw, neighbours, tags, expected,
):
    """SPEC-ADDON-227 I8: rejections of files that are not neighbours do not count."""
    result = vote(
        monkeypatch, rw, neighbours=neighbours, tags=tags,
        rejects={"not-a-neighbour": ["料理", "和食"]},
    )

    assert scored(result) == expected


def test_rejections_are_read_once_and_only_when_a_neighbour_carries_a_tag(
    monkeypatch, rw, caplog,
):
    """SPEC-ADDON-227 I8 and Non-functional: one read of the neighbours' rows; with no
    carried tag the channel returns early without reading, and without a warning."""
    log = rw.statements()
    try:
        carried = vote(
            monkeypatch, rw, neighbours=[("a", 0.9), ("b", 0.8)],
            tags={"a": ["x"], "b": ["x"]},
        )
        reads_when_carried = len(log.reads_of("rejected_tags"))
        caplog.set_level(logging.WARNING)
        rw.rej.drop_table()
        log.sql.clear()
        early = vote(monkeypatch, rw, neighbours=[("a", 0.9), ("b", 0.8)], tags={})
        reads_when_not = len(log.reads_of("rejected_tags"))
    finally:
        log.stop()

    assert scored(carried) == [("x", 1.7)]
    assert reads_when_carried == 1
    assert early == []
    assert reads_when_not == 0
    assert warnings_naming(caplog, SOURCE, VOTE_DRIVE) == []


# ---------------------------------------------------------------------------
# I7: who counts as a neighbour
# ---------------------------------------------------------------------------


def _drive_with_decoys(rw):
    """``src`` and two in-drive neighbours (k = 2), plus files that must not count."""
    dim = rw.index.dim("vec_clip")
    clip = "clip_thumbnail"
    rw.index.add_many([
        ("src", DRIVE, True, "e00", clip, "vec_clip", unit(dim, 0)),
        ("n1", DRIVE, True, "e01", clip, "vec_clip", at_distance(dim, 0.30, 1)),
        ("n2", DRIVE, True, "e02", clip, "vec_clip", at_distance(dim, 0.40, 2)),
        ("ob1", OTHER, True, "e03", clip, "vec_clip", at_distance(dim, 0.10, 3)),
        ("ob2", OTHER, True, "e04", clip, "vec_clip", at_distance(dim, 0.12, 4)),
        ("in1", DRIVE, False, "e05", clip, "vec_clip", at_distance(dim, 0.14, 5)),
        ("in2", DRIVE, False, "e06", clip, "vec_clip", at_distance(dim, 0.16, 6)),
        ("far1", DRIVE, True, "e07", clip, "vec_clip", at_distance(dim, 0.60, 7)),
        ("far2", DRIVE, True, "e08", clip, "vec_clip", at_distance(dim, 0.62, 8)),
    ])
    for file_id, drive in [
        ("src", DRIVE), ("n1", DRIVE), ("n2", DRIVE), ("ob1", OTHER), ("ob2", OTHER),
        ("in1", DRIVE), ("in2", DRIVE), ("far1", DRIVE), ("far2", DRIVE),
    ]:
        rw.core.add_file(file_id, drive)
    rw.core.apply_tag("n1", "x")
    rw.core.apply_tag("n2", "y")
    return dim


def _channel(rw, dim):
    return tag_knn.recommend_tags_by_similarity(
        "src", drive=DRIVE, k_neighbors=2, min_support=1, vectors=[unit(dim, 0)],
    )


@pytest.mark.parametrize(
    ("kind", "rejecters"),
    [
        ("another drive", ["ob1", "ob2"]),
        ("an inactive file", ["in1", "in2"]),
        ("the file itself", ["src"]),
        ("a file beyond the k nearest", ["far1", "far2"]),
    ],
)
def test_only_rejections_of_the_k_nearest_active_files_of_the_drive_count(rw, kind, rejecters):
    """SPEC-ADDON-227 I7. A real neighbour that rejects the tag is the control: the
    channel does read rejections, and only those of the neighbours move the vote."""
    dim = _drive_with_decoys(rw)
    baseline = _channel(rw, dim)
    assert {tag for tag, _ in baseline} == {"x", "y"}

    for file_id in rejecters:
        rw.rej.add(file_id, "x")
    unchanged = _channel(rw, dim)
    rw.rej.add("n2", "x")
    moved = _channel(rw, dim)

    assert unchanged == scored(baseline), kind
    assert dict(moved).get("x", 0.0) < dict(baseline)["x"]
    assert dict(moved)["y"] == pytest.approx(dict(baseline)["y"])
