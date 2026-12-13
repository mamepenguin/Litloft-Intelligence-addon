"""SPEC-ADDON-208: concurrent frame KNNs for the same database, drive and query
vector share one frame-table query, and every caller gets the rows today's KNN at
its own ``k`` gives.

Frames go straight into the frame table; ``frame_knn`` reads only that table.
"""

from __future__ import annotations

import numpy as np
import pytest

import app.vec_partition as vec_partition
from tests.clip_drive_db import HOME, OTHER
from tests.clip_frame_db import at_score, ensure_frame_table, int8_distance, reversed_pairs
from tests.frame_knn_gate import (
    INJECTED,
    Call,
    FrameGate,
    Row,
    arrive,
    assert_rows,
    expected_knn,
    frame_database,
    insert_frame,
    wait_until,
)
from tests.vec_partition_db import search_index, unit  # noqa: F401

KNN_K = 4096


class Frames:
    def __init__(self, index, gate):
        self.index = index
        self.gate = gate
        self.dim = index.dim("vec_clip")
        self.q = unit(self.dim, 0)
        self.rows: dict[str | None, list[Row]] = {}

    def ladder(self, drive, prefix, count, *, top=0.95, step=0.01, axis=10) -> list[Row]:
        rows = [
            Row(f"{prefix}{i:03d}", at_score(self.dim, top - step * i, axis + i))
            for i in range(count)
        ]
        self.add(drive, rows)
        return rows

    def add(self, drive, rows) -> None:
        with self.index.engine.begin() as conn:
            for r in rows:
                insert_frame(conn, drive, r)
        self.rows.setdefault(drive, []).extend(rows)
        self.gate.reset_log()

    def all_rows(self) -> list[Row]:
        return [r for rows in self.rows.values() for r in rows]

    def expected(self, drive, k, rows=None) -> list[tuple[str, float]]:
        return expected_knn(self.rows.get(drive, []) if rows is None else rows, self.q, k)

    def call(self, k, drive=HOME, engine=None) -> Call:
        engine = engine or self.index.engine
        q = self.q

        def run():
            with engine.connect() as conn:
                return vec_partition.frame_knn(conn, q, k, drive)

        return Call(run)

    def hold_runner(self, k, drive=HOME, *, fail=False) -> Call:
        n = self.gate.count + 1
        self.gate.hold(n)
        if fail:
            self.gate.fail(n)
        runner = self.call(k, drive)
        runner.start()
        self.gate.entered(n)
        return runner

    def join(self, k, drive=HOME) -> Call:
        """A call for the running key that must be waiting on the run, not querying."""
        before = self.gate.count
        waiter = self.call(k, drive)
        arrive(waiter, lambda: self.gate.count)
        assert waiter.is_alive(), "a call for the running key returned before the run ended"
        assert self.gate.count == before, "a call for the running key ran its own frame KNN"
        return waiter


@pytest.fixture()
def frames(search_index):  # noqa: F811
    ensure_frame_table(search_index)
    gate = FrameGate(search_index.engine)
    try:
        yield Frames(search_index, gate)
    finally:
        gate.close()


# ---------------------------------------------------------------------------
# Items 1.4-1.6, I1, I2: a call for the running key takes the run's rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "runner_k, waiter_k",
    [
        pytest.param(5, 50, id="runner-5-waiter-50"),
        pytest.param(50, 5, id="runner-50-waiter-5"),
        pytest.param(50, KNN_K, id="runner-50-waiter-4096"),
        pytest.param(KNN_K, 1, id="runner-4096-waiter-1"),
    ],
)
def test_spec_addon_208_i2_a_call_for_the_running_key_gets_todays_rows_at_its_k_from_one_query(
    frames, runner_k, waiter_k,
):
    frames.ladder(HOME, "home", 60)
    frames.ladder(OTHER, "other", 20, top=0.99, axis=200)

    runner = frames.hold_runner(runner_k)
    waiter = frames.join(waiter_k)
    frames.gate.release(1)

    assert_rows(runner.outcome(), frames.expected(HOME, runner_k))
    assert_rows(waiter.outcome(), frames.expected(HOME, waiter_k))
    assert frames.gate.count == 1


def test_spec_addon_208_i1_a_joined_call_keeps_its_first_k_by_int8_distance_then_sorts_by_score(
    frames,
):
    """``reversed_pairs``: in each pair ``a`` is nearer by int8 distance and ``b``
    scores higher, so the first 3 by int8 distance are not the best 3 by score."""
    rows = []
    for n, (a, b) in enumerate(reversed_pairs(frames.dim, frames.q, 3)):
        rows += [Row(f"a{n}", a), Row(f"b{n}", b)]
    frames.add(HOME, rows)
    frames.ladder(HOME, "pad", 20, top=0.30, axis=400)
    want = frames.expected(HOME, 3)
    best_by_score = frames.expected(HOME, KNN_K)[:3]
    assert {e for e, _ in want} != {e for e, _ in best_by_score}

    runner = frames.hold_runner(KNN_K)
    waiter = frames.join(3)
    frames.gate.release(1)

    assert_rows(waiter.outcome(), want)
    assert_rows(runner.outcome(), frames.expected(HOME, KNN_K))
    assert frames.gate.count == 1


def test_spec_addon_208_item_6_a_frame_without_vector16_counts_toward_k_and_is_dropped(frames):
    bare = Row("bare", at_score(frames.dim, 0.99, 3), has_half=False)
    frames.add(HOME, [bare])
    frames.ladder(HOME, "home", 10, top=0.90)
    ranked = sorted(frames.rows[HOME], key=lambda r: int8_distance(frames.q, r.vector))
    assert ranked[0].emb_id == "bare"

    runner = frames.hold_runner(KNN_K)
    waiter = frames.join(3)
    frames.gate.release(1)

    got = waiter.outcome()
    assert [e for e, _ in got] == [e for e, _ in frames.expected(HOME, 3)]
    assert len(got) == 2
    assert "bare" not in {e for e, _ in runner.outcome()}
    assert frames.gate.count == 1


def test_spec_addon_208_i2_an_empty_partition_gives_every_caller_an_empty_list_from_one_query(
    frames,
):
    frames.ladder(OTHER, "other", 20)

    runner = frames.hold_runner(50)
    waiter = frames.join(5)
    frames.gate.release(1)

    assert runner.outcome() == []
    assert waiter.outcome() == []
    assert frames.gate.count == 1


def test_spec_addon_208_item_2_k_4096_joins_the_run_and_k_4097_runs_its_own_rejected_query(
    frames,
):
    frames.ladder(HOME, "home", 30)

    runner = frames.hold_runner(50)
    joined = frames.join(KNN_K)
    too_big = frames.call(KNN_K + 1)
    arrive(too_big, lambda: frames.gate.count)
    with pytest.raises(Exception) as rejected:
        too_big.outcome()
    assert INJECTED not in str(rejected.value)
    assert frames.gate.count == 2
    assert runner.is_alive()
    frames.gate.release(1)

    assert_rows(joined.outcome(), frames.expected(HOME, KNN_K))
    assert_rows(runner.outcome(), frames.expected(HOME, 50))
    assert frames.gate.count == 2


# ---------------------------------------------------------------------------
# Item 2, I5: the run fails
# ---------------------------------------------------------------------------


def test_spec_addon_208_i5_when_the_run_raises_its_caller_gets_the_error_and_a_waiter_runs_its_own_query(
    frames,
):
    frames.ladder(HOME, "home", 30)

    runner = frames.hold_runner(50, fail=True)
    waiter = frames.join(5)
    frames.gate.release(1)

    with pytest.raises(Exception, match="injected"):
        runner.outcome()
    assert_rows(waiter.outcome(), frames.expected(HOME, 5))
    assert frames.gate.count == 2


def test_spec_addon_208_i5_waiters_retrying_a_failed_run_do_not_join_each_other(frames):
    """The first retry is held: the other waiter's retry must still run."""
    frames.ladder(HOME, "home", 30)

    runner = frames.hold_runner(50, fail=True)
    first = frames.join(5)
    second = frames.join(7)
    frames.gate.hold(2)
    frames.gate.release(1)
    frames.gate.entered(2)
    wait_until(
        lambda: frames.gate.count == 3,
        "a waiter retrying a failed run waited on another waiter's retry",
    )
    frames.gate.release(2)

    with pytest.raises(Exception, match="injected"):
        runner.outcome()
    assert_rows(first.outcome(), frames.expected(HOME, 5))
    assert_rows(second.outcome(), frames.expected(HOME, 7))
    assert frames.gate.count == 3


# ---------------------------------------------------------------------------
# I3, I7: nothing outlives a run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail", [False, True], ids=["after-a-published-run", "after-a-failed-run"])
def test_spec_addon_208_i3_i7_a_call_after_the_run_ended_queries_again_and_sees_a_new_frame(
    frames, fail,
):
    frames.ladder(HOME, "home", 30)

    runner = frames.hold_runner(50, fail=fail)
    waiter = frames.join(5)
    frames.gate.release(1)
    if fail:
        with pytest.raises(Exception, match="injected"):
            runner.outcome()
    else:
        runner.outcome()
    waiter.outcome()
    shared_count = frames.gate.count
    assert shared_count == (2 if fail else 1)
    assert frames.gate.writes() == []

    frames.add(HOME, [Row("late", at_score(frames.dim, 0.999, 5))])
    later = frames.call(5)
    later.start()

    got = later.outcome()
    assert frames.gate.count == shared_count + 1
    assert got[0][0] == "late"
    assert_rows(got, frames.expected(HOME, 5))
    assert frames.gate.writes() == []


def test_spec_addon_208_item_2_a_frame_written_during_a_run_is_seen_by_the_waiter_exactly_when_the_runner_sees_it(
    frames,
):
    frames.ladder(HOME, "home", 30)

    runner = frames.hold_runner(KNN_K)
    waiter = frames.join(5)
    late = Row("late", at_score(frames.dim, 0.999, 5))
    with frames.index.engine.begin() as conn:
        insert_frame(conn, HOME, late)
    frames.gate.release(1)

    ran = runner.outcome()
    got = waiter.outcome()
    seen = "late" in {e for e, _ in ran}
    rows = frames.rows[HOME] + ([late] if seen else [])
    assert_rows(got, frames.expected(HOME, 5, rows=rows))
    assert_rows(ran, frames.expected(HOME, KNN_K, rows=rows))
    assert frames.gate.count == 1


# ---------------------------------------------------------------------------
# I4: never another drive's or another database's run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("other", ["another-drive", "no-drive", "another-database"])
def test_spec_addon_208_i4_a_call_for_another_drive_or_database_runs_its_own_query_during_a_run(
    frames, tmp_path, other,
):
    frames.ladder(HOME, "home", 30)
    frames.ladder(OTHER, "other", 30, top=0.973, axis=200)

    runner = frames.hold_runner(50)
    waiter = frames.join(5)

    if other == "another-database":
        second_rows = [
            Row(f"db2_{i:03d}", at_score(frames.dim, 0.985 - 0.01 * i, 300 + i))
            for i in range(30)
        ]
        engine2 = frame_database(tmp_path / "second.db", frames.dim, {HOME: second_rows})
        gate2 = FrameGate(engine2)
        try:
            call = frames.call(5, HOME, engine=engine2)
            arrive(call, lambda: gate2.count)
            assert_rows(call.outcome(), expected_knn(second_rows, frames.q, 5))
            assert gate2.count == 1
            assert frames.gate.count == 1
        finally:
            gate2.close()
            engine2.dispose()
    else:
        drive = OTHER if other == "another-drive" else None
        rows = frames.rows[OTHER] if drive else frames.all_rows()
        call = frames.call(5, drive)
        arrive(call, lambda: frames.gate.count)
        assert_rows(call.outcome(), expected_knn(rows, frames.q, 5))
        assert frames.gate.count == 2
    assert runner.is_alive()
    frames.gate.release(1)

    assert_rows(runner.outcome(), frames.expected(HOME, 50))
    assert_rows(waiter.outcome(), frames.expected(HOME, 5))


def test_spec_addon_208_i4_a_call_without_a_drive_is_never_joined(frames):
    frames.ladder(HOME, "home", 30)
    frames.ladder(OTHER, "other", 30, top=0.973, axis=200)
    everything = frames.all_rows()

    home_runner = frames.hold_runner(50)
    home_waiter = frames.join(5)
    no_drive_runner = frames.hold_runner(50, None)
    no_drive_second = frames.call(5, None)
    arrive(no_drive_second, lambda: frames.gate.count)
    assert_rows(no_drive_second.outcome(), expected_knn(everything, frames.q, 5))
    assert frames.gate.count == 3
    frames.gate.release(2)
    frames.gate.release(1)

    assert_rows(no_drive_runner.outcome(), expected_knn(everything, frames.q, 50))
    assert_rows(home_runner.outcome(), frames.expected(HOME, 50))
    assert_rows(home_waiter.outcome(), frames.expected(HOME, 5))
    assert frames.gate.count == 3


def test_spec_addon_208_item_1_3_the_key_is_the_query_vector_a_different_vector_runs_its_own_query(
    frames,
):
    frames.ladder(HOME, "home", 30)
    nearby = np.asarray(at_score(frames.dim, 0.9999, 7), dtype=np.float32)

    runner = frames.hold_runner(50)
    waiter = frames.join(5)

    def run():
        with frames.index.engine.connect() as conn:
            return vec_partition.frame_knn(conn, nearby, 5, HOME)

    other_vector = Call(run)
    arrive(other_vector, lambda: frames.gate.count)
    assert_rows(other_vector.outcome(), expected_knn(frames.rows[HOME], nearby, 5))
    assert frames.gate.count == 2
    frames.gate.release(1)

    assert_rows(waiter.outcome(), frames.expected(HOME, 5))
    runner.outcome()
