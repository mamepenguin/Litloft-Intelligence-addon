"""Background worker that builds each viewer's Pickup feed.

Triggered by the ``scan.complete`` webhook (per drive) and by an hourly
sweep over every indexed drive.

Per drive:

  1. Take the reference time and read the drive's arrival stamp, once.
     The stamp moves the checkpoint of every viewer of the drive when a
     video or one of its Pickup embeddings arrives.
  2. Per viewer, read their history twice — the whole set of file ids
     they must not be offered, which bounds nothing, and the engaged
     videos for the window, which is capped.
  3. Skip if their history and the stamp have not moved since the last
     run.
  4. Read the live-video set, then cluster each stale viewer's window
     into engagement-weighted lanes. Neither depends on the candidate
     rows. Freshness is computed once from the same read, because age
     is a property of the file.
  5. Stream each channel's candidate rows in fixed-size blocks once,
     score every stale viewer's lanes against each block, interleave,
     and store the result as rows.
  6. Record the feed's head in ``pickup_feed_log`` and prune old rows.

The shape this replaced seeded a k-nearest-neighbour search from the
five most recently watched files. Two things were wrong with it: the
query was "more of what I just watched", so a binge decided everything
after it; and sqlite-vec caps k at 4096 rows, which against this index
is under one percent of either vector table, nearly all of it already
watched. Neither was a tuning problem.
"""

import asyncio
import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete

from app.database import get_search_db, get_search_db_read
from app.models import (
    IndexedFile,
    PickupFeedLog,
    PickupItem,
    PickupNotInterested,
    PickupProfile,
)
from app.pickup import feed as feed_mod
from app.pickup import freshness as freshness_mod
from app.pickup import profile as profile_mod
from app.pickup.retrieval import (
    LaneAccumulator,
    arrival_stamp,
    iter_candidate_blocks,
)

logger = logging.getLogger(__name__)

#: Rows held per viewer. Deeper than anyone scrolls, and cheap: the feed
#: is a few hundred short rows.
_FEED_DEPTH = 300

#: Feed ids recorded per rebuild.
_LOG_DEPTH = 40

#: How long a logged feed is kept. Long enough to compare months of
#: real use, short enough to stay a few megabytes.
_LOG_TTL_DAYS = 180

#: Candidates asked of each lane before interleaving. A lane can only
#: contribute what it is handed, so this is the ceiling on how much of
#: the feed a single interest could fill.
_CANDIDATES_PER_LANE = 120

_PERIODIC_INTERVAL_SECONDS = 3600


def _not_interested_ids(drive: str, viewer_id: str) -> set[str]:
    """This viewer's marked files in the drive.

    Read through this module's session getter, like every other search-DB
    read here, and allowed to raise: a viewer whose marks cannot be read
    must get no feed and no checkpoint rather than one built without
    them.
    """
    with get_search_db_read() as session:
        rows = (
            session.query(PickupNotInterested.file_id)
            .filter_by(drive_id=drive, viewer_id=viewer_id)
            .all()
        )
    return {row[0] for row in rows}


class PickupWorker:
    """Builds per-viewer Pickup feeds for every indexed drive."""

    def __init__(self) -> None:
        self._running = False
        self._drive_locks: dict[str, asyncio.Lock] = {}
        self._pending_tasks: set[asyncio.Task] = set()
        #: Drives whose trigger arrived while a run held their lock.
        self._missed_triggers: set[str] = set()

    def _lock_for(self, drive: str) -> asyncio.Lock:
        if drive not in self._drive_locks:
            self._drive_locks[drive] = asyncio.Lock()
        return self._drive_locks[drive]

    async def run(self) -> None:
        self._running = True
        logger.info("Pickup worker started")
        while self._running:
            try:
                await self._sweep_all_drives()
            except Exception:
                logger.exception("Pickup worker sweep failed")
            await asyncio.sleep(_PERIODIC_INTERVAL_SECONDS)

    async def schedule_drive(self, drive: str) -> None:
        """Trigger computation for one drive without blocking the caller."""
        task = asyncio.create_task(
            self._guarded_compute(drive),
            name=f"pickup_compute_{drive}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    async def _guarded_compute(self, drive: str) -> None:
        lock = self._lock_for(drive)
        if lock.locked():
            # A scan finishing mid-sweep is exactly when the feed is
            # most out of date, so dropping the trigger silently is the
            # wrong kind of quiet. The run in progress may already have
            # read the index before the scan committed, and the next
            # periodic sweep is up to an hour away.
            self._missed_triggers.add(drive)
            logger.info(
                "Pickup: drive=%s already computing; will recompute after",
                drive,
            )
            return
        async with lock:
            while True:
                self._missed_triggers.discard(drive)
                try:
                    await self._compute_for_drive(drive)
                except Exception:
                    logger.exception("Pickup worker failed for drive=%s", drive)
                    return
                if drive not in self._missed_triggers:
                    return
                logger.info("Pickup: recomputing drive=%s for a missed trigger", drive)

    async def _sweep_all_drives(self) -> None:
        def _active_drives() -> list:
            with get_search_db() as session:
                return (
                    session.query(IndexedFile.drive)
                    .filter(IndexedFile.active.is_(True))
                    .distinct()
                    .all()
                )

        rows = await asyncio.to_thread(_active_drives)
        for (drive,) in rows:
            await self._guarded_compute(drive)

    async def _compute_for_drive(self, drive: str) -> None:
        loop = asyncio.get_event_loop()

        # One reference time for the whole computation, taken before any
        # read so every viewer's feed sits on the same instant instead of
        # drifting with the loop. Freshness is the only thing that uses
        # it.
        now = freshness_mod.reference_now()

        try:
            viewers = await loop.run_in_executor(
                None, lambda: profile_mod.viewer_ids(drive)
            )
        except Exception:
            logger.warning("Pickup: could not read watch_history for drive=%s", drive)
            return
        if not viewers:
            return

        # Read the stamp *before* the candidate read and the live-video
        # read. A video or embedding written after this read then moves
        # the next stamp, so the next computation rebuilds these viewers
        # again instead of skipping them on a checkpoint that vouches
        # for data the feed never saw. A failure here must abandon the
        # drive: a fallback stamp without arrivals would delay every
        # viewer until the date rolls.
        try:
            stamp = await loop.run_in_executor(
                None, lambda: arrival_stamp(drive)
            )
        except Exception:
            logger.exception(
                "Pickup: could not read arrival stamp drive=%s; skipping this sweep",
                drive,
            )
            return

        # Decide who needs rebuilding *before* touching the index. The
        # candidate read costs a scan of every vector in the drive's
        # channels, and on a quiet hour — the common case — none of it
        # would be used. The staleness check is one small query per
        # viewer.
        pending: list[tuple[str, set[str], str]] = []
        for viewer_id in viewers:
            try:
                stale = await loop.run_in_executor(
                    None, lambda v=viewer_id: self._stale_work(drive, v, stamp)
                )
            except Exception:
                logger.exception(
                    "Pickup: could not read history drive=%s viewer=%s",
                    drive, viewer_id,
                )
                continue
            if stale is not None:
                pending.append(stale)

        if not pending:
            return

        # Read the drive's live videos only after someone is stale: on a
        # quiet hour this read and the candidate read are both wasted.
        try:
            videos = await loop.run_in_executor(
                None, lambda: profile_mod.live_videos(drive)
            )
        except Exception:
            # A feed built from a partial or unknown video set would be
            # stored with a fresh checkpoint, so one transient error
            # would outlive itself.
            logger.exception(
                "Pickup: could not read live videos drive=%s; skipping this sweep",
                drive,
            )
            return

        # Viewer-independent, so one pass for the whole drive. A file
        # whose date will not parse gets the floor, which is the same
        # value an infinitely old file gets: freshness is never invented.
        freshness = {
            file_id: freshness_mod.freshness(created_at, now)
            for file_id, created_at in videos.items()
        }
        live_ids = set(videos)

        # A viewer's history and lanes are small next to the candidate
        # rows, so build them before the first block is read. A failure
        # here skips only that viewer.
        work: list[tuple[str, set[str], str, list, int]] = []
        empty_feeds: list[tuple[str, str | None]] = []
        for viewer_id, watched, checkpoint in pending:
            try:
                history = await loop.run_in_executor(
                    None,
                    lambda v=viewer_id: profile_mod.profile_history(drive, v),
                )
                if not history:
                    # No kept row: no video the viewer engaged with inside
                    # the window. Deterministic until the history moves or
                    # the day rolls, both of which the checkpoint covers.
                    empty_feeds.append((viewer_id, checkpoint))
                    continue
                lanes = await loop.run_in_executor(
                    None,
                    lambda h=history, v=viewer_id:
                        profile_mod.build_lanes(h, key=f"{drive}\x1f{v}"),
                )
                if not lanes:
                    # Watched files inside the window, but none carrying
                    # a vector yet. Indexing lagging, not a settled state.
                    empty_feeds.append((viewer_id, None))
                    continue
                work.append(
                    (viewer_id, watched, checkpoint, lanes, len(history)),
                )
            except Exception:
                logger.exception(
                    "Pickup: failed for drive=%s viewer=%s", drive, viewer_id,
                )

        # One streaming pass per channel scores every stale viewer's lanes
        # on that channel together, whatever the drive's row count.
        scored_by_viewer: dict[str, dict[str, list[tuple[str, float]]]] = {}
        failed: set[str] = set()
        for channel in profile_mod.CHANNELS:
            viewers_here = [
                (viewer_id, watched, lanes)
                for viewer_id, watched, _checkpoint, lanes, _count in work
                if viewer_id not in failed
                and any(lane.channel == channel for lane in lanes)
            ]
            if not viewers_here:
                continue

            try:
                await loop.run_in_executor(
                    None,
                    lambda c=channel, v=viewers_here:
                        self._score_channel(
                            drive, c, live_ids, v, freshness,
                            scored_by_viewer, failed,
                        ),
                )
            except Exception:
                # Abandon the whole sweep for this drive rather than
                # build feeds from the channels that happened to load.
                # A partial feed is not merely thinner: it would be
                # stored with a fresh checkpoint, and the next sweep
                # would then skip the viewer as up to date. One
                # transient error would outlive itself until the viewer
                # watched something new.
                logger.exception(
                    "Pickup: could not read candidates drive=%s channel=%s; "
                    "skipping this sweep",
                    drive, channel,
                )
                return

        # Nothing is stored until every channel has been read, so a block
        # failure leaves every viewer's previous feed and checkpoint
        # alone.
        for viewer_id, checkpoint in empty_feeds:
            try:
                await loop.run_in_executor(
                    None,
                    lambda v=viewer_id, c=checkpoint:
                        _store(drive, v, [], c),
                )
            except Exception:
                logger.exception(
                    "Pickup: failed for drive=%s viewer=%s", drive, viewer_id,
                )

        for viewer_id, _watched, checkpoint, lanes, history_count in work:
            if viewer_id in failed:
                continue
            try:
                await loop.run_in_executor(
                    None,
                    lambda v=viewer_id, c=checkpoint, l=lanes, n=history_count:
                        self._compute_for_viewer(
                            drive, v, c, l,
                            scored_by_viewer.get(v, {}), n,
                        ),
                )
            except Exception:
                logger.exception(
                    "Pickup: failed for drive=%s viewer=%s", drive, viewer_id,
                )

    def _score_channel(
        self,
        drive: str,
        channel: str,
        live_ids: set[str],
        viewers: list[tuple[str, set[str], list]],
        freshness: dict[str, float],
        scored_by_viewer: dict[str, dict[str, list[tuple[str, float]]]],
        failed: set[str],
    ) -> None:
        """Stream one channel's blocks and score every viewer on it.

        Runs in the executor because the block reader does synchronous
        database work. A block read failure propagates so the caller can
        abandon the sweep; one viewer's scoring failure is recorded and
        skipped.
        """
        all_lanes = [
            lane
            for _viewer_id, _watched, lanes in viewers
            for lane in lanes
            if lane.channel == channel
        ]
        accumulator = LaneAccumulator(
            [lane.centroid for lane in all_lanes], channel=channel,
        )
        for block in iter_candidate_blocks(
            drive=drive, channel=channel, file_ids=live_ids,
        ):
            accumulator.add_block(block)

        if len(accumulator) == 0:
            return

        offset = 0
        for viewer_id, watched, lanes in viewers:
            channel_lanes = [
                lane for lane in lanes if lane.channel == channel
            ]
            lane_numbers = range(offset, offset + len(channel_lanes))
            offset += len(channel_lanes)
            try:
                results = accumulator.finish(
                    exclude_file_ids=watched,
                    limit=_CANDIDATES_PER_LANE,
                    freshness=freshness,
                    lanes=lane_numbers,
                )
            except Exception:
                logger.exception(
                    "Pickup: failed for drive=%s viewer=%s",
                    drive, viewer_id,
                )
                failed.add(viewer_id)
                scored_by_viewer.pop(viewer_id, None)
                continue
            scored = scored_by_viewer.setdefault(viewer_id, {})
            for lane, hits in zip(channel_lanes, results, strict=True):
                scored[lane.cluster_id] = list(hits)

    def _stale_work(
        self, drive: str, viewer_id: str, stamp: str,
    ) -> tuple[str, set[str], str] | None:
        """Return this viewer's pending work, or None if it is current."""
        signature = profile_mod.watch_signature(drive, viewer_id)
        if not signature:
            return None
        marks = _not_interested_ids(drive, viewer_id)
        watched = profile_mod.signature_exclusions(signature) | marks

        checkpoint = _checkpoint(signature, stamp, marks)
        with get_search_db_read() as session:
            existing = (
                session.query(PickupProfile)
                .filter_by(drive_id=drive, viewer_id=viewer_id)
                .first()
            )
        if existing and existing.watch_history_checkpoint == checkpoint:
            return None
        return viewer_id, watched, checkpoint

    def _compute_for_viewer(
        self,
        drive: str,
        viewer_id: str,
        checkpoint: str,
        lanes: list,
        scored: dict[str, list[tuple[str, float]]],
        history_count: int,
    ) -> None:
        items = feed_mod.interleave(lanes, scored, depth=_FEED_DEPTH)
        # An empty feed with kept rows is never settled. The checkpoint
        # tracks the viewer's history, not the state of the index, so
        # storing one against a checkpoint would strand a viewer whose
        # files simply had not been embedded yet: their history would not
        # move, and the sweep would keep skipping them. Recomputing an
        # empty feed each hour is one pass over the candidate blocks.
        computed_at = _store(
            drive, viewer_id, items, checkpoint if items else None,
        )
        logger.debug(
            "Pickup: %d kept rows, %d items across %d lanes for viewer=%s drive=%s",
            history_count, len(items), len(lanes), viewer_id, drive,
        )
        if items:
            _log_feed(drive, viewer_id, computed_at, items)


def _store(
    drive: str, viewer_id: str, items, checkpoint: str | None,
) -> datetime:
    """Replace this viewer's feed in one transaction.

    Delete-then-insert rather than a diff: ranks are positional, so a
    partial update would leave rows from two different rankings
    interleaved under one ordering.

    Returns:
        The ``computed_at`` written to the profile row, for the log.
    """
    now = datetime.now(UTC)
    with get_search_db() as session:
        session.query(PickupItem).filter_by(
            drive_id=drive, viewer_id=viewer_id,
        ).delete(synchronize_session=False)

        for position, item in enumerate(items, start=1):
            session.add(PickupItem(
                drive_id=drive,
                viewer_id=viewer_id,
                rank=position,
                file_id=item.file_id,
                cluster_id=item.cluster_id,
                channel=item.channel,
                score=item.score,
            ))

        header = (
            session.query(PickupProfile)
            .filter_by(drive_id=drive, viewer_id=viewer_id)
            .first()
        )
        if header is None:
            header = PickupProfile(drive_id=drive, viewer_id=viewer_id)
            session.add(header)
        header.total = len(items)
        header.computed_at = now
        header.watch_history_checkpoint = checkpoint
        session.commit()
    return now


def _log_feed(
    drive: str, viewer_id: str, computed_at: datetime, items,
) -> None:
    """Record the feed's head, then prune the log. Never raises.

    Its own transaction, after the feed has committed: a failed write
    costs a measurement, not the feed, and the next rebuild logs again.
    """
    file_ids = [item.file_id for item in items[:_LOG_DEPTH]]
    cutoff = computed_at - timedelta(days=_LOG_TTL_DAYS)
    try:
        with get_search_db() as session:
            session.execute(
                delete(PickupFeedLog).where(PickupFeedLog.computed_at < cutoff)
            )
            session.add(PickupFeedLog(
                drive_id=drive,
                viewer_id=viewer_id,
                computed_at=computed_at,
                profile_version=profile_mod.PROFILE_VERSION,
                file_ids=json.dumps(file_ids),
            ))
            session.commit()
    except Exception:
        logger.warning(
            "Pickup: could not write feed log drive=%s viewer=%s",
            drive, viewer_id, exc_info=True,
        )


def _checkpoint(
    signature: Sequence[tuple], stamp: str, marks: set[str] | None = None,
) -> str:
    """A hash of what this viewer has opened, how it was engaged, and what arrived.

    *Anything watched*, not just the newest — a hash of the first twenty
    ids of a drive-wide recency list barely moved for a second viewer.
    So the whole set, sorted by file id.

    *Anything re-watched, liked, favourited, played or dismissed.*
    Reopening a file already in the set changes no ids, but moves its
    recency — and recency is what the lane weights are made of. Liking,
    favouriting, played ranges and dismissal leave the timestamp alone
    while changing how much the row shapes the profile. Trashing or
    restoring one changes which entries the profile is built from, and
    nothing else. All of it is in the hash.

    *The ranking itself.* Changing a constant or the clustering does not
    move the viewer's history at all, so without a version in the hash a
    deployment would leave every quiet viewer on the old ranking until
    the date rolled.

    *Time itself.* The profile reads a rolling year and weights it by a
    half-life, both of which drift while the viewer does nothing at all.
    Without the date a viewer who stops watching is frozen at whatever
    their profile said the day they stopped. With it, a quiet viewer is
    recomputed once a day rather than never — an hourly sweep still
    skips them the other twenty-three times.

    *What arrived.* A new video, a new embedding of one, or trash and
    restore changes the feed without touching this viewer's history.
    The drive's arrival stamp covers it. The stamp is read before the
    candidate load, so a checkpoint written from it never vouches for
    arrivals the feed was not built from.

    *What they refused.* A not-interested mark removes one file and
    changes no history row, so the viewer's marked ids are hashed too: a
    mark or its undo must rebuild the feed on the next sweep.
    """
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    version = profile_mod.PROFILE_VERSION
    joined = ";".join(
        f"{row[0]}@{row[1]}#{'#'.join(str(value) for value in row[2:])}"
        for row in sorted(signature, key=lambda row: row[0])
    )
    refused = ",".join(sorted(marks or ()))
    return hashlib.md5(
        f"v{version}|{date}|{stamp}|{joined}|{refused}".encode()
    ).hexdigest()[:32]
