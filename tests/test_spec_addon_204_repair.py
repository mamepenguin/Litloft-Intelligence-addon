"""SPEC-ADDON-204 item 7 / revised SPEC-ADDON-022 I9: one repair pass fills a
keyed row's partition type and its file drive together when both are missing."""

from __future__ import annotations

from sqlalchemy import text

from tests.clip_drive_db import HOME, NO_TYPE, NULL, Frames, rows
from tests.vec_partition_db import random_vector, search_index  # noqa: F401


def _repair():
    from app.indexer import repair_unkeyed_vec_rows

    return repair_unkeyed_vec_rows()


def test_spec_addon_204_item_7_a_row_with_neither_type_nor_drive_gains_both(
    search_index,
):
    f = Frames(search_index)
    emb = f.frame(
        "vh", 1.0, None, drive=HOME, row_drive=NULL, partition=NO_TYPE,
        vector=random_vector(f.dim, 1),
    )
    f.commit()
    with search_index.engine.connect() as conn:
        stored = conn.execute(
            text(
                "SELECT embedding_type, drive, vector FROM vec_clip "
                "WHERE embedding_id = :i"
            ),
            {"i": emb},
        ).fetchone()
    assert stored[0] is None and stored[1] is None

    _repair()

    assert rows(search_index)[emb] == ("clip", HOME, stored[2])
