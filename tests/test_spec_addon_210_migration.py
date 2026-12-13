"""SPEC-ADDON-210 I10, §4: the migration adds ``indexed_files.frame_text_vector_rule``
as a nullable column and nothing else."""

from __future__ import annotations

from sqlalchemy import text

from tests.vec_partition_db import search_index, start  # noqa: F401

COLUMN = "frame_text_vector_rule"


def _column(index):
    with index.engine.connect() as conn:
        for row in conn.execute(text("PRAGMA table_info(indexed_files)")):
            if row[1] == COLUMN:
                return row
    return None


def _rows(index):
    with index.engine.connect() as conn:
        return sorted(tuple(r) for r in conn.execute(text("SELECT * FROM indexed_files")))


def test_spec_addon_210_i10_a_fresh_database_has_the_nullable_column(search_index):
    column = _column(search_index)

    assert column is not None
    assert column[3] == 0
    assert column[4] is None


def test_spec_addon_210_i10_an_older_database_gains_the_column_null_on_every_row_and_a_second_start_changes_nothing(
    search_index,
):
    search_index.sql(f"ALTER TABLE indexed_files DROP COLUMN {COLUMN}")
    for file_id, flags in (("vidA", (1, 1, 3)), ("vidB", (1, 0, None)), ("docA", (0, 0, None))):
        search_index.sql(
            "INSERT INTO indexed_files(file_id, drive, filename, file_path, file_type, "
            "mime_type, file_size, active, frame_ocr_read, frame_ocr_indexed, frame_ocr_rule, "
            "title, description, tags_text, indexed_at, updated_at) "
            "VALUES (:f, 'family', :f, :p, 'video', 'video/mp4', 1, 1, :r, :i, :u, "
            "'', '', '', '2026-12-01 00:00:00', '2026-12-01 00:00:00')",
            f=file_id, p=f"/drives/family/{file_id}", r=flags[0], i=flags[1], u=flags[2],
        )

    start()

    column = _column(search_index)
    assert column is not None and column[3] == 0
    with search_index.engine.connect() as conn:
        values = conn.execute(text(f"SELECT {COLUMN} FROM indexed_files")).fetchall()
    assert values and all(v[0] is None for v in values)
    after_first = _rows(search_index)

    start()

    assert _rows(search_index) == after_first
