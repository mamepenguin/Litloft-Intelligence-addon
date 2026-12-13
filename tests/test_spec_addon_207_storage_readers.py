"""SPEC-ADDON-207, the storage half's reads: the frame table stays out of the
partition machinery, and the by-id reader the search half does not exercise reads
each frame row from its home.
"""

from __future__ import annotations

import numpy as np
import pytest

import app.vec_partition as vec_partition
from tests.clip_frame_db import Library, set_moved
from tests.scene_sections_db import basis
from tests.vec_partition_db import search_index  # noqa: F401 - fixture


def test_spec_addon_207_the_frame_table_is_not_a_partition_table(search_index):
    assert vec_partition.FRAME_TABLE not in vec_partition.VEC_TABLES
    with search_index.engine.connect() as conn:
        with pytest.raises(ValueError):
            vec_partition.read_vectors(conn, vec_partition.FRAME_TABLE, ["missing"])


def test_spec_addon_207_load_file_clip_vectors_reads_each_frame_from_its_home(search_index):
    from app.workers.clip_concepts import load_file_clip_vectors

    set_moved(search_index)
    lib = Library(search_index)
    stored = basis(lib.dim, 0)
    straggler = basis(lib.dim, 1)
    lib.frame("vid", 1.0, stored)
    lib.frame("vid", 2.0, straggler, home="vec_clip")
    lib.commit()

    got = load_file_clip_vectors("vid")

    assert sorted(v.tobytes() for v in got) == sorted(
        v.astype(np.float32).tobytes() for v in (stored, straggler)
    )
