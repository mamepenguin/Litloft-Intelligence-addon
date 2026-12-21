"""The world of ``ai_tag_rejection_db`` plus a core ``files`` row that has a title, and the
runners the name-word tests (SPEC-ADDON-230) and the bulk-dismiss tests (SPEC-ADDON-231)
share.

The stand-in core DB of ``ai_tag_index_db`` gives every file the path ``<id>.md`` and has no
``title`` column. A test of the name rule has to state both, so ``named`` adds the column
and sets the two fields. A test that does not call it keeps the older double.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from sqlalchemy import text

from app.workers import auto_tags as at
from app.workers.auto_tags import TagCandidates
from tests.ai_tag_index_db import DRIVE, OTHER, world  # noqa: F401
from tests.ai_tag_rejection_db import (  # noqa: F401
    FILE, OTHER_FILE, THIRD_FILE, rw, warnings_naming,
)
from tests.vec_partition_db import search_index  # noqa: F401


def _ensure_title_column(core) -> None:
    with core.engine.begin() as conn:
        columns = {r[1] for r in conn.execute(text("PRAGMA table_info(files)"))}
        if "title" not in columns:
            conn.execute(text("ALTER TABLE files ADD COLUMN title TEXT"))


def named(
    rw, file_id: str, path: str, title: str | None = None, *,
    mime_type: str = "text/markdown", indexed_title: str | None = None,
    drive: str = DRIVE, core_row: bool = True,
) -> None:
    """An indexed file with no suggestion row yet, and the core row that names it.

    ``path`` is core's drive-relative ``files.file_path``; ``title`` is core's
    ``files.title`` (``None`` stores NULL). ``indexed_title`` is what the search DB holds,
    which the name rule must not read.
    """
    rw.index.add_file(file_id, drive=drive, mime_type=mime_type)
    if indexed_title is not None:
        rw.index.sql(
            "UPDATE indexed_files SET title = :t WHERE file_id = :f",
            t=indexed_title, f=file_id,
        )
    _ensure_title_column(rw.core)
    if core_row:
        rw.core.add_file(file_id, drive)
        with rw.core.engine.begin() as conn:
            conn.execute(
                text("UPDATE files SET file_path = :p, title = :t WHERE id = :i"),
                {"p": path, "t": title, "i": file_id},
            )
    # What a test measures as the worker's writes to core starts here.
    rw.core.statements.clear()


def no_llm():
    llm = MagicMock(spec=[])
    llm.enabled = False
    return llm


async def run_worker_with_candidates(
    monkeypatch, rw, use_llm, candidates: TagCandidates, *, file_id: str = FILE,
    llm=None,
) -> None:
    """``_process_file`` with the candidate channels replaced by ``candidates``."""
    rw.set_auto_tags("on_index")
    monkeypatch.setattr(at, "_build_context", lambda *a, **k: "")
    monkeypatch.setattr(at, "_generate_candidates", lambda *a, **k: candidates)
    use_llm(llm if llm is not None else no_llm())
    await at.AutoTagsWorker()._process_file(file_id)


def llm_returning(tags, prompts: list[str] | None = None):
    llm = MagicMock()
    llm.enabled = True

    async def generate_json(system, user):
        if prompts is not None:
            prompts.append(user)
        return {"tags": list(tags)}

    llm.generate_json = generate_json
    return llm


def stub_channels(
    monkeypatch, *, clip=None, tfidf=None, knn=None,
) -> dict[str, list]:
    """Replace the three channels' lowest seams with fakes that honour the count asked.

    ``clip`` and ``knn`` are ranked name lists, ``tfidf`` a ranked word list. A fake
    returns only the first ``top_k`` / ``k`` / ``top_tags`` entries, as the real one does,
    so a channel that does not ask for more candidates gets fewer than it needs. The
    returned dict records the counts asked.
    """
    asked: dict[str, list] = {"clip": [], "tfidf": [], "knn": []}

    def score_file_concepts(file_id, *, drive, threshold, top_k, vectors=None, **_kwargs):
        asked["clip"].append(top_k)
        return [(name, 0.9) for name in (clip or [])][:top_k]

    def get_tfidf_keywords_for_file(file_id, *, drive, k, min_doc_freq=1, **_kwargs):
        asked["tfidf"].append(k)
        return [{"word": w, "score": 1.0} for w in (tfidf or [])][:k]

    def recommend_tags_by_similarity(
        file_id, *, drive, top_tags=10, rejected_tags=None, **_kwargs,
    ):
        # The real function drops the file's own rejections before its cut.
        asked["knn"].append(top_tags)
        own = {t.strip().lower() for t in (rejected_tags or ())}
        return [
            (name, 1.0) for name in (knn or []) if name.strip().lower() not in own
        ][:top_tags]

    monkeypatch.setattr(at, "load_file_clip_vectors", lambda file_id: [])
    monkeypatch.setattr(at, "score_file_concepts", score_file_concepts)
    monkeypatch.setattr(at, "get_tfidf_keywords_for_file", get_tfidf_keywords_for_file)
    monkeypatch.setattr(at, "recommend_tags_by_similarity", recommend_tags_by_similarity)
    return asked


async def run_worker_through_channels(monkeypatch, rw, use_llm, *, file_id=FILE, llm=None):
    """``_process_file`` with the real ``_generate_candidates`` over stubbed seams."""
    rw.set_auto_tags("on_index")
    monkeypatch.setattr(at, "_build_context", lambda *a, **k: "")
    use_llm(llm if llm is not None else no_llm())
    await at.AutoTagsWorker()._process_file(file_id)


DISMISS_TAG = "/suggested-tag-index/dismiss-tag"


def stored_candidates(rw, file_id: str) -> str:
    with rw.index.engine.connect() as conn:
        return conn.execute(
            text("SELECT tags FROM suggested_tags WHERE file_id = :f"), {"f": file_id},
        ).scalar()


def dismiss_tag_all(rw, tag, file_ids, *, drive: str | None = DRIVE):
    """The AI tags page's Dismiss all: one request naming the ids the dialog counted."""
    headers = {} if drive is None else {"X-Lit-Drive": drive}
    return rw.client.post(
        DISMISS_TAG, json={"tag": tag, "file_ids": list(file_ids)}, headers=headers,
    )


__all__ = [
    "DRIVE", "OTHER", "FILE", "OTHER_FILE", "THIRD_FILE", "TagCandidates", "dismiss_tag_all",
    "json", "llm_returning", "named", "no_llm", "run_worker_through_channels",
    "run_worker_with_candidates", "rw", "stub_channels", "stored_candidates", "warnings_naming",
    "world", "search_index",
]
