"""Drive-scoped AI tag index and per-tag dismissal."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import text as sql_text

import app.config as config
from app.database import get_litloft_db, get_search_db, get_search_db_read
from app.drive_context import require_drive
from app.routers.files import _get_indexed_file_or_404

logger = logging.getLogger(__name__)

router = APIRouter(tags=["suggested-tag-index"])

_TAG_RE = re.compile(r"[\w-]+")
_MAX_TAG_LEN = 30
_MAX_TAG_ROWS = 1_000
_MAX_FILE_IDS = 10_000


def valid_tag(tag: str) -> bool:
    """Whether saveFileTags accepts this tag name (letters, digits, _ and -; up to 30)."""
    # The frontend measures the limit in UTF-16 units (`String.length`), so a
    # character outside the basic plane counts twice there.
    utf16_units = sum(2 if ord(char) > 0xFFFF else 1 for char in tag)
    return utf16_units <= _MAX_TAG_LEN and _TAG_RE.fullmatch(tag) is not None


class DismissSuggestedTagRequest(BaseModel):
    file_id: str
    tag: str


class DismissSuggestedTagForFilesRequest(BaseModel):
    tag: str
    file_ids: list[str] = Field(..., max_length=_MAX_FILE_IDS)


def _load_index(
    drive: str,
) -> tuple[dict[str, set[str]], dict[str, str]]:
    with get_search_db_read() as session:
        candidate_rows = session.execute(
            sql_text(
                "SELECT st.file_id, st.tags FROM suggested_tags st "
                "JOIN indexed_files f ON f.file_id = st.file_id "
                "WHERE f.drive = :drive AND f.active = 1 "
                "AND st.status != 'dismissed'"
            ),
            {"drive": drive},
        ).fetchall()

    try:
        with get_litloft_db() as session:
            active_rows = session.execute(
                sql_text(
                    "SELECT id FROM files WHERE drive = :drive "
                    "AND deleted_at IS NULL AND missing_since IS NULL"
                ),
                {"drive": drive},
            ).fetchall()
            tag_rows = session.execute(
                sql_text(
                    "SELECT ft.file_id, t.name FROM file_tags ft "
                    "JOIN tags t ON t.id = ft.tag_id "
                    "JOIN files f ON f.id = ft.file_id "
                    "WHERE f.drive = :drive AND f.deleted_at IS NULL "
                    "AND f.missing_since IS NULL"
                ),
                {"drive": drive},
            ).fetchall()
    except Exception as exc:
        logger.warning(
            "Failed to read core database for drive %s: %s",
            drive, exc, exc_info=True,
        )
        raise HTTPException(
            status_code=503, detail="Core database unavailable"
        ) from exc

    active_files = {row[0] for row in active_rows}
    applied: dict[str, set[str]] = {}
    for file_id, name in tag_rows:
        if isinstance(name, str):
            applied.setdefault(file_id, set()).add(name.lower())

    tag_files: dict[str, set[str]] = {}
    spellings: dict[str, dict[str, int]] = {}
    for file_id, raw_tags in candidate_rows:
        if file_id not in active_files:
            continue
        try:
            tags = json.loads(raw_tags)
        except (json.JSONDecodeError, TypeError):
            tags = []
        if not isinstance(tags, list):
            tags = []
        applied_for_file = applied.get(file_id, set())
        seen_spellings: set[tuple[str, str]] = set()
        for raw in tags:
            if not isinstance(raw, str):
                continue
            tag = raw.strip()
            if not valid_tag(tag):
                continue
            key = tag.lower()
            if key in applied_for_file:
                continue
            tag_files.setdefault(key, set()).add(file_id)
            if (key, tag) not in seen_spellings:
                seen_spellings.add((key, tag))
                counts = spellings.setdefault(key, {})
                counts[tag] = counts.get(tag, 0) + 1

    display = {
        key: min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
        for key, counts in spellings.items()
    }
    return tag_files, display


@router.get("/suggested-tag-index/tags")
def get_suggested_tag_index_tags(
    q: str | None = Query(default=None),
    drive: str = Depends(require_drive),
) -> dict[str, Any]:
    """List pending suggested tags for the drive with their file counts."""
    if config.settings.features.auto_tags == "false":
        return {"available": False}

    tag_files, display = _load_index(drive)
    needle = q.strip().lower() if q else ""
    rows = [
        (display[key], len(files))
        for key, files in tag_files.items()
        if not needle or needle in key
    ]
    rows.sort(key=lambda row: (-row[1], row[0]))
    return {
        "available": True,
        "total_tags": len(rows),
        "tags": [
            {"tag": tag, "count": count}
            for tag, count in rows[:_MAX_TAG_ROWS]
        ],
    }


@router.get("/suggested-tag-index/files")
def get_suggested_tag_index_files(
    tag: str = Query(default=""),
    drive: str = Depends(require_drive),
) -> dict[str, Any]:
    """List file ids pending the given tag, case-insensitively."""
    if config.settings.features.auto_tags == "false":
        return {"available": False}

    tag_files, _ = _load_index(drive)
    key = tag.strip().lower()
    ids = sorted(tag_files.get(key, set()))
    return {
        "available": True,
        "tag": tag,
        "total": len(ids),
        "file_ids": ids[:_MAX_FILE_IDS],
    }


@router.post("/suggested-tag-index/dismiss")
def dismiss_suggested_tag(
    body: DismissSuggestedTagRequest,
    drive: str = Depends(require_drive),
) -> dict[str, Any]:
    """Remove one candidate tag from one indexed file's suggestions."""
    if config.settings.features.auto_tags == "false":
        raise HTTPException(status_code=400, detail="Auto-tags feature is disabled")

    _get_indexed_file_or_404(body.file_id, drive)
    needle = body.tag.strip().lower()
    try:
        with get_search_db() as session:
            row = session.execute(
                sql_text(
                    "SELECT tags, status FROM suggested_tags WHERE file_id = :fid"
                ),
                {"fid": body.file_id},
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="No suggested tags found")
            try:
                tags = json.loads(row[0])
            except (json.JSONDecodeError, TypeError):
                tags = []
            if not isinstance(tags, list):
                tags = []
            remaining = [
                t for t in tags
                if not (isinstance(t, str) and t.strip().lower() == needle)
            ]
            if len(remaining) == len(tags):
                return {"status": "ok"}
            status = "dismissed" if not remaining else row[1]
            session.execute(
                sql_text(
                    "UPDATE suggested_tags SET tags = :tags, status = :status "
                    "WHERE file_id = :fid"
                ),
                {
                    "tags": json.dumps(remaining, ensure_ascii=False),
                    "status": status,
                    "fid": body.file_id,
                },
            )
            session.execute(
                sql_text(
                    "INSERT OR IGNORE INTO rejected_tags "
                    "(file_id, tag, rejected_at) VALUES (:fid, :tag, :at)"
                ),
                {
                    "fid": body.file_id,
                    "tag": needle,
                    "at": datetime.now(UTC).isoformat(),
                },
            )
    except HTTPException:
        raise
    except Exception:
        logger.warning(
            "Failed to dismiss suggested tag for file %s", body.file_id,
            exc_info=True,
        )
        raise
    return {"status": "ok"}


@router.post("/suggested-tag-index/dismiss-tag")
def dismiss_suggested_tag_for_files(
    body: DismissSuggestedTagForFilesRequest,
    drive: str = Depends(require_drive),
) -> dict[str, Any]:
    """Remove one candidate tag from the named files of the drive's tag list."""
    if config.settings.features.auto_tags == "false":
        raise HTTPException(status_code=400, detail="Auto-tags feature is disabled")

    tag_files, _ = _load_index(drive)
    key = body.tag.strip().lower()
    listed = tag_files.get(key, set())
    targets = list(dict.fromkeys(
        file_id for file_id in body.file_ids if file_id in listed
    ))
    if not targets:
        return {"status": "ok", "dismissed": 0}

    at = datetime.now(UTC).isoformat()
    changed = 0
    try:
        with get_search_db() as session:
            for file_id in targets:
                row = session.execute(
                    sql_text(
                        "SELECT tags, status FROM suggested_tags "
                        "WHERE file_id = :fid"
                    ),
                    {"fid": file_id},
                ).fetchone()
                if row is None:
                    continue
                try:
                    tags = json.loads(row[0])
                except (json.JSONDecodeError, TypeError):
                    tags = []
                if not isinstance(tags, list):
                    tags = []
                remaining = [
                    t for t in tags
                    if not (isinstance(t, str) and t.strip().lower() == key)
                ]
                if len(remaining) == len(tags):
                    continue
                status = "dismissed" if not remaining else row[1]
                session.execute(
                    sql_text(
                        "UPDATE suggested_tags SET tags = :tags, status = :status "
                        "WHERE file_id = :fid"
                    ),
                    {
                        "tags": json.dumps(remaining, ensure_ascii=False),
                        "status": status,
                        "fid": file_id,
                    },
                )
                session.execute(
                    sql_text(
                        "INSERT OR IGNORE INTO rejected_tags "
                        "(file_id, tag, rejected_at) VALUES (:fid, :tag, :at)"
                    ),
                    {"fid": file_id, "tag": key, "at": at},
                )
                changed += 1
    except Exception:
        logger.warning(
            "Failed to dismiss suggested tag %r for drive %s",
            body.tag, drive, exc_info=True,
        )
        raise HTTPException(
            status_code=500, detail="Failed to dismiss suggested tag"
        ) from None
    return {"status": "ok", "dismissed": changed}
