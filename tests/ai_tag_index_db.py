"""A real search DB and a stand-in core DB behind the addon's HTTP app, for the AI tag
index tests (SPEC-ADDON-218, SPEC-ADDON-219).

The search DB is the one ``init_search_db`` builds. The core DB holds only the tables the
spec names as read (``files``, ``tags``, ``file_tags``), so a test states every row the
index may see.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

import app.database as database
from app.config import FeaturesConfig
from app.models import IndexedFile
from tests.search_endpoint_db import patch_everywhere
from tests.vec_partition_db import search_index  # noqa: F401

DRIVE = "family"
OTHER = "elsewhere"

TAGS = "/suggested-tag-index/tags"
FILES = "/suggested-tag-index/files"
DISMISS = "/suggested-tag-index/dismiss"

_WRITE_VERBS = ("INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER")


class CoreDb:
    """The core tables the index reads. ``mode`` makes the core unreadable."""

    def __init__(self, tmp_path):
        self.engine = create_engine(
            f"sqlite:///{tmp_path / 'core.db'}",
            connect_args={"check_same_thread": False},
        )
        self.empty = create_engine(
            f"sqlite:///{tmp_path / 'core-without-tables.db'}",
            connect_args={"check_same_thread": False},
        )
        with self.engine.begin() as conn:
            conn.execute(text(
                "CREATE TABLE files (id TEXT PRIMARY KEY, drive TEXT NOT NULL, "
                "file_path TEXT, deleted_at TEXT, missing_since TEXT)"
            ))
            conn.execute(text(
                "CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                "drive TEXT)"
            ))
            conn.execute(text(
                "CREATE TABLE file_tags (file_id TEXT NOT NULL, tag_id INTEGER NOT NULL)"
            ))
        self.mode = "ok"
        self.statements: list[str] = []
        event.listen(self.engine, "before_cursor_execute", self._log)
        self._next_tag = 1

    def _log(self, _conn, _cursor, statement, _params, _context, _many):
        self.statements.append(statement)

    def writes(self) -> list[str]:
        return [s for s in self.statements if s.lstrip().upper().startswith(_WRITE_VERBS)]

    @contextmanager
    def session(self):
        if self.mode == "raises":
            raise OperationalError("connect", {}, Exception("unable to open database file"))
        engine = self.engine if self.mode == "ok" else self.empty
        s = sessionmaker(bind=engine, expire_on_commit=False)()
        try:
            yield s
        finally:
            s.close()

    def add_file(self, file_id, drive, *, state="active"):
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO files(id, drive, file_path, deleted_at, missing_since) "
                    "VALUES (:i, :d, :p, :del, :mis)"
                ),
                {
                    "i": file_id, "d": drive, "p": f"{file_id}.md",
                    "del": "2026-01-01T00:00:00" if state == "trash" else None,
                    "mis": "2026-01-01T00:00:00" if state == "missing" else None,
                },
            )

    def apply_tag(self, file_id, name, *, tags_drive="same-as-file"):
        with self.engine.begin() as conn:
            drive = conn.execute(
                text("SELECT drive FROM files WHERE id = :i"), {"i": file_id}
            ).scalar()
            conn.execute(
                text("INSERT INTO tags(id, name, drive) VALUES (:t, :n, :d)"),
                {"t": self._next_tag, "n": name,
                 "d": drive if tags_drive == "same-as-file" else tags_drive},
            )
            conn.execute(
                text("INSERT INTO file_tags(file_id, tag_id) VALUES (:f, :t)"),
                {"f": file_id, "t": self._next_tag},
            )
            self._next_tag += 1

    def snapshot(self) -> dict[str, list[tuple]]:
        with self.engine.connect() as conn:
            return {
                table: sorted(map(tuple, conn.execute(text(f"SELECT * FROM {table}"))))
                for table in ("files", "tags", "file_tags")
            }


class World:
    def __init__(self, index, core: CoreDb):
        self.index = index
        self.core = core

    def suggest(
        self, file_id: str, tags, *, drive: str = DRIVE, status: str = "pending",
        active: bool = True, core: str = "active", core_drive: str | None = None,
        applied=(), applied_tags_drive: str = "same-as-file",
    ) -> None:
        """One indexed file with a candidate row, and the core's view of it.

        ``core`` is ``active``, ``trash``, ``missing`` or ``absent`` (no core row).
        ``tags`` may be a list or a raw string, to store text that is not JSON.
        """
        self.index.add_file(file_id, drive=drive, active=active, mime_type="text/markdown")
        raw = tags if isinstance(tags, str) else json.dumps(tags, ensure_ascii=False)
        self.index.sql(
            "INSERT INTO suggested_tags(file_id, tags, model, context_type, created_at, "
            "status) VALUES (:f, :t, 'm', 'text', '2026-01-01T00:00:00', :s)",
            f=file_id, t=raw, s=status,
        )
        if core != "absent":
            self.core.add_file(file_id, core_drive or drive, state=core)
            for name in applied:
                self.core.apply_tag(file_id, name, tags_drive=applied_tags_drive)

    def row(self, file_id: str) -> tuple[list[str], str] | None:
        with self.index.engine.connect() as conn:
            found = conn.execute(
                text("SELECT tags, status FROM suggested_tags WHERE file_id = :f"),
                {"f": file_id},
            ).fetchone()
        return None if found is None else (json.loads(found[0]), found[1])

    def rows(self) -> dict[str, tuple[str, str]]:
        with self.index.engine.connect() as conn:
            return {
                r[0]: (r[1], r[2]) for r in conn.execute(
                    text("SELECT file_id, tags, status FROM suggested_tags")
                )
            }

    def bulk(self, count: int, tag: str, *, prefix: str = "bulk") -> list[str]:
        """``count`` active files in ``DRIVE``, each with one candidate, in bulk."""
        ids = [f"{prefix}{n:08d}" for n in range(count)]
        with database.get_search_db() as s:
            s.add_all([
                IndexedFile(
                    file_id=i, drive=DRIVE, filename=f"{i}.md",
                    file_path=f"/drives/{DRIVE}/{i}.md", file_type="document",
                    mime_type="text/markdown", file_size=1, active=True,
                )
                for i in ids
            ])
        with self.index.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO suggested_tags(file_id, tags, model, context_type, "
                    "created_at, status) VALUES (:f, :t, 'm', 'text', "
                    "'2026-01-01T00:00:00', 'pending')"
                ),
                [{"f": i, "t": json.dumps([tag])} for i in ids],
            )
        with self.core.engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO files(id, drive, file_path) VALUES (:i, :d, :p)"
                ),
                [{"i": i, "d": DRIVE, "p": f"{i}.md"} for i in ids],
            )
        return ids


class Api:
    def __init__(self, client):
        self._client = client

    def get(self, path, params=None, drive: str | None = DRIVE):
        headers = {} if drive is None else {"X-Lit-Drive": drive}
        return self._client.get(path, params=params or {}, headers=headers)

    def post(self, path, body, drive: str | None = DRIVE):
        headers = {} if drive is None else {"X-Lit-Drive": drive}
        return self._client.post(path, json=body, headers=headers)

    def tags(self, q: str | None = None, drive: str | None = DRIVE):
        return self.get(TAGS, {} if q is None else {"q": q}, drive)

    def files(self, tag: str, drive: str | None = DRIVE):
        return self.get(FILES, {"tag": tag}, drive)

    def dismiss(self, file_id: str, tag: str, drive: str | None = DRIVE):
        return self.post(DISMISS, {"file_id": file_id, "tag": tag}, drive)


@pytest.fixture()
def world(search_index, tmp_path, monkeypatch, make_settings):  # noqa: F811
    from fastapi.testclient import TestClient

    from app.main import app

    core = CoreDb(tmp_path)
    patch_everywhere(monkeypatch, "get_litloft_db", core.session)

    def _no_llm(*_args, **_kwargs):
        raise AssertionError("the AI tag index must not resolve an LLM")

    patch_everywhere(monkeypatch, "resolve", _no_llm)

    def set_auto_tags(mode: str) -> None:
        patch_everywhere(
            monkeypatch, "settings",
            make_settings(features=FeaturesConfig(auto_tags=mode)),
        )

    set_auto_tags("manual")
    w = World(search_index, core)
    w.api = Api(TestClient(app))
    w.set_auto_tags = set_auto_tags
    return w
