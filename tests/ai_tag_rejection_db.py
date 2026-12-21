"""The world of ``ai_tag_index_db`` plus what the AI tag rejection tests (SPEC-ADDON-226,
SPEC-ADDON-227) read and break.

``rejected_tags`` is read and written only through plain SQL on the search DB, so a test
states every row, and a missing table makes the helper raise rather than pass.
"""

from __future__ import annotations

import logging

import pytest
from sqlalchemy import event, text

from tests.ai_tag_index_db import DRIVE, world  # noqa: F401
from tests.vec_partition_db import search_index  # noqa: F401

FILE = "f00000000001"
OTHER_FILE = "f00000000002"
THIRD_FILE = "f00000000003"


class Rejections:
    def __init__(self, world_):
        self._index = world_.index

    def all(self) -> set[tuple[str, str]]:
        with self._index.engine.connect() as conn:
            return {
                (r[0], r[1])
                for r in conn.execute(text("SELECT file_id, tag FROM rejected_tags"))
            }

    def of(self, file_id: str) -> set[str]:
        return {tag for f, tag in self.all() if f == file_id}

    def add(self, file_id: str, tag: str) -> None:
        self._index.sql(
            "INSERT OR IGNORE INTO rejected_tags(file_id, tag, rejected_at) "
            "VALUES (:f, :t, '2026-01-01T00:00:00')",
            f=file_id, t=tag,
        )

    def drop_table(self) -> None:
        self._index.sql("DROP TABLE rejected_tags")

    def fail_inserts(self) -> None:
        """Every insert into ``rejected_tags`` raises, as a full disk or a lock would."""
        self._index.sql(
            "CREATE TRIGGER injected_rejection_insert_failure BEFORE INSERT "
            "ON rejected_tags BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )

    def fail_row_writes(self) -> None:
        """Every update or delete of a ``suggested_tags`` row raises."""
        self._index.sql(
            "CREATE TRIGGER injected_row_update_failure BEFORE UPDATE "
            "ON suggested_tags BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )
        self._index.sql(
            "CREATE TRIGGER injected_row_delete_failure BEFORE DELETE "
            "ON suggested_tags BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )


class RejectionWorld:
    """``world`` with a client that turns a server error into a 500, and the helpers."""

    def __init__(self, world_, client):
        self._world = world_
        self.client = client
        self.rej = Rejections(world_)

    def __getattr__(self, name):
        return getattr(self._world, name)

    def dismiss_row(self, file_id: str, drive: str | None = DRIVE):
        """The file page's Dismiss of the whole AI tag section."""
        headers = {} if drive is None else {"X-Lit-Drive": drive}
        return self.client.post(f"/files/{file_id}/suggested-tags/dismiss", headers=headers)

    def dismiss_tag(self, file_id: str, tag: str, drive: str | None = DRIVE):
        """The AI tags page's Dismiss of one card."""
        headers = {} if drive is None else {"X-Lit-Drive": drive}
        return self.client.post(
            "/suggested-tag-index/dismiss",
            json={"file_id": file_id, "tag": tag}, headers=headers,
        )

    def statements(self):
        """Record every statement the search DB runs; call ``.stop()`` when done."""
        return _StatementLog(self._world.index.engine)


class _StatementLog:
    def __init__(self, engine):
        self._engine = engine
        self.sql: list[str] = []
        event.listen(engine, "before_cursor_execute", self._record)

    def _record(self, _conn, _cursor, statement, _params, _context, _many):
        self.sql.append(statement)

    def stop(self) -> None:
        event.remove(self._engine, "before_cursor_execute", self._record)

    def reads_of(self, table: str) -> list[str]:
        return [
            s for s in self.sql
            if s.lstrip().upper().startswith("SELECT") and table in s
        ]


@pytest.fixture()
def rw(world):  # noqa: F811
    from fastapi.testclient import TestClient

    from app.main import app

    return RejectionWorld(world, TestClient(app, raise_server_exceptions=False))


def warnings_naming(caplog, *needles: str) -> list[logging.LogRecord]:
    """WARNING records whose message holds one of ``needles``."""
    return [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and any(n in r.getMessage() for n in needles)
    ]
