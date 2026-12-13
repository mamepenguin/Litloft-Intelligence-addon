"""Where the SPEC-ADDON-210 tests reach the frame-text vector backfill.

The spec names the module (``app/frame_text_backfill.py``) and the behavior, but not
its entry point, so the one name the tests depend on is bound here and nowhere else.
Renaming it in the implementation means editing this file only; no assertion lives
here.
"""

from __future__ import annotations

import importlib


def module():
    return importlib.import_module("app.frame_text_backfill")


async def run_loop() -> None:
    """The backfill loop the lifespan starts: one pass over the candidates, then it
    returns."""
    await module().frame_text_backfill_loop()


def ensure_index_manager(monkeypatch) -> None:
    """The indexing queue whose pause the backfill waits on, created when no lifespan
    has created one."""
    from app import dependencies
    from app.indexer import IndexManager

    if dependencies._index_manager is None:
        monkeypatch.setattr(dependencies, "_index_manager", IndexManager())


def pause_queue() -> None:
    from app import dependencies

    dependencies.get_index_manager().pause()


def resume_queue() -> None:
    from app import dependencies

    dependencies.get_index_manager().resume()
