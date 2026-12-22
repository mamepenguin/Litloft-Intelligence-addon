"""BLIP image captioning module.

Captions are made by a helper process that owns the model and exits after an
idle period, so the server process never imports torch or transformers for
BLIP. Only active when models.blip is set in search-config.yml.
"""

from __future__ import annotations

import logging
import sys
import threading

from PIL import Image

import app.config as config
from app.helpers.manager import HelperManager

logger = logging.getLogger(__name__)

_manager: HelperManager | None = None
_manager_lock = threading.Lock()
_closed = False


def reset() -> None:
    """Reopen the module for a new server lifespan."""
    global _closed
    with _manager_lock:
        _closed = False


def shutdown() -> None:
    """Mark the module closed and stop the helper manager if one exists."""
    global _closed, _manager
    with _manager_lock:
        _closed = True
        manager = _manager
        _manager = None
        if manager is not None:
            manager.shutdown()


def is_closed() -> bool:
    """Whether the module is closed until the next reset()."""
    # Not under _manager_lock: shutdown holds that lock while it waits for the
    # helper to exit, and the event loop must keep running meanwhile.
    return _closed


def is_enabled() -> bool:
    """Check if BLIP model is configured.

    Returns:
        True if models.blip is set to a non-empty string.
    """
    return bool(config.settings.models.blip)


def _default_command() -> list[str]:
    settings = config.settings
    return [
        sys.executable,
        "-m",
        "app.helpers.blip",
        "--model",
        settings.models.blip,
        "--cache-dir",
        str(settings.model_cache_dir),
        "--backend",
        "app.helpers.blip_model",
    ]


def _get_manager() -> HelperManager | None:
    global _manager
    manager = _manager
    if manager is not None:
        return manager
    if _closed:
        return None
    with _manager_lock:
        if _manager is not None:
            return _manager
        if _closed:
            return None
        _manager = HelperManager(command=_default_command())
        return _manager


def unload_model() -> None:
    """Ask the helper to stop; safe when no helper is loaded."""
    manager = _manager
    if manager is None:
        return
    manager.stop_if_idle()


def check_idle_unload() -> None:
    """Stop the helper when it has been idle longer than the configured limit."""
    idle_timeout = config.settings.memory.blip_idle_unload
    if idle_timeout <= 0:
        return
    manager = _manager
    if manager is None:
        return
    manager.check_idle(idle_timeout)


def generate_caption(image: Image.Image) -> str | None:
    """Generate a caption for a single image.

    Args:
        image: PIL Image in RGB mode.

    Returns:
        Caption string, or None if BLIP is disabled or captioning fails.
    """
    if not is_enabled():
        return None

    try:
        manager = _get_manager()
        if manager is None:
            return None
        settings = config.settings
        text = manager.caption(
            image,
            max_tokens=settings.models.blip_max_tokens,
            num_beams=settings.models.blip_num_beams,
        )
        if not text:
            return None
        stripped = text.strip()
        return stripped or None
    except Exception as exc:
        logger.error("BLIP captioning failed: %s", exc)
        return None
