"""Memory management utilities for the intelligence addon."""

import ctypes
import gc
import logging

logger = logging.getLogger(__name__)


def malloc_trim() -> None:
    """Return freed memory pages to the OS via glibc malloc_trim.

    Python's gc.collect() frees objects but glibc's allocator tends to
    hold pages in its own free-list rather than returning them to the OS.
    Calling malloc_trim(0) forces those pages back, lowering RSS after
    model unloads. Silent no-op on non-glibc platforms (musl, macOS).
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def release_freed_memory() -> None:
    """Collect garbage, then hand the pages it freed back to the OS.

    Call it after the last reference to a large part (an engine, a session)
    is dropped and every lock taken to drop it is released. Neither step may
    stop the caller: a failure in one does not skip the other.
    """
    try:
        gc.collect()
    except Exception:
        pass
    try:
        malloc_trim()
    except Exception:
        pass
