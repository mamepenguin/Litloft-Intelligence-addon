"""One-at-a-time first import of the libraries the encoders are built on.

transformers initialises lazily. A second thread that asks for one of its names during the
first thread's initialisation gets an ImportError instead of waiting, so loaders that run
concurrently must not each import it on their own.
"""

import importlib
import sys
import threading

_MODULES = ("transformers", "sentence_transformers")

_lock = threading.Lock()
_imported = False

_REFUSED_ROOTS = ("torch", "transformers")
_import_state = threading.local()


class _WhisperImportRefusal:
    """Refuse torch and transformers to the thread that is importing faster_whisper."""

    def find_spec(self, fullname, path=None, target=None):
        if not getattr(_import_state, "active", False):
            return None
        root = fullname.split(".", 1)[0]
        if root in _REFUSED_ROOTS and root not in sys.modules:
            raise ModuleNotFoundError(
                f"No module named {fullname!r}", name=fullname
            )
        return None


_finder = _WhisperImportRefusal()
if _finder not in sys.meta_path:
    sys.meta_path.insert(0, _finder)


def import_ml_libraries() -> None:
    global _imported
    with _lock:
        if _imported:
            return
        for name in _MODULES:
            importlib.import_module(name)
        _imported = True


def import_faster_whisper(submodule: str | None = None):
    """Import faster_whisper (or one of its submodules) without importing torch or transformers."""
    name = "faster_whisper" if submodule is None else f"faster_whisper.{submodule}"
    previous = getattr(_import_state, "active", False)
    _import_state.active = True
    try:
        return importlib.import_module(name)
    finally:
        _import_state.active = previous
