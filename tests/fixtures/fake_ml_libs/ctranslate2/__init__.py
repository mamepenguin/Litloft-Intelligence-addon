"""A fake ctranslate2 that behaves as the real one does at import.

It tries ``torch`` (through ``model_spec``) and ``transformers`` (through ``converters``), and
records what it saw. When a test put a gate into ``builtins._fake_gate`` it then announces that it
is inside the import and waits, so the test can import ``torch`` from another thread meanwhile.
"""
import builtins

from ctranslate2 import converters as _converters  # noqa: E402
from ctranslate2 import model_spec as _model_spec  # noqa: E402

torch_is_available = _model_spec.torch_is_available
transformers_is_available = _converters.transformers is not None

_gate = getattr(builtins, "_fake_gate", None)
if _gate is not None:
    _gate["inside"].set()
    _gate["go"].wait(30)
