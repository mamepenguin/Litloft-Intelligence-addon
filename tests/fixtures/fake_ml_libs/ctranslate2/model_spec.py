"""As the real ``ctranslate2/specs/model_spec.py``: ``import torch`` inside a ``try``."""
try:
    import torch  # noqa: F401
    torch_is_available = True
except ImportError:
    torch = None
    torch_is_available = False
