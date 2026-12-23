"""As the real converters: ``transformers`` is imported inside a ``try``."""
try:
    import transformers  # noqa: F401
except ImportError:
    transformers = None
