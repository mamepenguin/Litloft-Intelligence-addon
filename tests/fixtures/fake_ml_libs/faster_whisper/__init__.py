"""A fake faster_whisper: it imports ctranslate2 as the real one does."""
import os

import ctranslate2  # noqa: F401

if os.environ.get("FAKE_FW_FAIL"):
    raise RuntimeError("faster_whisper fake failure")

from faster_whisper import probe  # noqa: E402,F401


class WhisperModel:
    pass


class BatchedInferencePipeline:
    pass
