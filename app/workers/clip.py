"""CLIP analysis worker for image and video frame embeddings.

Extracts visual features using CLIP (configurable via search-config.yml).
Supports built-in open_clip models and HuggingFace Hub models (hf-hub:).
For videos, uses hybrid frame extraction: scene detection + minimum interval.
"""

import asyncio
import io
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from app.encoders import siglip as _siglip_encoder
from app.encoders import store as _encoder_store
from app.vec_partition import (
    FRAME_TABLE,
    float16_bytes,
    frames_moved,
    insert_frame_sql,
    insert_vector_sql,
    is_clip_drive_keyed,
    quantize_int8,
)
from app.config import settings, validate_file_path
from app.database import get_search_db, get_search_db_read
from app.utils import memory as _memory
from app.frame_cache import frame_cache_dir, round_ms, tile_cache_dir
from app.models import Embedding, IndexedFile
from app.video_frames import extract_frame
from app.workers import blip, ml_imports
from app.workers.whisper import LOFT_MIME, _NoLongerALoft, _skip_no_longer_loft
from app.youtube_source import (
    STORYBOARD_LOOKUP_LIMIT_SECONDS,
    YOUTUBE_PROVIDER,
    LoftUnreadable,
    kept_tiles,
    known_duration,
    read_loft,
    run_lookup,
    storyboard_of,
)
from sqlalchemy import text as sql_text

logger = logging.getLogger(__name__)

# Model state (lazy-loaded, thread-safe)
_lock = threading.Lock()
# open_clip backend state
_model: object | None = None
_preprocess: object | None = None
_tokenizer: object | None = None
_loaded = False
# SigLIP / transformers backend state
_siglip_processor: object | None = None
_siglip_text_model: object | None = None   # SiglipTextModel – search path, always loaded
_siglip_text_loaded = False
_siglip_full_model: object | None = None   # AutoModel (vision+text) – indexing only
_siglip_full_loaded = False
_siglip_full_last_used = 0.0
_siglip_image_calls = 0

# ONNX encoder state, per encoder and model, per process.
_clip_text_encoder_lock = threading.Lock()
_clip_image_encoder_lock = threading.Lock()
_clip_text_encoder_state: dict[str, str] = {}
_clip_image_encoder_state: dict[str, str] = {}
_onnx_text_session: object | None = None
_onnx_text_tokenizer: object | None = None
_onnx_text_table: object | None = None
_onnx_text_meta: dict | None = None
_onnx_text_model: str | None = None
_onnx_image_session: object | None = None
_onnx_image_meta: dict | None = None
_onnx_image_model: str | None = None
_onnx_image_calls = 0
_onnx_image_last_used = 0.0

# Model name → embedding dimension mapping
_CLIP_DIMS: dict[str, int] = {
    "openai/clip-vit-b-32": 512,
    "openai/clip-vit-b-16": 512,
    "llm-jp/llm-jp-clip-vit-base-patch16": 512,
    "llm-jp/llm-jp-clip-vit-large-patch14": 1024,
    # SigLIP 2 family (transformers backend)
    "llm-jp/waon-siglip2-base-patch16-256": 768,
    "google/siglip2-base-patch16-256": 768,
    "google/siglip2-base-patch16-384": 768,
    "google/siglip2-base-patch16-224": 768,
}

_SIGLIP_PREFIXES = ("google/siglip", "llm-jp/waon-siglip")


def _is_siglip_model(model_name: str) -> bool:
    """Return True for models that use the SigLIP / transformers backend."""
    return model_name.startswith(_SIGLIP_PREFIXES)


# Default dimension (overwritten after model loads with actual value)
CLIP_DIM = _CLIP_DIMS.get(settings.models.clip, 512)


# Image file types that CLIP can process directly
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}

# Video types that need frame extraction
VIDEO_TYPES = {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska"}

# Mime types that have no PIL-friendly source file but DO have a
# pre-rendered ``data/thumbnails/<id>.jpg`` we can embed instead.
# Spec ``2026-05-02-thumbnail-clip-default-shallow-search.md``.
# - ``application/vnd.litloft.loft+json``: remote URL pointer files;
#   thumbnail is downloaded by ``_save_loft_thumbnail`` (media_import).
# - ``image/heic`` / ``image/heif``: avoid Pillow on raw HEIC (libheif
#   binding inconsistencies on some platforms); the JPEG thumbnail
#   that core already generated is a reliable substitute.
THUMBNAIL_FALLBACK_TYPES = {
    "application/vnd.litloft.loft+json",
    "image/heic",
    "image/heif",
}



def _ensure_loaded() -> tuple[object, object, object]:
    """Lazy-load the CLIP model on first use.

    Supports two loading styles:
    - Built-in open_clip models: "openai/clip-vit-b-32" etc.
    - HuggingFace Hub models: loaded via "hf-hub:" prefix.

    Returns:
        Tuple of (model, preprocess, tokenizer).
    """
    global _model, _preprocess, _tokenizer, _loaded, CLIP_DIM

    if _loaded and _model is not None:
        return _model, _preprocess, _tokenizer

    with _lock:
        if _loaded and _model is not None:
            return _model, _preprocess, _tokenizer

        try:
            ml_imports.import_ml_libraries()
            import open_clip

            model_name = settings.models.clip
            cache_dir = str(settings.model_cache_dir)

            logger.info("Loading CLIP model: %s", model_name)

            # Built-in open_clip models (openai/*)
            builtin_map = {
                "openai/clip-vit-b-32": ("ViT-B-32", "openai"),
                "openai/clip-vit-b-16": ("ViT-B-16", "openai"),
            }

            if model_name in builtin_map:
                oc_model, oc_pretrained = builtin_map[model_name]
                _model, _, _preprocess = open_clip.create_model_and_transforms(
                    oc_model,
                    pretrained=oc_pretrained,
                    cache_dir=cache_dir,
                    device="cpu",
                )
                _tokenizer = open_clip.get_tokenizer(oc_model)
            else:
                # HuggingFace Hub models (llm-jp/*, etc.)
                hf_name = f"hf-hub:{model_name}"
                _model, _preprocess = open_clip.create_model_from_pretrained(
                    hf_name,
                    cache_dir=cache_dir,
                )
                _tokenizer = open_clip.get_tokenizer(hf_name)

            _model.eval()

            # Detect actual embedding dimension from the model
            CLIP_DIM = _detect_clip_dim(_model)

            _loaded = True
            logger.info(
                "CLIP model loaded successfully (dim=%d)", CLIP_DIM
            )
            return _model, _preprocess, _tokenizer

        except Exception as e:
            logger.error("Failed to load CLIP model: %s", e)
            raise RuntimeError(f"CLIP model load failed: {e}") from e


def _detect_clip_dim(model: object) -> int:
    """Detect the embedding dimension from a loaded CLIP model.

    Runs a dummy forward pass through encode_image to get the actual
    output dimension after projection. This is more reliable than
    inspecting visual.output_dim, which may return the pre-projection
    backbone dimension (e.g. 512 for ViT-B) rather than the final
    projected dimension (e.g. 768 for llm-jp models).

    Args:
        model: A loaded open_clip model.

    Returns:
        The embedding dimension (e.g. 512, 768, 1024).
    """
    import torch

    # Preferred: dummy forward pass through image encoder for actual output dim
    try:
        dummy = torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            out = model.encode_image(dummy)
        return out.shape[-1]
    except Exception:
        pass

    # Fallback: dummy forward pass through text encoder
    try:
        dummy = torch.zeros(1, 77, dtype=torch.long)
        with torch.no_grad():
            out = model.encode_text(dummy)
        return out.shape[-1]
    except Exception:
        pass

    # Last resort: use the static mapping
    return _CLIP_DIMS.get(settings.models.clip, 512)


# ---------------------------------------------------------------------------
# SigLIP / transformers backend
# ---------------------------------------------------------------------------

def _detect_clip_dim_siglip(text_model: object) -> int:
    """Detect embedding dim from a SiglipTextModel via dummy forward pass."""
    import torch
    try:
        dummy_ids = torch.zeros(1, 64, dtype=torch.long)
        dummy_mask = torch.ones(1, 64, dtype=torch.long)
        with torch.no_grad():
            out = text_model(input_ids=dummy_ids, attention_mask=dummy_mask)
        return out[1].shape[-1]
    except Exception:
        return _CLIP_DIMS.get(settings.models.clip, 768)


def _onnx_encoders_enabled() -> bool:
    return bool(settings.models.onnx_encoders)


def _text_encoder_taken_over(model_name: str) -> bool:
    return _onnx_encoders_enabled() and _clip_text_encoder_state.get(
        model_name
    ) in ("ready", "onnx")


def _image_encoder_taken_over(model_name: str) -> bool:
    return _onnx_encoders_enabled() and _clip_image_encoder_state.get(
        model_name
    ) in ("ready", "onnx")


def mark_onnx_ready(model_name: str) -> None:
    """Record that the startup task installed a valid SigLIP directory."""
    if _clip_text_encoder_state.get(model_name) not in ("onnx", "torch"):
        _clip_text_encoder_state[model_name] = "ready"
    if _clip_image_encoder_state.get(model_name) not in ("onnx", "torch"):
        _clip_image_encoder_state[model_name] = "ready"


def _ensure_siglip_processor_loaded() -> object:
    global _siglip_processor
    if _siglip_processor is not None:
        return _siglip_processor
    with _lock:
        if _siglip_processor is not None:
            return _siglip_processor
        ml_imports.import_ml_libraries()
        from transformers import AutoProcessor

        model_name = settings.models.clip
        cache_dir = str(settings.model_cache_dir)
        _siglip_processor = AutoProcessor.from_pretrained(
            model_name, cache_dir=cache_dir
        )
        return _siglip_processor


def _get_onnx_text_encoder(model_name: str):
    global _onnx_text_session, _onnx_text_tokenizer, _onnx_text_table
    global _onnx_text_meta, _onnx_text_model, CLIP_DIM
    global _siglip_text_model, _siglip_text_loaded

    if not _onnx_encoders_enabled():
        return None
    state = _clip_text_encoder_state.get(model_name)
    if state in ("not_ready", "torch"):
        return None
    if state == "onnx":
        if _onnx_text_session is not None and _onnx_text_model == model_name:
            return (
                _onnx_text_session,
                _onnx_text_tokenizer,
                _onnx_text_table,
                _onnx_text_meta,
            )
        return None

    with _clip_text_encoder_lock:
        state = _clip_text_encoder_state.get(model_name)
        if state in ("not_ready", "torch"):
            return None
        if state == "onnx":
            if _onnx_text_session is not None and _onnx_text_model == model_name:
                return (
                    _onnx_text_session,
                    _onnx_text_tokenizer,
                    _onnx_text_table,
                    _onnx_text_meta,
                )
            return None
        meta = None
        if state is None:
            meta = _encoder_store.valid_meta(model_name, "siglip")
            if meta is None:
                _clip_text_encoder_state[model_name] = "not_ready"
                return None
            _clip_text_encoder_state[model_name] = "ready"
        elif state == "ready":
            if _onnx_text_session is not None and _onnx_text_model == model_name:
                _clip_text_encoder_state[model_name] = "onnx"
                return (
                    _onnx_text_session,
                    _onnx_text_tokenizer,
                    _onnx_text_table,
                    _onnx_text_meta,
                )
            meta = _encoder_store.valid_meta(model_name, "siglip")
            if meta is None:
                _clip_text_encoder_state[model_name] = "not_ready"
                return None
        else:
            return None
        try:
            session, tokenizer, table = _siglip_encoder.create_text_encoder(
                _encoder_store.artifact_dir(model_name),
                meta,
            )
        except Exception as exc:
            _clip_text_encoder_state[model_name] = "torch"
            logger.warning(
                "CLIP text encoder could not create the ONNX session; "
                "backend=torch: %s",
                exc,
            )
            return None
        _onnx_text_session = session
        _onnx_text_tokenizer = tokenizer
        _onnx_text_table = table
        _onnx_text_meta = meta
        _onnx_text_model = model_name
        CLIP_DIM = int(meta["dim"])
        _siglip_text_model = None
        _siglip_text_loaded = False
        _clip_text_encoder_state[model_name] = "onnx"
        logger.info(
            "CLIP text encoder switched to ONNX: backend=onnx "
            "build_seconds=%s lowest_cosine=%s",
            meta.get("build_seconds"),
            meta.get("lowest_cosine"),
        )
        return (session, tokenizer, table, meta)


def _ensure_onnx_image_session_locked(model_name: str):
    global _onnx_image_session, _onnx_image_meta, _onnx_image_model
    global _onnx_image_last_used, CLIP_DIM
    global _siglip_full_model, _siglip_full_loaded

    state = _clip_image_encoder_state.get(model_name)
    if state in ("not_ready", "torch"):
        return None
    if state == "onnx":
        if _onnx_image_session is None:
            session = _siglip_encoder.create_image_encoder(
                _encoder_store.artifact_dir(model_name)
            )
            _onnx_image_session = session
            _onnx_image_last_used = time.monotonic()
        return _onnx_image_session, _onnx_image_meta
    meta = None
    if state is None:
        meta = _encoder_store.valid_meta(model_name, "siglip")
        if meta is None:
            _clip_image_encoder_state[model_name] = "not_ready"
            return None
        _clip_image_encoder_state[model_name] = "ready"
        state = "ready"
    if state != "ready":
        return None
    if _onnx_image_session is not None and _onnx_image_model == model_name:
        _clip_image_encoder_state[model_name] = "onnx"
        return _onnx_image_session, _onnx_image_meta
    if meta is None:
        meta = _encoder_store.valid_meta(model_name, "siglip")
        if meta is None:
            _clip_image_encoder_state[model_name] = "not_ready"
            return None
    try:
        session = _siglip_encoder.create_image_encoder(
            _encoder_store.artifact_dir(model_name)
        )
    except Exception as exc:
        _clip_image_encoder_state[model_name] = "torch"
        logger.warning(
            "CLIP image encoder could not create the ONNX session; "
            "backend=torch: %s",
            exc,
        )
        return None
    _onnx_image_session = session
    _onnx_image_meta = meta
    _onnx_image_model = model_name
    _onnx_image_last_used = time.monotonic()
    CLIP_DIM = int(meta["dim"])
    _siglip_full_model = None
    _siglip_full_loaded = False
    _clip_image_encoder_state[model_name] = "onnx"
    logger.info(
        "CLIP image encoder switched to ONNX: backend=onnx "
        "build_seconds=%s lowest_cosine=%s",
        meta.get("build_seconds"),
        meta.get("lowest_cosine"),
    )
    return session, meta


def _acquire_onnx_image_encoder(model_name: str):
    global _onnx_image_calls
    if not _onnx_encoders_enabled():
        return None
    with _clip_image_encoder_lock:
        got = _ensure_onnx_image_session_locked(model_name)
        if got is None:
            return None
        _onnx_image_calls += 1
        return got


def _ensure_siglip_text_loaded():
    """Lazy-load SiglipTextModel + AutoProcessor (search path, stays resident).

    Returns:
        (text_model, processor), or None when the ONNX path took over.
    """
    global _siglip_text_model, _siglip_processor, _siglip_text_loaded, CLIP_DIM

    model_name = settings.models.clip
    if _siglip_text_loaded and _siglip_text_model is not None:
        return _siglip_text_model, _siglip_processor

    with _clip_text_encoder_lock:
        if _siglip_text_loaded and _siglip_text_model is not None:
            return _siglip_text_model, _siglip_processor
        if _text_encoder_taken_over(model_name):
            return None
        with _lock:
            if _siglip_text_loaded and _siglip_text_model is not None:
                return _siglip_text_model, _siglip_processor
            if _text_encoder_taken_over(model_name):
                return None
            ml_imports.import_ml_libraries()
            from transformers import AutoProcessor, SiglipTextModel

            model_name = settings.models.clip
            cache_dir = str(settings.model_cache_dir)
            logger.info("Loading SigLIP text encoder: %s", model_name)

            if _siglip_processor is None:
                _siglip_processor = AutoProcessor.from_pretrained(
                    model_name, cache_dir=cache_dir
                )
            _siglip_text_model = SiglipTextModel.from_pretrained(
                model_name, cache_dir=cache_dir
            )
            _siglip_text_model.eval()

            CLIP_DIM = _detect_clip_dim_siglip(_siglip_text_model)
            _siglip_text_loaded = True
            logger.info("SigLIP text encoder loaded (dim=%d)", CLIP_DIM)
            return _siglip_text_model, _siglip_processor


def _ensure_siglip_full_loaded():
    """Lazy-load full AutoModel for image encoding (indexing path only).

    Ensures the processor is loaded first so _siglip_processor is always
    available when this returns.

    Returns:
        (full_model, processor), or None when the ONNX path took over.
    """
    global _siglip_full_model, _siglip_full_loaded

    model_name = settings.models.clip
    if _siglip_full_loaded and _siglip_full_model is not None:
        return _siglip_full_model, _siglip_processor
    if not _text_encoder_taken_over(model_name) and not (
        _siglip_text_loaded and _siglip_text_model is not None
    ):
        _ensure_siglip_text_loaded()

    with _clip_image_encoder_lock:
        if _siglip_full_loaded and _siglip_full_model is not None:
            return _siglip_full_model, _siglip_processor
        if _image_encoder_taken_over(model_name):
            return None
        if _siglip_processor is None:
            _ensure_siglip_processor_loaded()
        with _lock:
            if _siglip_full_loaded and _siglip_full_model is not None:
                return _siglip_full_model, _siglip_processor
            if _image_encoder_taken_over(model_name):
                return None
            from transformers import AutoModel

            model_name = settings.models.clip
            cache_dir = str(settings.model_cache_dir)
            logger.info("Loading SigLIP full model for indexing: %s", model_name)

            _siglip_full_model = AutoModel.from_pretrained(
                model_name, cache_dir=cache_dir
            )
            _siglip_full_model.eval()
            _siglip_full_loaded = True
            _siglip_full_last_used = time.monotonic()
            logger.info("SigLIP full model loaded (vision + text)")
            return _siglip_full_model, _siglip_processor


def _embed_text_siglip(text: str) -> np.ndarray:
    """Text embedding via SiglipTextModel (search path, no vision encoder needed)."""
    import torch

    loaded = _ensure_siglip_text_loaded()
    if loaded is None:
        return None
    text_model, processor = loaded
    # max_length=64 is mandatory: omitting it silently disables padding and
    # produces near-random embeddings (nDCG ≈ 0.02 observed in eval).
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding="max_length",
        max_length=64,
        truncation=True,
    )
    text_inputs = {k: v for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
    with torch.no_grad():
        out = text_model(**text_inputs)
        feats = out[1]  # pooler_output – identical to full_model.get_text_features()
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.squeeze().cpu().numpy().astype(np.float32)


def _embed_image_siglip(image: Image.Image) -> np.ndarray:
    """Image embedding via full AutoModel (indexing path, vision encoder required)."""
    import torch

    loaded = _ensure_siglip_full_loaded()
    if loaded is None:
        return None
    full_model, processor = loaded
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        feats = full_model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.squeeze().cpu().numpy().astype(np.float32)


def _embed_image_siglip_torch(image: Image.Image) -> np.ndarray:
    global _siglip_image_calls, _siglip_full_last_used
    with _lock:
        _siglip_image_calls += 1
        _siglip_full_last_used = time.monotonic()
    try:
        return _embed_image_siglip(image)
    finally:
        with _lock:
            _siglip_image_calls -= 1
            _siglip_full_last_used = time.monotonic()


def unload_full_model() -> bool:
    """Release the SigLIP vision tower, unless an image is being embedded."""
    global _siglip_full_model, _siglip_full_loaded
    with _lock:
        if _siglip_image_calls > 0 or _siglip_full_model is None:
            return False
        _siglip_full_model = None
        _siglip_full_loaded = False
    _memory.release_freed_memory()
    return True


def check_idle_unload() -> None:
    """Release the SigLIP vision tower after ``memory.clip_image_idle_unload``."""
    global _onnx_image_session
    idle_timeout = settings.memory.clip_image_idle_unload
    if idle_timeout <= 0:
        return
    # The tick runs on the event loop; a session or model load holds this lock
    # for seconds, so a held lock skips the tick instead of stalling the loop.
    if not _clip_image_encoder_lock.acquire(blocking=False):
        return
    released_session = False
    try:
        if (
            _onnx_image_session is not None
            and _onnx_image_calls == 0
            and time.monotonic() - _onnx_image_last_used > idle_timeout
        ):
            _onnx_image_session = None
            released_session = True
            logger.info("Releasing SigLIP vision session (idle timeout)")
    finally:
        _clip_image_encoder_lock.release()
    if released_session:
        _memory.release_freed_memory()
    if _siglip_full_model is None:
        return
    if _siglip_image_calls > 0:
        return
    if time.monotonic() - _siglip_full_last_used <= idle_timeout:
        return
    if unload_full_model():
        logger.info("Releasing SigLIP full model (idle timeout)")


def load_image_model() -> None:
    """Load the image encoder :func:`embed_image` encodes with.

    A caller that must know whether the model *can* be loaded — rather than
    learning it from the first embedding, which it would then have to undo —
    does that decision here.

    Raises:
        Whatever the backend raises when the model cannot be loaded.
    """
    model_name = settings.models.clip
    if _is_siglip_model(model_name):
        for _ in range(2):
            if _onnx_encoders_enabled():
                with _clip_image_encoder_lock:
                    got = _ensure_onnx_image_session_locked(model_name)
                if got is not None:
                    return
            loaded = _ensure_siglip_full_loaded()
            if loaded is not None:
                return
        raise RuntimeError("CLIP image encoder unavailable")
    _ensure_loaded()


def embed_image(image: Image.Image) -> np.ndarray:
    """Generate CLIP embedding for a single image.

    Args:
        image: PIL Image object.

    Returns:
        Normalized embedding vector of shape (CLIP_DIM,).
    """
    global _onnx_image_calls, _onnx_image_last_used
    model_name = settings.models.clip
    if _is_siglip_model(model_name):
        for _ in range(2):
            if _onnx_encoders_enabled():
                got = _acquire_onnx_image_encoder(model_name)
                if got is not None:
                    session, meta = got
                    try:
                        return _siglip_encoder.encode_image(session, meta, image)
                    finally:
                        with _clip_image_encoder_lock:
                            _onnx_image_calls -= 1
                            _onnx_image_last_used = time.monotonic()
            result = _embed_image_siglip_torch(image)
            if result is not None:
                return result
        raise RuntimeError("CLIP image encoder unavailable")

    import torch

    model, preprocess, _ = _ensure_loaded()

    preprocessed = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        features = model.encode_image(preprocessed)
        features = features / features.norm(dim=-1, keepdim=True)

    return features.squeeze().cpu().numpy().astype(np.float32)


def _encode_text_clip_siglip(text: str) -> np.ndarray:
    model_name = settings.models.clip
    for _ in range(2):
        if _onnx_encoders_enabled():
            onnx = _get_onnx_text_encoder(model_name)
            if onnx is not None:
                session, tokenizer, table, meta = onnx
                return _siglip_encoder.encode_text(
                    session, tokenizer, table, meta, text
                )
        result = _embed_text_siglip(text)
        if result is not None:
            return result
    raise RuntimeError("CLIP text encoder unavailable")


@lru_cache(maxsize=512)
def embed_text_clip(text: str) -> np.ndarray:
    """Generate CLIP text embedding for a search query.

    Results are cached (LRU, 512 entries) — the returned array is
    read-only to prevent accidental cache corruption.

    Args:
        text: Search query text.

    Returns:
        Normalized embedding vector of shape (CLIP_DIM,).
    """
    if _is_siglip_model(settings.models.clip):
        arr = _encode_text_clip_siglip(text)
        arr.flags.writeable = False
        return arr

    import torch

    model, _, tokenizer = _ensure_loaded()

    tokens = tokenizer([text])

    with torch.no_grad():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)

    arr = features.squeeze().cpu().numpy().astype(np.float32)
    arr.flags.writeable = False
    return arr


def _extract_frame_paths(
    video_path: str, duration: float | None, output_dir: Path
) -> list[tuple[float, Path]]:
    """Extract key frames from a video to disk using hybrid scene detection.

    Uses ffmpeg scene detection with a fill that leaves no gap longer than
    ``min_interval``, and thins the time-ordered list evenly when it exceeds
    ``max_frames``. Frames are saved as JPEG files in output_dir. The caller
    is responsible for managing the lifetime of output_dir.

    Args:
        video_path: Path to the video file.
        duration: Video duration in seconds (None if unknown).
        output_dir: Directory to save extracted frame files.

    Returns:
        List of (timestamp_seconds, frame_path) tuples.
    """
    frame_config = settings.indexing.frame_extraction

    scene_frames = _extract_scene_frames(
        video_path, output_dir, frame_config.scene_threshold
    )

    if duration is not None and duration > 0:
        return _fill_interval_gaps(
            video_path,
            output_dir,
            scene_frames,
            duration,
            frame_config.min_interval,
            frame_config.max_frames,
        )
    return _thin_frames(scene_frames, frame_config.max_frames)


def _extract_scene_frames(
    video_path: str, output_dir: Path, threshold: float
) -> list[tuple[float, Path]]:
    """Extract frames at scene change points using ffmpeg.

    Args:
        video_path: Path to the video.
        output_dir: Directory to save extracted frames.
        threshold: Scene detection threshold (0.0-1.0).

    Returns:
        List of (timestamp, frame_path) tuples.
    """
    try:
        # Use showinfo filter to log timestamps, then parse them from stderr.
        # select + showinfo outputs one line per selected frame with pts_time.
        result = subprocess.run(
            [
                "ffmpeg", "-i", video_path,
                "-vf", (
                    f"select='gt(scene,{threshold})',"
                    "showinfo,"
                    "scale=224:224,"
                    "format=yuvj420p"
                ),
                "-fps_mode", "passthrough",
                "-q:v", "5",
                str(output_dir / "scene_%04d.jpg"),
            ],
            capture_output=True,
            text=True,
            # stderr echoes container metadata, which is not always UTF-8.
            errors="replace",
            timeout=300,
        )

        frame_files = sorted(output_dir.glob("scene_*.jpg"))
        if not frame_files:
            if result.returncode != 0:
                logger.warning("Scene detection failed: %s", result.stderr[:200])
            return []

        # Parse pts_time from showinfo lines in stderr
        import re
        pts_times: list[float] = []
        for line in result.stderr.splitlines():
            m = re.search(r"pts_time:\s*([\d.]+)", line)
            if m:
                pts_times = [*pts_times, float(m.group(1))]

        frames: list[tuple[float, Path]] = []
        for idx, frame_file in enumerate(frame_files):
            timestamp = pts_times[idx] if idx < len(pts_times) else float(idx * 30)
            frames = [*frames, (timestamp, frame_file)]

        return frames

    except (subprocess.TimeoutExpired, OSError) as e:
        logger.error("Frame extraction failed: %s", e)
        return []


def _thin_frames(
    frames: list[tuple[float, Path]], max_frames: int
) -> list[tuple[float, Path]]:
    """Keep at most ``max_frames`` of a time-ordered list, evenly over all of it."""
    if len(frames) <= max_frames:
        return frames
    count = len(frames)
    return [frames[(i * count) // max_frames] for i in range(max_frames)]


def _gap_fill_times(start: float, end: float, min_interval: int) -> list[float]:
    """Times that split a gap into pieces no longer than ``min_interval``."""
    gap = end - start
    if gap <= min_interval:
        return []
    count = math.ceil(gap / min_interval) - 1
    if count <= 0:
        return []
    return [start + k * gap / (count + 1) for k in range(1, count + 1)]


def _fill_interval_gaps(
    video_path: str,
    output_dir: Path,
    existing_frames: list[tuple[float, Path]],
    duration: float,
    min_interval: int,
    max_frames: int,
) -> list[tuple[float, Path]]:
    """Fill gaps between scene frames, thin the times, then extract the fill.

    Anchor 0 s is a fill time unless a scene frame lies below 1 s, which then
    takes its place. Thinning happens on the whole time-ordered list before any
    fill frame is extracted, so at most ``max_frames`` extractions run.

    Args:
        video_path: Path to the video.
        output_dir: Directory to save extracted frames.
        existing_frames: Already extracted scene frames.
        duration: Video duration in seconds.
        min_interval: Minimum seconds between frames.
        max_frames: Maximum total frames.

    Returns:
        Combined and sorted list of (timestamp, frame_path) tuples.
    """
    ordered = sorted(existing_frames, key=lambda frame: frame[0])
    if ordered and ordered[0][0] < 1.0:
        anchors = [(timestamp, path) for timestamp, path in ordered]
    else:
        anchors = [(0.0, None), *[(timestamp, path) for timestamp, path in ordered]]

    times: list[tuple[float, Path | None]] = list(anchors)
    for (earlier, _), (later, _) in zip(anchors, anchors[1:]):
        times.extend(
            (timestamp, None)
            for timestamp in _gap_fill_times(earlier, later, min_interval)
        )
    times.extend(
        (timestamp, None)
        for timestamp in _gap_fill_times(anchors[-1][0], duration, min_interval)
    )

    times.sort(key=lambda frame: frame[0])
    if len(times) > max_frames:
        count = len(times)
        times = [times[(i * count) // max_frames] for i in range(max_frames)]

    kept: list[tuple[float, Path]] = []
    for index, (timestamp, frame_path) in enumerate(times):
        if frame_path is not None:
            kept.append((timestamp, frame_path))
            continue
        extracted = output_dir / f"interval_{index:04d}.jpg"
        if extract_frame(video_path, timestamp, extracted):
            kept.append((timestamp, extracted))
    return sorted(kept, key=lambda frame: frame[0])


async def index_clip(file_id: str) -> bool:
    """Index CLIP embeddings for a file across three dispatch routes.

    Spec ``2026-05-02-thumbnail-clip-default-shallow-search.md``:

    - ``IMAGE_TYPES`` → embed the image as
      ``embedding_type="clip_thumbnail"``.
    - ``VIDEO_TYPES`` → existing scene CLIP (``"clip"``) plus the
      representative thumbnail (``"clip_thumbnail"``) when core has
      generated ``data/thumbnails/<id>.jpg``.
    - ``THUMBNAIL_FALLBACK_TYPES`` (.loft, HEIC) → embed core's
      pre-rendered thumbnail as ``"clip_thumbnail"``; legacy rows
      without a thumbnail close cleanly without an embedding.

    Args:
        file_id: The file ID to index.

    Returns:
        True if indexing succeeded.
    """
    return await asyncio.to_thread(_index_clip_sync, file_id)


def _index_clip_sync(file_id: str) -> bool:
    """Synchronous CLIP indexing implementation.

    For images: single embedding, same as before.
    For videos: streams frames in batches to limit peak memory.
    Each batch is loaded from disk, embedded, and written to DB
    before the next batch is loaded.

    Args:
        file_id: The file ID to index.

    Returns:
        True if indexing succeeded.
    """
    # --- Phase 1: Read file info (short DB access) ---
    with get_search_db() as session:
        file = session.query(IndexedFile).filter_by(
            file_id=file_id, active=True
        ).first()

        if file is None:
            return False

        file_path = file.file_path
        mime_type = file.mime_type
        filename = file.filename
        duration = file.duration
        scene_done = file.clip_indexed
        thumbnail_done = file.clip_thumbnail_indexed

    # Re-read so we can pull thumbnail_path. Done in a fresh session so
    # the session above can be released before any heavy CPU work.
    with get_search_db() as session:
        file = session.query(IndexedFile).filter_by(
            file_id=file_id, active=True
        ).first()
        thumbnail_path = file.thumbnail_path if file is not None else None

    is_image = mime_type in IMAGE_TYPES
    is_video = mime_type in VIDEO_TYPES
    is_thumbnail_fallback = mime_type in THUMBNAIL_FALLBACK_TYPES

    if not (is_image or is_video or is_thumbnail_fallback):
        # Unsupported mime: mark both flags done so the queue doesn't
        # re-pick the file. ``clip_indexed`` retains its catch-all
        # "considered for CLIP" semantics; ``clip_thumbnail_indexed``
        # is similarly closed because no thumbnail route applies.
        with get_search_db() as session:
            file = session.query(IndexedFile).filter_by(file_id=file_id).first()
            if file is not None:
                file.clip_indexed = True
                file.clip_thumbnail_indexed = True
        return True

    # --- Image: only writes clip_thumbnail (the image *is* the thumbnail). ---
    # The mime_type='clip' slot is reserved for video scene frames per
    # spec 2026-05-02-thumbnail-clip-default-shallow-search.md.
    if is_image:
        if not validate_file_path(file_path):
            logger.error(
                "File path validation failed for image %s: %s",
                file_id, file_path,
            )
            with get_search_db() as session:
                f = session.query(IndexedFile).filter_by(file_id=file_id).first()
                if f is not None:
                    f.clip_indexed = True
                    f.clip_thumbnail_indexed = True
            return False
        ok = _index_clip_thumbnail(
            file_id, file_path, filename, source_label="Image",
        )
        if not ok:
            # PIL could not read the image (corrupt, unsupported encoding,
            # etc.). Mark both flags so we stop re-queuing on every reconcile.
            # reset_falsely_completed_clip() at startup will detect the absence
            # of embeddings and log the file for operator review.
            logger.warning(
                "clip_thumbnail failed for image %s (path=%s); "
                "marking done — no embedding will be stored",
                file_id, file_path,
            )
            with get_search_db() as session:
                f = session.query(IndexedFile).filter_by(file_id=file_id).first()
                if f is not None:
                    f.clip_indexed = True
                    f.clip_thumbnail_indexed = True
        return ok

    if mime_type == LOFT_MIME:
        return _index_clip_loft(
            file_id, file_path, mime_type, filename, thumbnail_path,
            thumbnail_done, duration,
        )

    # --- Thumbnail-fallback (.loft, HEIC): rely on core's pre-rendered
    # JPEG thumbnail. Skip without error if it is missing — legacy
    # ``.loft`` rows from before media_import Phase 2 are an expected
    # gap that subscription refresh can heal later. ---
    if is_thumbnail_fallback:
        return _handle_thumbnail_fallback(
            file_id, mime_type, filename, thumbnail_path,
        )

    # --- Video: scene CLIP (existing) + representative thumbnail CLIP. ---
    if not validate_file_path(file_path):
        logger.error(
            "File path validation failed for video %s: %s",
            file_id, file_path,
        )
        with get_search_db() as session:
            f = session.query(IndexedFile).filter_by(file_id=file_id).first()
            if f is not None:
                f.clip_indexed = True
                f.clip_thumbnail_indexed = True
        return False

    # The two legs are independent. A pass that exists only to fill the
    # thumbnail leg must not re-extract and re-embed every frame of a
    # video whose scenes are already indexed — that is the whole cost of
    # the job, and ``reset_falsely_completed_clip`` has already cleared
    # ``clip_indexed`` for any file whose scene rows are actually absent.
    scene_ok = True if scene_done else _index_clip_video(
        file_id, file_path, duration,
    )
    # Best-effort thumbnail: if core has not generated/synced the JPEG
    # yet, skip the thumbnail route silently — scanner will re-index
    # later when the projection populates.
    abspath: str | None = None
    if thumbnail_path:
        try:
            abspath = _resolve_thumbnail_abspath(thumbnail_path)
        except ValueError as e:
            logger.warning(
                "Skipping clip_thumbnail for %s: %s", file_id, e,
            )
    if abspath is not None:
        thumb_ok = _index_clip_thumbnail(
            file_id, abspath, filename, source_label="Thumbnail",
        )
        if not thumb_ok:
            # Thumbnail JPEG exists on disk but could not be embedded
            # (corrupt file, incompatible format, etc.). Scene CLIP already
            # succeeded so we close the thumbnail leg now rather than
            # re-queuing this file on every reconcile cycle indefinitely.
            logger.warning(
                "clip_thumbnail failed for video %s (path=%s); "
                "closing leg — no thumbnail embedding will be stored",
                file_id, abspath,
            )
            with get_search_db() as session:
                f = session.query(IndexedFile).filter_by(file_id=file_id).first()
                if f is not None:
                    f.clip_thumbnail_indexed = True
    else:
        # Mark thumbnail leg as done so the file isn't requeued every
        # cycle for a thumbnail that doesn't exist (or escaped the
        # mount root). When core later populates a clean
        # ``thumbnail_path`` and re-emits a webhook, the
        # ``files.moved``-style handler should reset this flag (Phase 4).
        with get_search_db() as session:
            f = session.query(IndexedFile).filter_by(file_id=file_id).first()
            if f is not None:
                f.clip_thumbnail_indexed = True
    return scene_ok


def thumbnails_dir() -> Path:
    """Where core's rendered thumbnails are mounted in this container."""
    return Path(os.environ.get("HOMEVAULT_THUMBNAILS_DIR", "/data/thumbnails"))


def warn_if_thumbnails_unreachable() -> bool:
    """Say so at startup when the thumbnail route cannot possibly work.

    Every non-image thumbnail embedding reads this directory, and the
    failure when it is absent is silent by design: the route is
    best-effort, so a missing JPEG only closes that file's leg. A
    *missing mount* closes every video's leg the same quiet way, and the
    only visible symptom is that similar-files stops offering visual
    matches for video — which reads as "the model is weak", not as
    "the container cannot see the files".

    An override written before the data directory was mounted as a
    directory (``./data:/data:ro``) produces exactly this state.

    Returns:
        Whether the directory is readable.
    """
    base = thumbnails_dir()
    if base.is_dir():
        return True
    logger.warning(
        "Thumbnail directory %s is not readable — thumbnail CLIP will be "
        "skipped for every video, .loft and HEIC file, and similar-files "
        "will fall back to text signals alone. Mount the core data "
        "directory read-only rather than the DB file, as a pair:\n"
        "    - ./data:/data:ro\n"
        "    - /dev/null:/data/.jwt_secret:ro\n"
        "The second line is not optional: data/.jwt_secret is core's "
        "token signing key, and an addon that can read it can mint a "
        "token for any drive.",
        base,
    )
    return False


def _resolve_thumbnail_abspath(thumbnail_path: str) -> str:
    """Return the absolute path of a stored thumbnail, contained under base.

    ``File.thumbnail_path`` is stored relative to core's
    ``config.THUMBNAILS_DIR`` (e.g. ``"default/folder/name.jpg"``,
    written by ``backend/app/services/scanner.py``). The intelligence
    container mounts the host data dir read-only at ``/data``
    (``docker-compose.override.yml`` ``./data:/data:ro``), so the
    canonical resolution is ``/data/thumbnails/<thumbnail_path>``.

    Override via ``HOMEVAULT_THUMBNAILS_DIR`` for tests that need a
    different mount root.

    Defense-in-depth: realpath + containment check rejects ``..``
    traversal and absolute-path injection so a hypothetical poisoned
    ``thumbnail_path`` value (symlink in a drive mount, malicious
    folder name) cannot cause this worker to read arbitrary container
    files. Raises ``ValueError`` on escape; the caller's broad
    try/except logs and skips. Mirrors
    ``backend/app/routers/internal.py:_resolve_text_content_path``.
    """
    base = Path(
        os.environ.get("HOMEVAULT_THUMBNAILS_DIR", "/data/thumbnails")
    )
    real_base = Path(os.path.realpath(str(base)))
    candidate = Path(thumbnail_path)
    target = candidate if candidate.is_absolute() else base / candidate
    real_target = Path(os.path.realpath(str(target)))
    base_str = str(real_base)
    if not (
        str(real_target) == base_str
        or str(real_target).startswith(base_str + os.sep)
    ):
        raise ValueError(
            f"thumbnail path escapes mount root: {thumbnail_path!r}"
        )
    return str(real_target)


def _handle_thumbnail_fallback(
    file_id: str,
    mime_type: str,
    filename: str,
    thumbnail_path: str | None,
    *,
    close_scene_leg: bool = True,
) -> bool:
    """Index a non-image, non-video file via its core-rendered thumbnail.

    Used for ``.loft`` and HEIC. If ``thumbnail_path`` is unset (legacy
    ``.loft`` from before media_import Phase 2, or a HEIC without a
    cached JPEG), close out the flags so the queue doesn't spin and
    return ``True`` — search will simply not surface this file via
    visual similarity until the thumbnail materialises.

    ``close_scene_leg`` is false for a ``.loft``, whose scene leg is the
    storyboard and is closed by :func:`_index_youtube_storyboard`.
    """
    if not thumbnail_path:
        logger.debug(
            "No thumbnail_path for %s (%s); skipping thumbnail CLIP",
            file_id, mime_type,
        )
        with get_search_db() as session:
            f = session.query(IndexedFile).filter_by(file_id=file_id).first()
            if f is not None:
                if close_scene_leg:
                    f.clip_indexed = True
                f.clip_thumbnail_indexed = True
        return True

    try:
        abspath = _resolve_thumbnail_abspath(thumbnail_path)
    except ValueError as e:
        logger.warning(
            "Skipping clip_thumbnail for %s (%s): %s",
            file_id, mime_type, e,
        )
        with get_search_db() as session:
            f = session.query(IndexedFile).filter_by(file_id=file_id).first()
            if f is not None:
                if close_scene_leg:
                    f.clip_indexed = True
                f.clip_thumbnail_indexed = True
        return True
    ok = _index_clip_thumbnail(
        file_id, abspath, filename, source_label="Thumbnail",
    )
    if not ok:
        # Thumbnail exists but PIL could not read it (corrupt JPEG, etc.).
        # Close out flags so the queue stops retrying indefinitely.
        logger.warning(
            "clip_thumbnail failed for %s (%s, path=%s); "
            "marking done — no embedding will be stored",
            file_id, mime_type, abspath,
        )
    # Thumbnail-fallback types have no scene-CLIP route, so clip_indexed
    # must be closed here by the dispatcher regardless of success/failure.
    # _index_clip_thumbnail only sets clip_indexed for source_label="Image".
    with get_search_db() as session:
        f = session.query(IndexedFile).filter_by(file_id=file_id).first()
        if f is not None:
            if close_scene_leg:
                f.clip_indexed = True
            if not ok:
                f.clip_thumbnail_indexed = True
    return True


# A storyboard leg that failed gets no second attempt until the process
# restarts, except for a file the owner explicitly reindexed. Retrying on
# every resume would call YouTube in a loop for a video that is gone.
_storyboard_failed: set[str] = set()

_storyboard_retry: set[str] = set()


def request_storyboard_retry(file_id: str) -> None:
    """Let the next storyboard leg of ``file_id`` call YouTube once more."""
    _storyboard_retry.add(file_id)


def _consume_storyboard_retry(file_id: str) -> bool:
    """Take the file's pending retry, if any, in one atomic removal.

    A membership test before the removal would leave a request that arrives
    between the two without effect on the leg that is starting.
    """
    try:
        _storyboard_retry.remove(file_id)
    except KeyError:
        return False
    return True


_SHEET_DOWNLOAD_SECONDS = 120.0
_SCENE_SECONDS = 30

# One storyboard writer per file at a time. The leg holds the lock for its whole
# run and a fetch holds it around its step, so a fetch that arrives while the
# leg is looking a video up waits instead of reading a storyboard the leg is
# about to replace.
_storyboard_locks_guard = threading.Lock()
_storyboard_locks: dict[str, threading.Lock] = {}


@contextmanager
def storyboard_lock(file_id: str) -> Iterator[None]:
    """Serialise the storyboard work of ``file_id`` across the leg and a fetch."""
    with _storyboard_locks_guard:
        lock = _storyboard_locks.setdefault(file_id, threading.Lock())
    with lock:
        yield


class _StoryboardFailure(Exception):
    """A transient failure of the storyboard leg; ``failure`` is the log class."""

    def __init__(self, failure: str) -> None:
        super().__init__(failure)
        self.failure = failure


def _index_clip_loft(
    file_id: str,
    file_path: str,
    mime_type: str,
    filename: str,
    thumbnail_path: str | None,
    thumbnail_done: bool,
    duration: float | None,
) -> bool:
    """The two legs of a ``.loft``: its thumbnail, then its storyboard."""
    if not thumbnail_done:
        _handle_thumbnail_fallback(
            file_id, mime_type, filename, thumbnail_path, close_scene_leg=False,
        )
    try:
        return _index_youtube_storyboard(file_id, file_path, duration)
    except _NoLongerALoft:
        # A conversion overtook the leg; the converted file still needs the
        # CLIP task that indexes its own frames, so this one failed.
        return False


def _close_scene_leg(file_id: str, *, require_loft_mime: bool = False) -> None:
    with get_search_db() as session:
        f = session.query(IndexedFile).filter_by(file_id=file_id).first()
        if f is None:
            return
        if require_loft_mime and f.mime_type != LOFT_MIME:
            _skip_no_longer_loft(file_id)
        f.clip_indexed = True


def _storyboard_definite(file_id: str) -> bool:
    """End a storyboard leg that wrote nothing but settled the file."""
    _storyboard_failed.discard(file_id)
    _close_scene_leg(file_id, require_loft_mime=True)
    return True


def candidates_gate_holds(file_id: str) -> bool:
    """Whether the `.loft`'s candidates are settled with at least one row.

    While this holds, a storyboard would replace the video's own frames, so the
    storyboard leg and a fetch's storyboard step make no lookup.
    """
    with get_search_db_read() as session:
        row = session.query(IndexedFile).filter_by(file_id=file_id).first()
        if row is None or not row.loft_candidates_done:
            return False
        return (
            session.query(Embedding)
            .filter_by(file_id=file_id, embedding_type="clip")
            .first()
            is not None
        )


def _index_youtube_storyboard(
    file_id: str, file_path: str, indexed_duration: float | None,
) -> bool:
    """Embed the storyboard tiles of a YouTube ``.loft`` as its scene rows.

    True on a definite result (rows written, or nothing to write); False on a
    transient failure, with the earlier rows and ``clip_indexed`` untouched.
    """
    with storyboard_lock(file_id):
        if candidates_gate_holds(file_id):
            return _storyboard_definite(file_id)
        if (
            not _consume_storyboard_retry(file_id)
            and file_id in _storyboard_failed
        ):
            return False
        try:
            source = read_loft(file_path, validate=validate_file_path)
        except LoftUnreadable:
            return _storyboard_failure(file_id, "loft_unreadable")
        if source is None or source.provider != YOUTUBE_PROVIDER:
            return _storyboard_definite(file_id)

        try:
            description = run_lookup(source.url, STORYBOARD_LOOKUP_LIMIT_SECONDS)
        except Exception:  # noqa: BLE001 - LookupFailed's detail may name a URL
            return _storyboard_failure(file_id, "lookup_failed")
        if index_storyboard(
            file_id, description, indexed_duration, require_loft_mime=True,
        ):
            _storyboard_failed.discard(file_id)
            return True
        _storyboard_failed.add(file_id)
        return False


def index_storyboard(
    file_id: str, description: dict, indexed_duration: float | None,
    *, require_loft_mime: bool = False,
) -> bool:
    """Embed the storyboard ``description`` names as ``file_id``'s scene rows.

    The caller holds :func:`storyboard_lock` for ``file_id``. True on a
    definite result (rows written, or nothing to write); False when a sheet,
    an embedding or a tile write failed, with the earlier rows and
    ``clip_indexed`` untouched. Any other exception leaves no temporary tile
    directory and propagates.
    """
    board = storyboard_of(description)
    video_seconds = known_duration(description, indexed_duration)
    if board is None or video_seconds is None:
        logger.info(
            "youtube storyboard absent: file=%s class=%s sheets=0 tiles=0",
            file_id, "no_sb0" if board is None else "no_duration",
        )
        _close_scene_leg(file_id, require_loft_mime=require_loft_mime)
        return True

    frames = settings.indexing.frame_extraction
    tiles = kept_tiles(board, video_seconds, frames.max_frames)
    new_tiles = _prepare_tiles_dir(file_id)
    try:
        embedded = _embed_tiles(board, tiles, new_tiles)
        with get_search_db() as session:
            f = session.query(IndexedFile).filter_by(file_id=file_id).first()
            if require_loft_mime and f is not None and f.mime_type != LOFT_MIME:
                _skip_no_longer_loft(file_id)
            _remove_clip_embeddings(session, file_id)
            for timestamp, vector in embedded:
                _store_clip_embedding(
                    session=session,
                    embedding_id=f"clip_{file_id}_{uuid.uuid4().hex[:8]}",
                    file_id=file_id,
                    vector=vector,
                    content_preview=f"Frame at {timestamp:.1f}s",
                    timestamp_start=timestamp,
                    timestamp_end=timestamp + _SCENE_SECONDS,
                )
            f = session.query(IndexedFile).filter_by(file_id=file_id).first()
            if f is not None:
                f.clip_indexed = True
    except _StoryboardFailure as exc:
        shutil.rmtree(new_tiles, ignore_errors=True)
        logger.warning(
            "youtube storyboard failed: file=%s class=%s sheets=%d tiles=%d",
            file_id, exc.failure, len(board.sheets), len(tiles),
        )
        return False
    except Exception:
        # A failure before the row commit must leave no temporary directory.
        shutil.rmtree(new_tiles, ignore_errors=True)
        raise
    _swap_tiles(file_id, new_tiles)
    logger.info(
        "youtube storyboard indexed: file=%s class=rows sheets=%d tiles=%d",
        file_id, len(board.sheets), len(embedded),
    )
    return True


def _prepare_tiles_dir(file_id: str) -> Path:
    """Remove leftover tile directories and make this leg's temporary one.

    A leftover is a ``tiles.*`` directory from a swap that failed or a process
    that exited mid-swap. The paths carry random names, so a directory this
    cleanup cannot remove cannot collide with the one made here.
    """
    frames_dir = frame_cache_dir(file_id)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for leftover in frames_dir.glob(f"{tile_cache_dir(file_id).name}.*"):
        if not leftover.is_dir():
            continue
        try:
            shutil.rmtree(leftover)
        except OSError as exc:
            logger.warning(
                "youtube storyboard cleanup failed: file=%s (%s)", file_id, exc,
            )
    new_dir = frames_dir / f"{tile_cache_dir(file_id).name}.{uuid.uuid4().hex}"
    new_dir.mkdir()
    return new_dir


def _swap_tiles(file_id: str, new_dir: Path) -> None:
    """Make ``new_dir`` the file's ``tiles/`` after its rows have committed."""
    final = tile_cache_dir(file_id)
    old = final.parent / f"{final.name}.old.{uuid.uuid4().hex}"
    try:
        if final.exists():
            os.rename(final, old)
        os.rename(new_dir, final)
        if old.exists():
            shutil.rmtree(old)
    except OSError as exc:
        logger.warning(
            "youtube storyboard swap failed: file=%s (%s)", file_id, exc,
        )


def _storyboard_failure(
    file_id: str, failure: str, sheets: int = 0, tiles: int = 0,
) -> bool:
    _storyboard_failed.add(file_id)
    logger.warning(
        "youtube storyboard failed: file=%s class=%s sheets=%d tiles=%d",
        file_id, failure, sheets, tiles,
    )
    return False


def _embed_tiles(board, tiles, tile_dir: Path) -> list[tuple[float, np.ndarray]]:
    """CLIP vectors of ``tiles``, cut from sheets downloaded in one time budget.

    Each kept tile is also encoded as WebP q70 at its own size inside
    ``tile_dir``, named by the same millisecond rounding the frame cache uses.
    """
    deadline = time.monotonic() + _SHEET_DOWNLOAD_SECONDS
    sheets: dict[int, object] = {}
    for index, (url, _) in enumerate(board.sheets):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _StoryboardFailure("sheet_failed")
        try:
            response = httpx.get(url, timeout=remaining, follow_redirects=True)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content))
            image.load()
            sheets[index] = image.convert("RGB")
        except Exception:  # noqa: BLE001 - the error text can carry the signed URL
            raise _StoryboardFailure("sheet_failed") from None

    out: list[tuple[float, np.ndarray]] = []
    for tile in tiles:
        row, column = divmod(tile.cell, board.columns)
        left, top = column * board.tile_width, row * board.tile_height
        box = (left, top, left + board.tile_width, top + board.tile_height)
        sheet = sheets[tile.sheet]
        if box[2] > sheet.size[0] or box[3] > sheet.size[1]:
            continue
        cropped = sheet.crop(box)
        try:
            vector = embed_image(cropped)
        except Exception:  # noqa: BLE001
            raise _StoryboardFailure("clip_failed") from None
        try:
            cropped.save(
                tile_dir / f"{round_ms(tile.timestamp)}.webp",
                format="WEBP",
                quality=70,
            )
        except Exception:  # noqa: BLE001
            raise _StoryboardFailure("tile_write_failed") from None
        out.append((tile.timestamp, vector))
    return out


def _index_clip_thumbnail(
    file_id: str,
    image_path: str,
    filename: str,
    *,
    source_label: str = "Thumbnail",
) -> bool:
    """Embed a single representative image as ``embedding_type="clip_thumbnail"``.

    Used for the three "1 representative frame" routes per spec
    ``2026-05-02-thumbnail-clip-default-shallow-search.md``:

    - Images: ``image_path`` is the image file itself
      (``source_label="Image"``).
    - Videos: ``image_path`` is the core-rendered ``data/thumbnails/<id>.jpg``
      (ffmpeg ``thumbnail=300`` filter, hako ``a_-6OptR6AfI90zU4OncA``).
    - Thumbnail-fallback (``.loft`` / HEIC): ``image_path`` is the same
      core thumbnail file, written by ``_save_loft_thumbnail`` for ``.loft``
      and by HEIC sidecar generation otherwise.

    Sets ``clip_thumbnail_indexed=True`` on success. Also sets
    ``clip_indexed=True`` for the **image** route only — videos keep
    ``clip_indexed`` for their scene-frame route, and thumbnail-fallback
    types are catch-all closed by the dispatcher.

    Returns ``True`` on success. On failure, leaves flags untouched so a
    subsequent retry can attempt again.
    """
    try:
        image = Image.open(image_path).convert("RGB")
        vector = embed_image(image)
        embedding_id = f"clipt_{file_id}_{uuid.uuid4().hex[:8]}"
    except Exception as e:
        logger.error(
            "clip_thumbnail compute failed for %s (%s): %s",
            file_id, image_path, e,
        )
        return False

    with get_search_db() as session:
        _remove_clip_embeddings(
            session, file_id, embedding_type="clip_thumbnail",
        )
        _store_clip_embedding(
            session=session,
            embedding_id=embedding_id,
            file_id=file_id,
            vector=vector,
            content_preview=f"{source_label}: {filename}",
            embedding_type="clip_thumbnail",
        )
        file = session.query(IndexedFile).filter_by(file_id=file_id).first()
        if file is not None:
            file.clip_thumbnail_indexed = True
            # Image route has no scene CLIP; close that leg too so the
            # CLIP queue does not re-pick the file.
            if source_label == "Image":
                file.clip_indexed = True

    # This file can now appear in — and reorder — any other file's
    # similar-files answer, and that cache has no TTL. Recovery writes do
    # not arrive through a webhook, so without this a video queried
    # before its thumbnail existed keeps its text-only answer for the
    # life of the process.
    from app.search import invalidate_similar_cache
    invalidate_similar_cache()

    # BLIP caption applies to the visible representative frame, which is
    # what the user-facing detail page surfaces. Reusing the already-loaded
    # PIL image is the lightweight path.
    _generate_blip_caption_if_needed(file_id, image)

    return True


def _index_clip_video(file_id: str, file_path: str, duration: float | None) -> bool:
    """Index video frames with CLIP using streaming batch processing.

    Extracts frames to a temp directory, then processes them in
    batches of clip_frame_batch_size to limit peak memory usage.

    Args:
        file_id: The file ID.
        file_path: Path to the video file.
        duration: Video duration in seconds.

    Returns:
        True if indexing succeeded.
    """
    batch_size = settings.workers.clip_frame_batch_size

    try:
        with tempfile.TemporaryDirectory(prefix="clip_frames_") as tmpdir:
            tmp_path = Path(tmpdir)
            frame_paths = _extract_frame_paths(file_path, duration, tmp_path)

            if not frame_paths:
                logger.warning("No frames extracted for %s", file_id)
                with get_search_db() as session:
                    f = session.query(IndexedFile).filter_by(file_id=file_id).first()
                    if f is not None:
                        f.clip_indexed = True
                return True

            # Remove old embeddings once before streaming new ones
            with get_search_db() as session:
                _remove_clip_embeddings(session, file_id)

            # Process frames in batches
            total_stored = 0
            for batch_start in range(0, len(frame_paths), batch_size):
                batch = frame_paths[batch_start:batch_start + batch_size]
                stored = _process_frame_batch(file_id, batch)
                total_stored += stored

            logger.info(
                "CLIP indexed %d/%d frames for %s",
                total_stored, len(frame_paths), file_id,
            )

            # Generate BLIP caption from the first extracted frame
            if frame_paths:
                _generate_blip_caption_for_video_frame(file_id, frame_paths[0])

    except Exception as e:
        logger.error("CLIP video indexing failed for %s: %s", file_id, e)
        return False

    with get_search_db() as session:
        file = session.query(IndexedFile).filter_by(file_id=file_id).first()
        if file is not None:
            file.clip_indexed = True

    return True


def _process_frame_batch(
    file_id: str,
    frame_paths: list[tuple[float, Path]],
) -> int:
    """Load, embed, and store a batch of video frames.

    Each frame is loaded from disk, embedded with CLIP, and the
    result is written to the database. PIL images are released
    after embedding to keep memory bounded.

    Args:
        file_id: The file ID.
        frame_paths: List of (timestamp, path) tuples for this batch.

    Returns:
        Number of embeddings successfully stored.
    """
    embeddings: list[tuple[str, np.ndarray, str, float, float]] = []

    for timestamp, frame_path in frame_paths:
        try:
            img = Image.open(str(frame_path)).convert("RGB")
            img.load()
            vector = embed_image(img)
            del img
            embedding_id = f"clip_{file_id}_{uuid.uuid4().hex[:8]}"
            embeddings = [
                *embeddings,
                (embedding_id, vector, f"Frame at {timestamp:.1f}s", timestamp, timestamp + 30),
            ]
        except Exception as e:
            logger.warning(
                "Failed to process frame at %.1fs for %s: %s",
                timestamp, file_id, e,
            )

    if not embeddings:
        return 0

    with get_search_db() as session:
        for emb_id, vector, preview, ts_start, ts_end in embeddings:
            _store_clip_embedding(
                session=session,
                embedding_id=emb_id,
                file_id=file_id,
                vector=vector,
                content_preview=preview,
                timestamp_start=ts_start,
                timestamp_end=ts_end,
            )

    return len(embeddings)


def _has_blip_caption(file_id: str) -> bool:
    """Check if a BLIP caption already exists for a file.

    Args:
        file_id: The file ID to check.

    Returns:
        True if a blip_caption embedding exists.
    """
    with get_search_db() as session:
        count = (
            session.query(Embedding)
            .filter_by(file_id=file_id, embedding_type="blip_caption")
            .count()
        )
        return count > 0


def _store_blip_caption(file_id: str, caption: str) -> None:
    """Store a BLIP caption as an embedding record (no vector).

    Args:
        file_id: The file ID this caption belongs to.
        caption: The generated caption text.
    """
    embedding_id = f"blip_{file_id}_{uuid.uuid4().hex[:8]}"

    with get_search_db() as session:
        # Remove any existing BLIP captions for this file
        existing = (
            session.query(Embedding)
            .filter_by(file_id=file_id, embedding_type="blip_caption")
            .all()
        )
        for emb in existing:
            session.delete(emb)
        if existing:
            session.flush()

        record = Embedding(
            id=embedding_id,
            file_id=file_id,
            embedding_type="blip_caption",
            vector_table="",
            content_preview=caption[:500],
        )
        session.add(record)

    logger.info("BLIP caption stored for %s: %s", file_id, caption[:80])


def _generate_blip_caption_if_needed(
    file_id: str, image: Image.Image
) -> None:
    """Generate and store a BLIP caption for an image if BLIP is enabled.

    Skips if BLIP is disabled or a caption already exists.
    Logs and continues on errors without crashing.

    Args:
        file_id: The file ID.
        image: PIL Image (already loaded for CLIP).
    """
    if not blip.is_enabled():
        return

    if _has_blip_caption(file_id):
        return

    try:
        caption = blip.generate_caption(image)
        if caption:
            _store_blip_caption(file_id, caption)
    except Exception as e:
        logger.error("BLIP captioning failed for %s: %s", file_id, e)


def _generate_blip_caption_for_video_frame(
    file_id: str, frame_info: tuple[float, Path]
) -> None:
    """Generate and store a BLIP caption from a video frame.

    Uses the first extracted frame as a representative image
    to give auto_tags visual context for videos.

    Args:
        file_id: The file ID.
        frame_info: Tuple of (timestamp, frame_path).
    """
    if not blip.is_enabled():
        return

    if _has_blip_caption(file_id):
        return

    _, frame_path = frame_info
    try:
        image = Image.open(str(frame_path)).convert("RGB")
        caption = blip.generate_caption(image)
        del image
        if caption:
            _store_blip_caption(file_id, caption)
    except Exception as e:
        logger.error("BLIP video captioning failed for %s: %s", file_id, e)


def _store_clip_embedding(
    session: object,
    embedding_id: str,
    file_id: str,
    vector: np.ndarray,
    content_preview: str = "",
    timestamp_start: float | None = None,
    timestamp_end: float | None = None,
    embedding_type: str = "clip",
) -> None:
    """Store a CLIP embedding in the database.

    Args:
        session: Database session.
        embedding_id: Unique embedding ID.
        file_id: File this embedding belongs to.
        vector: CLIP embedding vector.
        content_preview: Human-readable description.
        timestamp_start: Optional start timestamp.
        timestamp_end: Optional end timestamp.
        embedding_type: Either ``"clip"`` (scene-detected video frames)
            or ``"clip_thumbnail"`` (representative single frame). Both
            share the ``vec_clip`` virtual table because dimension and
            model are identical; the type lets search distinguish
            "video about X" from "scene with X" intent. Spec
            ``2026-05-02-thumbnail-clip-default-shallow-search.md``.
    """
    embedding_record = Embedding(
        id=embedding_id,
        file_id=file_id,
        embedding_type=embedding_type,
        vector_table=(
            FRAME_TABLE
            if embedding_type == "clip" and frames_moved(session)
            else "vec_clip"
        ),
        content_preview=content_preview[:500],
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
    )
    session.add(embedding_record)
    session.flush()

    if embedding_record.vector_table == FRAME_TABLE:
        session.execute(
            sql_text(insert_frame_sql()),
            {
                "id": embedding_id,
                "q": quantize_int8(vector),
                "h": float16_bytes(vector),
            },
        )
        return

    vec_bytes = vector.tobytes()
    session.execute(
        sql_text(insert_vector_sql(
            "vec_clip", drive_key=is_clip_drive_keyed(session),
        )),
        {"id": embedding_id, "type": embedding_type, "vec": vec_bytes},
    )


def _remove_clip_embeddings(
    session: object,
    file_id: str,
    embedding_type: str = "clip",
) -> None:
    """Remove existing CLIP embeddings for a file.

    Args:
        session: Database session.
        file_id: The file ID.
        embedding_type: ``"clip"`` (default, scene frames) or
            ``"clip_thumbnail"`` (representative single frame). Restricting
            by type keeps the two routes independent: re-running
            ``_index_clip_thumbnail`` for a video must not blow away the
            scene-frame embeddings, and vice versa.
    """
    existing = (
        session.query(Embedding)
        .filter_by(file_id=file_id, embedding_type=embedding_type)
        .all()
    )

    if not existing:
        return

    for emb in existing:
        home = emb.vector_table or "vec_clip"
        if home not in ("vec_clip", FRAME_TABLE):
            home = "vec_clip"
        session.execute(
            sql_text(f"DELETE FROM {home} WHERE embedding_id = :id"),
            {"id": emb.id},
        )

    for emb in existing:
        session.delete(emb)
    session.flush()
