"""Text embedding worker using sentence-transformers or an ONNX artifact.

Provides shared text-to-vector embedding functionality used by
both metadata indexing and whisper transcript indexing.

The model is lazy-loaded on first use and kept in memory.
Supports IBM Granite Embedding R2 (multilingual) and Ruri model
families with automatic prefix detection.
"""

import logging
import threading
from functools import lru_cache

import numpy as np

from app.encoders import store as _encoder_store
from app.encoders import text as _text_encoder

# ``app.config`` is imported lazily inside the functions that actually
# read ``settings``. A module-level ``from app.config import settings``
# creates a circular import in the boot path:
# ``config.load_settings()`` → ``embedding_overrides.read_overrides()``
# → (allowlist check) → ``from app.workers.embedder import _MODEL_DIMS``
# → this module's top-level ``from app.config import settings`` while
# ``app.config`` is still partially initialised, so ``settings`` is
# not yet bound. The lazy import inside functions breaks the cycle
# without changing public behaviour.

logger = logging.getLogger(__name__)

# Model state (protected by lock for thread safety)
_lock = threading.Lock()
_model: object | None = None
_loaded = False

# Text encoder lock: torch loads hold it around the legacy load, and the
# ONNX switch/session creation holds it around the drop of the torch model.
_encoder_lock = threading.Lock()
_encoder_state: dict[str, str] = {}
_onnx_session: object | None = None
_onnx_tokenizer: object | None = None
_onnx_meta: dict | None = None
_onnx_model: str | None = None

# Default dimension (overwritten after model loads with actual value)
EMBEDDING_DIM = 384

# Model name → embedding dimension mapping
_MODEL_DIMS: dict[str, int] = _encoder_store.TEXT_MODEL_DIMS

# Model family → (query_prefix, passage_prefix)
# Granite R2 is prefix-free per the IBM model card; the e5 family is
# retained as a defence-in-depth fallback for any out-of-allowlist
# model id whose name happens to contain "e5", so a stray override
# does not silently end up with the wrong prefix scheme.
_MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "granite": ("", ""),
    "ruri": ("検索クエリ: ", "検索文書: "),
    "e5": ("query: ", "passage: "),
}


def _detect_prefix_family(model_name: str) -> str:
    """Detect the prefix family from the model name.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        Prefix family key ("granite", "ruri", "e5").
    """
    lower = model_name.lower()
    if "ruri" in lower:
        return "ruri"
    if "granite" in lower:
        return "granite"
    return "e5"


def _get_prefixes() -> tuple[str, str]:
    """Get the (query_prefix, passage_prefix) for the configured model.

    Priority: explicit config values > auto-detect from model name.
    If both text_query_prefix and text_passage_prefix are set in config,
    those are used directly. Otherwise, falls back to model name detection.

    Returns:
        Tuple of (query_prefix, passage_prefix) strings.
    """
    import app.config as config

    models_config = config.settings.models
    if models_config.text_query_prefix or models_config.text_passage_prefix:
        return (models_config.text_query_prefix, models_config.text_passage_prefix)
    family = _detect_prefix_family(models_config.text_embedding)
    return _MODEL_PREFIXES.get(family, _MODEL_PREFIXES["granite"])


def mark_onnx_ready(model_name: str) -> None:
    """Record that the startup task installed a valid directory for this model."""
    if _encoder_state.get(model_name) not in ("onnx", "torch"):
        _encoder_state[model_name] = "ready"


def _get_onnx_encoder(model_name: str):
    global _model, _loaded, EMBEDDING_DIM
    global _onnx_session, _onnx_tokenizer, _onnx_meta, _onnx_model

    state = _encoder_state.get(model_name)
    if state in ("not_ready", "torch"):
        return None
    if state == "onnx":
        if _onnx_session is not None and _onnx_model == model_name:
            return (_onnx_session, _onnx_tokenizer, _onnx_meta)

    with _encoder_lock:
        state = _encoder_state.get(model_name)
        if state in ("not_ready", "torch"):
            return None
        if state == "onnx":
            if _onnx_session is not None and _onnx_model == model_name:
                return (_onnx_session, _onnx_tokenizer, _onnx_meta)
            return None
        meta = None
        if state is None:
            meta = _encoder_store.valid_meta(model_name, "text")
            if meta is None:
                _encoder_state[model_name] = "not_ready"
                return None
            _encoder_state[model_name] = "ready"
        elif state == "ready":
            if _onnx_session is not None and _onnx_model == model_name:
                _encoder_state[model_name] = "onnx"
                return (_onnx_session, _onnx_tokenizer, _onnx_meta)
            meta = _encoder_store.valid_meta(model_name, "text")
            if meta is None:
                _encoder_state[model_name] = "not_ready"
                return None
        else:
            return None

        try:
            session, tokenizer = _text_encoder.create_encoder(
                _encoder_store.artifact_dir(model_name),
                meta,
            )
        except Exception as exc:
            _encoder_state[model_name] = "torch"
            logger.warning(
                "Text encoder could not create the ONNX session; backend=torch: %s",
                exc,
            )
            return None

        _onnx_session = session
        _onnx_tokenizer = tokenizer
        _onnx_meta = meta
        _onnx_model = model_name
        EMBEDDING_DIM = int(meta["dim"])
        _model = None
        _loaded = False
        _encoder_state[model_name] = "onnx"
        logger.info(
            "Text encoder switched to ONNX: backend=onnx build_seconds=%s lowest_cosine=%s",
            meta.get("build_seconds"),
            meta.get("lowest_cosine"),
        )
        return (session, tokenizer, meta)


def _onnx_artifact_taken_over() -> bool:
    """True when the artifact became ready after the caller chose torch.

    The caller then asks the ONNX path again, so a switch that dropped the torch
    model is not undone by a call that decided before it.
    """
    import app.config as config

    if not config.settings.models.onnx_encoders:
        return False
    return _encoder_state.get(config.settings.models.text_embedding) in ("ready", "onnx")


def _ensure_loaded() -> object:
    """Lazy-load the text embedding model on first use.

    Returns:
        SentenceTransformer model instance, or None when the ONNX artifact
        became ready while the caller was choosing the torch path.

    Raises:
        RuntimeError: If model loading fails.
    """
    global _model, _loaded, EMBEDDING_DIM

    if _loaded and _model is not None:
        return _model

    with _encoder_lock:
        if _loaded and _model is not None:
            return _model
        if _onnx_artifact_taken_over():
            return None

        with _lock:
            if _loaded and _model is not None:
                return _model

            try:
                from app.workers import ml_imports

                ml_imports.import_ml_libraries()
                from sentence_transformers import SentenceTransformer
                import app.config as config

                model_name = config.settings.models.text_embedding
                cache_dir = str(config.settings.model_cache_dir)

                logger.info("Loading text embedding model: %s", model_name)

                model = SentenceTransformer(
                    model_name,
                    cache_folder=cache_dir,
                    device="cpu",
                )
                _model = model

                # Update dimension from actual model
                actual_dim = model.get_sentence_embedding_dimension()
                if actual_dim is not None:
                    EMBEDDING_DIM = actual_dim
                elif model_name in _MODEL_DIMS:
                    EMBEDDING_DIM = _MODEL_DIMS[model_name]

                _loaded = True
                logger.info(
                    "Text embedding model loaded: %s (dim=%d)", model_name, EMBEDDING_DIM
                )
                return _model

            except Exception as e:
                logger.error("Failed to load text embedding model: %s", e)
                raise RuntimeError(f"Text embedding model load failed: {e}") from e


def embed_texts(texts: list[str]) -> np.ndarray:
    """Generate embeddings for a batch of texts.

    Args:
        texts: List of text strings to embed.
            Should already include "query: " or "passage: " prefix.

    Returns:
        numpy array of shape (len(texts), EMBEDDING_DIM).
    """
    import app.config as config

    model_name = config.settings.models.text_embedding
    onnx = None
    if config.settings.models.onnx_encoders:
        onnx = _get_onnx_encoder(model_name)
    if onnx is not None:
        session, tokenizer, meta = onnx
        if not texts:
            return np.empty((0, int(meta["dim"])), dtype=np.float32)
        return _text_encoder.encode_texts(session, tokenizer, meta, texts)

    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = _ensure_loaded()
    if model is None:
        return embed_texts(texts)
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


@lru_cache(maxsize=512)
def embed_query(query: str) -> np.ndarray:
    """Embed a search query text.

    Adds the appropriate query prefix for the configured model.
    Results are cached (LRU, 512 entries) — the returned array is
    read-only to prevent accidental cache corruption.

    Args:
        query: The search query string.

    Returns:
        numpy array of shape (EMBEDDING_DIM,).
    """
    query_prefix, _ = _get_prefixes()
    prefixed = f"{query_prefix}{query}"
    arr = embed_texts([prefixed])[0]
    arr.flags.writeable = False
    return arr


def embed_passages(passages: list[str]) -> np.ndarray:
    """Embed document passages for indexing.

    Adds the appropriate passage prefix for the configured model.

    Args:
        passages: List of document text passages.

    Returns:
        numpy array of shape (len(passages), EMBEDDING_DIM).
    """
    _, passage_prefix = _get_prefixes()
    prefixed = [f"{passage_prefix}{p}" for p in passages]
    return embed_texts(prefixed)
