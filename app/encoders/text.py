"""Tokenization, batching and pooling for the ONNX text encoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MAX_BATCH_ROWS = 32
MAX_BATCH_TOKENS = 16_384


def create_encoder(directory: Path, meta: dict) -> tuple[object, object]:
    from app.encoders import _real

    session = _real.create_session(Path(directory) / "model.onnx")
    tokenizer = _real.load_tokenizer(
        Path(directory) / "tokenizer.json",
        int(meta["max_seq_length"]),
    )
    return session, tokenizer


def _output_names(session) -> list[str]:
    try:
        outputs = session.get_outputs()
        names = [getattr(output, "name", None) for output in outputs]
        names = [name for name in names if isinstance(name, str)]
        if names:
            return names
    except Exception:
        pass
    return ["token_embeddings"]


def _pool(hidden: np.ndarray, mask: np.ndarray, pooling: str) -> np.ndarray:
    if pooling == "cls":
        return hidden[:, 0, :]
    if pooling == "mean":
        weights = mask.astype(np.float32)[..., None]
        summed = (hidden * weights).sum(axis=1)
        counts = np.maximum(weights.sum(axis=1), 1.0)
        return summed / counts
    raise ValueError(f"unknown pooling: {pooling!r}")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (vectors / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def _tokens_without_padding(encoding) -> list[int]:
    # A tokenizer.json that enables padding (granite's does) pads encode_batch to the
    # longest row; the attention mask says which ids are real.
    ids = list(encoding.ids)
    mask = getattr(encoding, "attention_mask", None)
    if mask is None:
        return ids
    return ids[: sum(1 for flag in mask if flag)]


def encode_texts(session, tokenizer, meta: dict, texts: list[str]) -> np.ndarray:
    dim = int(meta["dim"])
    if not texts:
        return np.empty((0, dim), dtype=np.float32)

    cleaned = [str(text).strip() for text in texts]
    encodings = tokenizer.encode_batch(cleaned)
    id_rows = [_tokens_without_padding(encoding) for encoding in encodings]
    count = len(id_rows)
    result = np.empty((count, dim), dtype=np.float32)

    order = sorted(range(count), key=lambda index: len(id_rows[index]))
    position = 0
    output_names = _output_names(session)
    pooling = str(meta.get("pooling", "mean"))

    while position < len(order):
        batch_indices: list[int] = []
        batch_width = 0
        while position < len(order):
            index = order[position]
            length = len(id_rows[index])
            if not batch_indices:
                batch_indices.append(index)
                batch_width = length
                position += 1
                if length > MAX_BATCH_TOKENS:
                    break
                continue
            rows = len(batch_indices) + 1
            width = max(batch_width, length)
            if rows <= MAX_BATCH_ROWS and rows * width <= MAX_BATCH_TOKENS:
                batch_indices.append(index)
                batch_width = width
                position += 1
            else:
                break

        width = max(len(id_rows[index]) for index in batch_indices)
        ids = np.zeros((len(batch_indices), width), dtype=np.int64)
        mask = np.zeros((len(batch_indices), width), dtype=np.int64)
        for row, index in enumerate(batch_indices):
            sequence = id_rows[index]
            ids[row, : len(sequence)] = sequence
            mask[row, : len(sequence)] = 1

        outputs = session.run(
            output_names,
            {"input_ids": ids, "attention_mask": mask},
        )
        hidden = np.asarray(outputs[0], dtype=np.float32)
        pooled = _normalize(_pool(hidden, mask, pooling))
        for row, index in enumerate(batch_indices):
            result[index] = pooled[row]

    return result
