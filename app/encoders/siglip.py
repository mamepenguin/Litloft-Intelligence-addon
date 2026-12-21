"""Token-table lookup, batching and image preprocessing for the SigLIP encoders."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def create_text_encoder(directory: Path, meta: dict) -> tuple[object, object, object]:
    from app.encoders import _real

    directory = Path(directory)
    table = np.load(directory / "tokens.npy", mmap_mode="r")
    tokenizer = _real.load_tokenizer(
        directory / "tokenizer.json",
        int(meta["max_length"]),
    )
    session = _real.create_session(directory / "text_body.onnx")
    return session, tokenizer, table


def create_image_encoder(directory: Path) -> object:
    from app.encoders import _real

    return _real.create_session(Path(directory) / "vision.onnx")


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def _token_ids(tokenizer, text: str, max_length: int) -> list[int]:
    encoding = tokenizer.encode(str(text))
    ids = list(encoding.ids)
    mask = getattr(encoding, "attention_mask", None)
    if mask is not None:
        ids = ids[: sum(1 for flag in mask if flag)]
    return ids[:max_length]


def encode_text(session, tokenizer, table, meta: dict, text: str) -> np.ndarray:
    # SigLIP 2 was trained on queries padded to 64 ids and attends to every
    # position, pads included; hiding the pads changes the vector (cosine 0.44).
    max_length = int(meta["max_length"])
    ids = _token_ids(tokenizer, text, max_length)
    row = np.zeros(max_length, dtype=np.int64)
    row[: len(ids)] = ids
    embeddings = np.asarray(table[row], dtype=np.float32)[None, :, :]
    outputs = session.run(None, {"inputs_embeds": embeddings})
    return normalize_vector(np.asarray(outputs[0], dtype=np.float32)[0])


def preprocess_image(image, *, size: int, resample: int, mean, std) -> np.ndarray:
    rgb = image.convert("RGB").resize((size, size), resample)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)


def encode_image(session, meta: dict, image) -> np.ndarray:
    pixels = preprocess_image(
        image,
        size=int(meta["image_size"]),
        resample=int(meta["resample"]),
        mean=meta["mean"],
        std=meta["std"],
    )
    outputs = session.run(None, {"pixel_values": pixels})
    return normalize_vector(np.asarray(outputs[0], dtype=np.float32)[0])
