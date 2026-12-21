"""Fixed probes for build-time agreement checks and the cosine comparison."""

from __future__ import annotations

import math

import numpy as np

COSINE_THRESHOLD = 0.99999

LONG_PROBE_SENTENCE = "今日は晴れていて、散歩に出かけた。"


def cosine(a, b) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    value = float(left @ right / denominator)
    if not math.isfinite(value):
        return -1.0
    return value


def lowest_cosine(left_vectors, right_vectors) -> float:
    pairs = zip(left_vectors, right_vectors)
    lowest = 1.0
    for left, right in pairs:
        value = cosine(left, right)
        if value < lowest:
            lowest = value
    return lowest


def _token_count(encoding) -> int:
    mask = getattr(encoding, "attention_mask", None)
    if mask is not None:
        return sum(1 for flag in mask if flag)
    return len(encoding.ids)


def text_probes(tokenizer=None, target_tokens: int = 2500) -> list[str]:
    items = [
        "猫が走っているシーン",
        "Thank you ",
        "  leading and trailing  ",
        "全角スペース\u3000",
        "\u3000全角スペース",
        "line one\nline two\n",
        "👩🏽‍💻 🇯🇵 e\u0301",
        "Rewriting the app in SwiftUI を始めた",
        "2024-12-20 #12 (v1.0)",
        "The Quick BROWN fox",
        "The quick brown fox",
        "",
        " ",
    ]
    if tokenizer is None:
        items.append(LONG_PROBE_SENTENCE)
        return items
    sentence_tokens = _token_count(tokenizer.encode(LONG_PROBE_SENTENCE))
    if sentence_tokens <= 0:
        items.append(LONG_PROBE_SENTENCE)
        return items
    repeats = max(1, math.ceil(target_tokens / sentence_tokens))
    text = LONG_PROBE_SENTENCE * repeats
    tokens = _token_count(tokenizer.encode(text))
    while tokens < target_tokens:
        repeats += 1
        grown = LONG_PROBE_SENTENCE * repeats
        new_tokens = _token_count(tokenizer.encode(grown))
        if new_tokens <= tokens:
            break
        text = grown
        tokens = new_tokens
    items.append(text)
    return items


def image_probes() -> dict[str, object]:
    from PIL import Image

    rng = np.random.default_rng(20261220)

    def noise(*shape):
        return rng.integers(0, 256, shape, dtype=np.uint8)

    gradient = np.linspace(0, 255, 640, dtype=np.float32)[None, :, None] * np.ones(
        (360, 1, 3), np.float32
    )
    rgb = np.clip(
        gradient + rng.normal(0, 12, (360, 640, 3)), 0, 255
    ).astype(np.uint8)
    rgba = noise(100, 120, 4)
    rgba[:, 60:, 3] = 0
    return {
        "rgb 640x360": Image.fromarray(rgb),
        "rgba half transparent": Image.fromarray(rgba),
        "palette": Image.fromarray(noise(100, 100, 3)).convert("P"),
        "grayscale": Image.fromarray(noise(200, 300)),
        "cmyk": Image.fromarray(noise(128, 128, 3)).convert("CMYK"),
        "8x8": Image.fromarray(noise(8, 8, 3)),
        "2000x50": Image.fromarray(noise(50, 2000, 3)),
        "256x256": Image.fromarray(noise(256, 256, 3)),
    }
