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
    return float(left @ right / denominator)


def lowest_cosine(left_vectors, right_vectors) -> float:
    pairs = zip(left_vectors, right_vectors)
    lowest = 1.0
    for left, right in pairs:
        value = cosine(left, right)
        if value < lowest:
            lowest = value
    return lowest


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
    sentence_tokens = len(tokenizer.encode(LONG_PROBE_SENTENCE).ids)
    if sentence_tokens <= 0:
        items.append(LONG_PROBE_SENTENCE)
        return items
    repeats = max(1, math.ceil(target_tokens / sentence_tokens))
    text = LONG_PROBE_SENTENCE * repeats
    tokens = len(tokenizer.encode(text).ids)
    while tokens < target_tokens:
        repeats += 1
        grown = LONG_PROBE_SENTENCE * repeats
        new_tokens = len(tokenizer.encode(grown).ids)
        if new_tokens <= tokens:
            break
        text = grown
        tokens = new_tokens
    items.append(text)
    return items
