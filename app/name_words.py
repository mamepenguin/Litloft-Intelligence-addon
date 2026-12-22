"""Words of a file's own path and title, normalized for candidate filtering."""

from __future__ import annotations

import os
import unicodedata


def normalize_word(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _is_run_char(char: str) -> bool:
    return unicodedata.category(char)[0] in ("L", "N")


def _add_component(words: set[str], component: str) -> None:
    whole = normalize_word(component)
    if whole:
        words.add(whole)
    run: list[str] = []
    for char in component:
        if _is_run_char(char):
            run.append(char)
            continue
        if run:
            normalized = normalize_word("".join(run))
            if normalized:
                words.add(normalized)
            run = []
    if run:
        normalized = normalize_word("".join(run))
        if normalized:
            words.add(normalized)


def build_name_words(file_path: str | None, title: str | None) -> set[str]:
    """Normalized whole components and letter/number runs of a file's name."""
    words: set[str] = set()
    if file_path:
        parts = [part for part in file_path.split("/") if part]
        if parts:
            for folder in parts[:-1]:
                _add_component(words, folder)
            stem, _ = os.path.splitext(parts[-1])
            _add_component(words, stem)
    if title:
        _add_component(words, title)
    return words
