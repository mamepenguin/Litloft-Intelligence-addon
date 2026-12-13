"""The windows SPEC-ADDON-210 defines, computed from stored segments independently of
the addon, and an embedder double whose vector identifies the text it was given.

The model takes one stored chunk per segment, so it never depends on how find merges
the chunks of one segment.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass

import numpy as np

WINDOW_SECONDS = 60.0
WINDOW_CHARS = 1000
REPEAT_SECONDS = 60.0

ID = re.compile(r"^txt_(?P<file>.+)_(?P<chunk>\d+)_(?P<ordinal>[0-9a-f]{8})$")


@dataclass(frozen=True)
class Segment:
    chunk: int
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Window:
    text: str
    start: float
    end: float
    chunk: int


def _parts(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n") if p.strip()]


def new_lines(segments: list[Segment]) -> list[list[str]]:
    last_end: dict[str, float] = {}
    out: list[list[str]] = []
    for seg in segments:
        kept: list[str] = []
        for part in _parts(seg.text):
            repeated = part in last_end and seg.start - last_end[part] <= REPEAT_SECONDS
            if repeated or part in kept:
                continue
            kept.append(part)
        out.append(kept)
        for part in _parts(seg.text):
            last_end[part] = max(last_end.get(part, seg.end), seg.end)
    return out


def pieces(line: str) -> list[str]:
    return [line[i:i + WINDOW_CHARS] for i in range(0, len(line), WINDOW_CHARS)]


def windows(segments: list[Segment]) -> list[Window]:
    out: list[Window] = []
    open_: Window | None = None
    for seg, lines in zip(segments, new_lines(segments)):
        for line in lines:
            for piece in pieces(line):
                if (
                    open_ is not None
                    and seg.start - open_.start < WINDOW_SECONDS
                    and len(open_.text) + 1 + len(piece) <= WINDOW_CHARS
                ):
                    open_ = Window(
                        open_.text + "\n" + piece, open_.start, max(open_.end, seg.end),
                        open_.chunk,
                    )
                else:
                    if open_ is not None:
                        out.append(open_)
                    open_ = Window(piece, seg.start, seg.end, seg.chunk)
    if open_ is not None:
        out.append(open_)
    return out


def vector_for(text: str, dim: int) -> np.ndarray:
    v = np.random.default_rng(zlib.crc32(text.encode("utf-8"))).standard_normal(dim)
    v = v.astype(np.float32)
    return v / np.linalg.norm(v)


class Embedder:
    """``embed_passages``: records every call and answers one vector per text."""

    def __init__(self, dim: int):
        self.dim = dim
        self.calls: list[list[str]] = []
        self.error: BaseException | None = None
        self.on_call = None

    def __call__(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        if self.on_call is not None:
            self.on_call(texts)
        if self.error is not None:
            raise self.error
        return [vector_for(t, self.dim) for t in texts]

    @property
    def texts(self) -> list[str]:
        return [t for call in self.calls for t in call]


def parse_id(emb_id: str) -> tuple[str, int, int]:
    match = ID.match(emb_id)
    assert match, f"{emb_id!r} is not txt_<file_id>_<chunk_index>_<8 hex digits>"
    return match["file"], int(match["chunk"]), int(match["ordinal"], 16)
