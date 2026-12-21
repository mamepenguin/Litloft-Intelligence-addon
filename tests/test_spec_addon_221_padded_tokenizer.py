"""A tokenizer.json that turns padding on must not make padding part of a row."""

from types import SimpleNamespace

import numpy as np

from app.encoders import text


class _PaddingTokenizer:
    """encode_batch pads to the longest row, as granite's tokenizer.json does."""

    def __init__(self, rows):
        self._rows = rows

    def encode_batch(self, texts):
        width = max(len(self._rows[item]) for item in texts)
        encodings = []
        for item in texts:
            row = self._rows[item]
            pad = width - len(row)
            encodings.append(
                SimpleNamespace(
                    ids=row + [9] * pad,
                    attention_mask=[1] * len(row) + [0] * pad,
                )
            )
        return encodings


class _RecordingSession:
    def __init__(self):
        self.masks = []

    def get_outputs(self):
        return []

    def run(self, names, feeds):
        self.masks.append(feeds["attention_mask"].copy())
        ids = feeds["input_ids"]
        hidden = np.zeros((*ids.shape, 3), dtype=np.float32)
        hidden[..., 0] = 1.0
        return [hidden]


def test_spec_addon_221_item9_padding_added_by_the_tokenizer_is_masked_out():
    rows = {"short": [1, 2, 3], "long": [1, 2, 3, 4, 5, 6, 7]}
    session = _RecordingSession()
    meta = {"dim": 3, "pooling": "mean"}

    text.encode_texts(session, _PaddingTokenizer(rows), meta, ["short", "long"])

    masks = np.concatenate([mask.sum(axis=1) for mask in session.masks])
    assert sorted(masks.tolist()) == [3, 7]
