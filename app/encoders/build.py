"""The build child: exports one encoder part and compares its probes with torch."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import app.encoders.probes as probes
import app.encoders.store as store
import app.encoders.text as text

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=("text",))
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    return parser


def _write_outcome(out_dir: Path, part: str, fields: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"part-{part}.json").write_text(json.dumps(fields), encoding="utf-8")
    print(json.dumps(fields), flush=True)


def _snapshot_name(cache_dir: Path, model: str) -> str:
    folder = cache_dir / store.hf_folder(model)
    try:
        return (folder / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _export_transformer(sentence_model, out_path: Path) -> None:
    import torch

    transformer = sentence_model[0]

    class _TextExport(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, input_ids, attention_mask):
            output = self.module(
                {"input_ids": input_ids, "attention_mask": attention_mask}
            )
            if isinstance(output, dict):
                if "token_embeddings" in output:
                    return output["token_embeddings"]
                if "last_hidden_state" in output:
                    return output["last_hidden_state"]
                return next(iter(output.values()))
            if hasattr(output, "last_hidden_state"):
                return output.last_hidden_state
            if isinstance(output, (tuple, list)):
                return output[0]
            return output

    wrapper = _TextExport(transformer)
    wrapper.eval()
    # A mask with padding in it: a traced graph keeps whichever attention branch the
    # example takes, and an all-ones mask makes padded rows wrong for some models.
    dummy_ids = torch.ones((2, 8), dtype=torch.long)
    dummy_mask = torch.ones((2, 8), dtype=torch.long)
    dummy_mask[1, 5:] = 0
    kwargs = {}
    import inspect

    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            os.fspath(out_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["token_embeddings"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "attention_mask": {0: "batch", 1: "sequence"},
                "token_embeddings": {0: "batch", 1: "sequence"},
            },
            opset_version=17,
            **kwargs,
        )


def _copy_tokenizer(sentence_model, snapshot_dir: Path, out_dir: Path) -> None:
    destination = out_dir / "tokenizer.json"
    source = snapshot_dir / "tokenizer.json"
    if source.is_file():
        shutil.copyfile(source, destination)
        return
    sentence_model.tokenizer.backend_tokenizer.save(os.fspath(destination))


def _torch_encode(sentence_model, texts: list[str]):
    return sentence_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=len(texts),
    )


def _build_text(model: str, out_dir: Path, cache_dir: Path) -> dict:
    started = time.monotonic()
    if model not in store.TEXT_MODEL_DIMS:
        return {
            "outcome": "failed",
            "reason": f"unsupported model {model}",
            "lowest_cosine": None,
            "seconds": time.monotonic() - started,
            "snapshot": "",
            "dim": None,
            "pooling": None,
            "normalize": True,
            "max_seq_length": None,
        }
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        return {
            "outcome": "not_cached",
            "reason": f"load failed: {exc}",
            "lowest_cosine": None,
            "seconds": time.monotonic() - started,
            "snapshot": "",
            "dim": store.TEXT_MODEL_DIMS.get(model),
            "pooling": store.TEXT_MODEL_POOLING.get(model, "mean"),
            "normalize": True,
            "max_seq_length": 512,
        }
    snapshot = _snapshot_name(cache_dir, model)
    snapshot_dir = cache_dir / store.hf_folder(model) / "snapshots" / snapshot
    try:
        sentence_model = SentenceTransformer(
            model,
            cache_folder=str(cache_dir),
            device="cpu",
        )
    except Exception as exc:
        return {
            "outcome": "not_cached",
            "reason": f"load failed offline: {exc}",
            "lowest_cosine": None,
            "seconds": time.monotonic() - started,
            "snapshot": snapshot,
            "dim": store.TEXT_MODEL_DIMS.get(model),
            "pooling": store.TEXT_MODEL_POOLING.get(model, "mean"),
            "normalize": True,
            "max_seq_length": 512,
        }
    dim = int(sentence_model.get_sentence_embedding_dimension())
    pooling = store.TEXT_MODEL_POOLING.get(model, "mean")
    max_seq_length = int(getattr(sentence_model, "max_seq_length", 512))
    out_dir.mkdir(parents=True, exist_ok=True)
    _export_transformer(sentence_model, out_dir / "model.onnx")
    _copy_tokenizer(sentence_model, snapshot_dir, out_dir)

    from app.encoders import _real

    session = _real.create_session(out_dir / "model.onnx")
    tokenizer = _real.load_tokenizer(out_dir / "tokenizer.json", max_seq_length)
    meta = {
        "dim": dim,
        "pooling": pooling,
        "normalize": True,
        "max_seq_length": max_seq_length,
    }
    from app.workers import embedder

    query_prefix, passage_prefix = embedder._get_prefixes()
    base = probes.text_probes(tokenizer)
    variants = [query_prefix + item for item in base] + [
        passage_prefix + item for item in base
    ]
    torch_single = [emb[0] for emb in (_torch_encode(sentence_model, [item]) for item in variants)]
    half = len(base)
    torch_batch = list(_torch_encode(sentence_model, variants[:half])) + list(
        _torch_encode(sentence_model, variants[half:])
    )
    onnx_single = [text.encode_texts(session, tokenizer, meta, [item])[0] for item in variants]
    onnx_batch = list(text.encode_texts(session, tokenizer, meta, variants[:half])) + list(
        text.encode_texts(session, tokenizer, meta, variants[half:])
    )
    lowest = 1.0
    failed_index = None
    for index, (left, right) in enumerate(zip(torch_single, onnx_single)):
        value = probes.cosine(left, right)
        if value < lowest:
            lowest, failed_index = value, index
    for index, (left, right) in enumerate(zip(torch_batch, onnx_batch)):
        value = probes.cosine(left, right)
        if value < lowest:
            lowest, failed_index = value, index
    for left, right in zip(onnx_single, onnx_batch):
        value = probes.cosine(left, right)
        if value < lowest:
            lowest, failed_index = value, None
    ok = lowest >= probes.COSINE_THRESHOLD
    reason = ""
    if not ok:
        where = f"probe {failed_index + 1}" if failed_index is not None else "probe"
        reason = f"{where} lowest cosine {lowest} below {probes.COSINE_THRESHOLD}"
    return {
        "outcome": "ok" if ok else "rejected",
        "reason": reason,
        "lowest_cosine": float(lowest),
        "seconds": time.monotonic() - started,
        "snapshot": snapshot,
        "dim": dim,
        "pooling": pooling,
        "normalize": True,
        "max_seq_length": max_seq_length,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    import app.config as config

    cache_dir = Path(config.settings.model_cache_dir)
    try:
        fields = _build_text(args.model, out_dir, cache_dir)
    except Exception as exc:
        logger.exception("Build failed for %s", args.model)
        fields = {
            "outcome": "failed",
            "reason": str(exc) or type(exc).__name__,
            "lowest_cosine": None,
            "seconds": 0.0,
            "snapshot": "",
            "dim": None,
            "pooling": None,
            "normalize": True,
            "max_seq_length": None,
        }
    _write_outcome(out_dir, args.part, fields)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
