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
import app.encoders.siglip as siglip
import app.encoders.store as store
import app.encoders.text as text

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        required=True,
        choices=("text", "siglip-text", "siglip-vision"),
    )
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


def _dynamo_kw() -> dict:
    import inspect

    import torch

    kwargs = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    return kwargs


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
    kwargs = _dynamo_kw()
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


def _copy_siglip_tokenizer(processor, snapshot_dir: Path, out_dir: Path) -> None:
    destination = out_dir / "tokenizer.json"
    source = snapshot_dir / "tokenizer.json"
    if source.is_file():
        shutil.copyfile(source, destination)
        return
    tokenizer = getattr(processor, "tokenizer", None)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        backend.save(os.fspath(destination))
        return
    tokenizer.save_pretrained(str(out_dir))


def _export_siglip_text_body(text_model, out_path: Path, dim: int, max_length: int) -> None:
    import torch
    from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

    class _TextBody(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            transformer = model.text_model
            self.position_embedding = transformer.embeddings.position_embedding
            self.register_buffer("position_ids", transformer.embeddings.position_ids)
            self.encoder = transformer.encoder
            self.final_layer_norm = transformer.final_layer_norm
            self.head = transformer.head

        def forward(self, inputs_embeds, attention_mask):
            seq_length = inputs_embeds.shape[-2]
            position_ids = self.position_ids[:, :seq_length]
            hidden = inputs_embeds + self.position_embedding(position_ids)
            mask = _prepare_4d_attention_mask(attention_mask, hidden.dtype)
            outputs = self.encoder(
                inputs_embeds=hidden,
                attention_mask=mask,
                return_dict=False,
            )
            last = self.final_layer_norm(outputs[0])
            pooled = last[:, -1, :]
            return self.head(pooled)

    wrapper = _TextBody(text_model)
    wrapper.eval()
    dummy_embeds = torch.zeros((1, max_length, dim), dtype=torch.float32)
    dummy_mask = torch.ones((1, max_length), dtype=torch.long)
    dummy_mask[0, max_length // 2 :] = 0
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_embeds, dummy_mask),
            os.fspath(out_path),
            input_names=["inputs_embeds", "attention_mask"],
            output_names=["embedding"],
            opset_version=17,
            **_dynamo_kw(),
        )


def _export_siglip_vision(vision_model, out_path: Path, image_size: int) -> None:
    import torch

    class _Vision(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, pixel_values):
            outputs = self.model(pixel_values=pixel_values, return_dict=False)
            return outputs[1]

    wrapper = _Vision(vision_model)
    wrapper.eval()
    dummy_pixels = torch.zeros(
        (1, 3, image_size, image_size), dtype=torch.float32
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_pixels,),
            os.fspath(out_path),
            input_names=["pixel_values"],
            output_names=["embedding"],
            opset_version=17,
            **_dynamo_kw(),
        )


def _build_siglip_text(model: str, out_dir: Path, cache_dir: Path) -> dict:
    started = time.monotonic()
    max_length = 64
    result = lambda outcome, reason="", lowest=None, snapshot="", dim=None: {
        "outcome": outcome,
        "reason": reason,
        "lowest_cosine": lowest,
        "seconds": time.monotonic() - started,
        "snapshot": snapshot,
        "dim": dim if dim is not None else store.SIGLIP_MODEL_DIMS.get(model),
        "max_length": max_length,
    }
    if model not in store.SIGLIP_MODEL_DIMS:
        return result("failed", f"unsupported model {model}")
    try:
        import numpy as np
        import torch
        from transformers import AutoProcessor, SiglipTextModel
    except Exception as exc:
        return result("not_cached", f"load failed: {exc}")
    snapshot = _snapshot_name(cache_dir, model)
    try:
        processor = AutoProcessor.from_pretrained(model, cache_dir=str(cache_dir))
        text_model = SiglipTextModel.from_pretrained(
            model, cache_dir=str(cache_dir)
        )
    except Exception as exc:
        return result("not_cached", f"load failed offline: {exc}", snapshot=snapshot)
    text_model.eval()
    dim = int(text_model.config.hidden_size)
    snapshot_dir = cache_dir / store.hf_folder(model) / "snapshots" / snapshot
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = text_model.text_model.embeddings.token_embedding.weight.detach().cpu()
    if weights.dtype != torch.float32:
        weights = weights.float()
    np.save(out_dir / "tokens.npy", weights.numpy())
    del weights
    _export_siglip_text_body(text_model, out_dir / "text_body.onnx", dim, max_length)
    _copy_siglip_tokenizer(processor, snapshot_dir, out_dir)

    from app.encoders import _real

    session = _real.create_session(out_dir / "text_body.onnx")
    tokenizer = _real.load_tokenizer(out_dir / "tokenizer.json", max_length)
    table = np.load(out_dir / "tokens.npy", mmap_mode="r")
    meta = {"dim": dim, "max_length": max_length}
    probe_texts = probes.text_probes(tokenizer)
    lowest = 1.0
    failed_index = None
    for index, probe_text in enumerate(probe_texts):
        inputs = processor(
            text=[probe_text],
            return_tensors="pt",
            padding="max_length",
            max_length=max_length,
            truncation=True,
        )
        with torch.no_grad():
            feats = text_model(**inputs)[1]
            feats = feats / feats.norm(dim=-1, keepdim=True)
        torch_vec = feats.squeeze(0).cpu().numpy().astype(np.float32)
        onnx_vec = siglip.encode_text(session, tokenizer, table, meta, probe_text)
        value = probes.cosine(torch_vec, onnx_vec)
        if value < lowest:
            lowest, failed_index = value, index + 1
    lowest = float(lowest)
    ok = lowest >= probes.COSINE_THRESHOLD
    reason = (
        ""
        if ok
        else f"probe {failed_index} lowest cosine {lowest} below {probes.COSINE_THRESHOLD}"
    )
    return result(
        "ok" if ok else "rejected",
        reason,
        lowest=lowest,
        snapshot=snapshot,
        dim=dim,
    )


def _build_siglip_vision(model: str, out_dir: Path, cache_dir: Path) -> dict:
    started = time.monotonic()
    result = lambda outcome, reason="", lowest=None, snapshot="", dim=None, image_size=None, resample=None, mean=None, std=None: {
        "outcome": outcome,
        "reason": reason,
        "lowest_cosine": lowest,
        "seconds": time.monotonic() - started,
        "snapshot": snapshot,
        "dim": dim if dim is not None else store.SIGLIP_MODEL_DIMS.get(model),
        "image_size": image_size,
        "resample": resample,
        "mean": mean if mean is not None else [],
        "std": std if std is not None else [],
    }
    if model not in store.SIGLIP_MODEL_DIMS:
        return result("failed", f"unsupported model {model}")
    try:
        import torch
        from transformers import AutoProcessor, SiglipVisionModel
    except Exception as exc:
        return result("not_cached", f"load failed: {exc}")
    snapshot = _snapshot_name(cache_dir, model)
    try:
        processor = AutoProcessor.from_pretrained(model, cache_dir=str(cache_dir))
        vision_model = SiglipVisionModel.from_pretrained(
            model, cache_dir=str(cache_dir)
        )
    except Exception as exc:
        return result("not_cached", f"load failed offline: {exc}", snapshot=snapshot)
    vision_model.eval()
    image_processor = processor.image_processor
    size = getattr(image_processor, "size", {}) or {}
    image_size = int(
        size.get("height")
        or size.get("width")
        or size.get("shortest_edge")
        or 256
    )
    resample = int(getattr(image_processor, "resample", 2))
    mean = [float(v) for v in getattr(image_processor, "image_mean", (0.5, 0.5, 0.5))]
    std = [float(v) for v in getattr(image_processor, "image_std", (0.5, 0.5, 0.5))]
    dim = int(vision_model.config.hidden_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    _export_siglip_vision(vision_model, out_dir / "vision.onnx", image_size)

    from app.encoders import _real

    session = _real.create_session(out_dir / "vision.onnx")
    meta = {
        "dim": dim,
        "image_size": image_size,
        "resample": resample,
        "mean": mean,
        "std": std,
    }
    lowest = 1.0
    failed_index = None
    for index, (_name, image) in enumerate(probes.image_probes().items()):
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = vision_model(
                pixel_values=inputs["pixel_values"], return_dict=False
            )
            feats = outputs[1]
            feats = feats / feats.norm(dim=-1, keepdim=True)
        torch_vec = feats.squeeze(0).cpu().numpy().astype(np.float32)
        onnx_vec = siglip.encode_image(session, meta, image)
        value = probes.cosine(torch_vec, onnx_vec)
        if value < lowest:
            lowest, failed_index = value, index + 1
    lowest = float(lowest)
    ok = lowest >= probes.COSINE_THRESHOLD
    reason = (
        ""
        if ok
        else f"probe {failed_index} lowest cosine {lowest} below {probes.COSINE_THRESHOLD}"
    )
    return result(
        "ok" if ok else "rejected",
        reason,
        lowest=lowest,
        snapshot=snapshot,
        dim=dim,
        image_size=image_size,
        resample=resample,
        mean=mean,
        std=std,
    )


def _failed_fields(part: str, model: str, reason: str) -> dict:
    if part == "text":
        return {
            "outcome": "failed",
            "reason": reason,
            "lowest_cosine": None,
            "seconds": 0.0,
            "snapshot": "",
            "dim": None,
            "pooling": None,
            "normalize": True,
            "max_seq_length": None,
        }
    if part == "siglip-text":
        return {
            "outcome": "failed",
            "reason": reason,
            "lowest_cosine": None,
            "seconds": 0.0,
            "snapshot": "",
            "dim": store.SIGLIP_MODEL_DIMS.get(model),
            "max_length": 64,
        }
    return {
        "outcome": "failed",
        "reason": reason,
        "lowest_cosine": None,
        "seconds": 0.0,
        "snapshot": "",
        "dim": store.SIGLIP_MODEL_DIMS.get(model),
        "image_size": None,
        "resample": None,
        "mean": [],
        "std": [],
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out_dir = Path(args.out)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    import app.config as config

    cache_dir = Path(config.settings.model_cache_dir)
    try:
        if args.part == "text":
            fields = _build_text(args.model, out_dir, cache_dir)
        elif args.part == "siglip-text":
            fields = _build_siglip_text(args.model, out_dir, cache_dir)
        else:
            fields = _build_siglip_vision(args.model, out_dir, cache_dir)
    except Exception as exc:
        logger.exception("Build failed for %s", args.model)
        fields = _failed_fields(args.part, args.model, str(exc) or type(exc).__name__)
    _write_outcome(out_dir, args.part, fields)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
