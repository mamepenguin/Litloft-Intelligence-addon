"""BLIP model backend for the caption helper process."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_torch = None
_transformers = None


def prepare() -> None:
    """Import torch and transformers before the helper sends its loading line."""
    global _torch, _transformers
    import torch
    import transformers

    _torch = torch
    _transformers = transformers


def load(model_id: str, cache_dir: str):
    """Load the BLIP processor and model and return them as one handle."""
    if _transformers is None:
        prepare()
    BlipProcessor = _transformers.BlipProcessor
    BlipForConditionalGeneration = _transformers.BlipForConditionalGeneration

    logger.info("Loading BLIP model: %s", model_id)
    processor = BlipProcessor.from_pretrained(model_id, cache_dir=cache_dir)
    model = BlipForConditionalGeneration.from_pretrained(
        model_id, cache_dir=cache_dir
    )
    model.eval()
    logger.info("BLIP model loaded successfully")
    return model, processor


def caption(model, image, max_tokens: int, num_beams: int) -> str:
    """Make a caption for an RGB image with the loaded model handle."""
    if _torch is None:
        prepare()
    net, processor = model
    inputs = processor(image, return_tensors="pt")

    generate_kwargs: dict = {"max_new_tokens": max_tokens}
    if num_beams > 1:
        generate_kwargs["num_beams"] = num_beams

    with _torch.no_grad():
        output_ids = net.generate(**inputs, **generate_kwargs)

    return processor.decode(output_ids[0], skip_special_tokens=True)
