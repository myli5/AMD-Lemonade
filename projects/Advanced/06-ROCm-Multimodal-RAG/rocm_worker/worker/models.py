"""PyTorch models running on the AMD GPU via ROCm (HIP exposes itself through torch.cuda).

All models are lazy-loaded singletons. A single lock serialises GPU inference so
concurrent requests don't fight over the integrated GPU's memory.
"""
from __future__ import annotations

import logging
import os
import threading
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from . import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
GPU_LOCK = threading.Lock()
log = logging.getLogger(__name__)

# MIOpen (ROCm's cuDNN) JIT-compiles kernels such as BatchNorm with hipRTC. On the
# Windows ROCm wheels that compile can fail ("'type_traits' file not found"), so by
# default on Windows we route conv/batch-norm through PyTorch's native HIP kernels.
DISABLE_MIOPEN = os.getenv("DISABLE_MIOPEN", "1" if os.name == "nt" else "0") == "1"
if DEVICE == "cuda" and DISABLE_MIOPEN:
    torch.backends.cudnn.enabled = False


def device_info() -> dict:
    info = {
        "device": DEVICE,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "dtype": str(DTYPE),
        "miopen": torch.backends.cudnn.enabled,
    }
    if DEVICE == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(
            name=props.name,
            arch=getattr(props, "gcnArchName", None),  # expect "gfx1151" on Radeon 8060S
            total_memory_gb=round(props.total_memory / 1024**3, 1),
        )
    return info


def _batches(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def _normalize(t: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(t.float(), dim=-1)


# --------------------------------------------------------------------------- loaders
@lru_cache(maxsize=1)
def _text_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.TEXT_EMBED_MODEL, device=DEVICE)


@lru_cache(maxsize=1)
def _clip():
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(config.CLIP_MODEL, torch_dtype=DTYPE).to(DEVICE).eval()
    return model, CLIPProcessor.from_pretrained(config.CLIP_MODEL)


@lru_cache(maxsize=1)
def _blip():
    from transformers import BlipForConditionalGeneration, BlipProcessor

    model = (
        BlipForConditionalGeneration.from_pretrained(config.CAPTION_MODEL, torch_dtype=DTYPE)
        .to(DEVICE)
        .eval()
    )
    return model, BlipProcessor.from_pretrained(config.CAPTION_MODEL)


@lru_cache(maxsize=1)
def _ocr():
    import easyocr  # PyTorch-based OCR, runs on ROCm through torch.cuda

    return easyocr.Reader(config.OCR_LANGS, gpu=DEVICE == "cuda")


def warmup() -> None:
    _text_model()
    _clip()
    _blip()
    _ocr()


def loaded_models() -> list[str]:
    names = {"text_embed": _text_model, "clip": _clip, "caption": _blip, "ocr": _ocr}
    return [k for k, fn in names.items() if fn.cache_info().currsize]


# --------------------------------------------------------------------------- inference
def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    if not texts:
        return []
    if is_query and config.TEXT_QUERY_PREFIX:
        texts = [config.TEXT_QUERY_PREFIX + t for t in texts]
    model = _text_model()
    with GPU_LOCK, torch.inference_mode():
        vecs = model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
    return vecs.astype(np.float32).tolist()


def clip_images(images: list[Image.Image]) -> list[list[float]]:
    if not images:
        return []
    model, proc = _clip()
    out: list[list[float]] = []
    with GPU_LOCK, torch.inference_mode():
        for batch in _batches(images, 16):
            pixels = proc(images=batch, return_tensors="pt")["pixel_values"].to(DEVICE, DTYPE)
            out.extend(_normalize(model.get_image_features(pixel_values=pixels)).cpu().tolist())
    return out


def clip_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model, proc = _clip()
    out: list[list[float]] = []
    with GPU_LOCK, torch.inference_mode():
        for batch in _batches(texts, 64):
            inputs = proc(text=batch, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
            out.extend(_normalize(model.get_text_features(**inputs)).cpu().tolist())
    return out


def caption_images(images: list[Image.Image]) -> list[str]:
    if not images:
        return []
    model, proc = _blip()
    out: list[str] = []
    with GPU_LOCK, torch.inference_mode():
        for batch in _batches(images, 8):
            pixels = proc(images=batch, return_tensors="pt")["pixel_values"].to(DEVICE, DTYPE)
            ids = model.generate(pixel_values=pixels, max_new_tokens=40)
            out.extend(s.strip() for s in proc.batch_decode(ids, skip_special_tokens=True))
    return out


def _limit_size(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    scale = max_side / max(w, h)
    if scale >= 1:
        return img
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def ocr_image(image: Image.Image) -> str:
    reader = _ocr()
    arr = np.array(_limit_size(image.convert("RGB"), config.OCR_MAX_SIDE))
    try:
        with GPU_LOCK:
            lines = reader.readtext(arr, detail=0, paragraph=True)
    except RuntimeError:
        log.exception("OCR failed; continuing without OCR text for this image")
        return ""
    return "\n".join(s for s in lines if s).strip()
