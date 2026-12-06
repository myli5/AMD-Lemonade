"""ROCm container service: PyTorch OCR, vision and embeddings over HTTP."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from . import config, models, processing

log = logging.getLogger("rocm_worker")
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("Device: %s", models.device_info())
    if config.WARMUP:
        log.info("Warming up models...")
        models.warmup()
    yield


app = FastAPI(title="ROCm worker", lifespan=lifespan)


class FileRef(BaseModel):
    path: str  # relative to DATA_DIR
    source_type: Literal["pdf", "image", "video"] = "pdf"


class ProcessRequest(FileRef):
    doc_id: str
    filename: str
    page_start: int = 0
    page_end: int | None = None


class TextsRequest(BaseModel):
    texts: list[str]
    is_query: bool = False


def _path(rel: str):
    try:
        p = config.resolve_data_path(rel)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not p.is_file():
        raise HTTPException(404, f"File not found: {rel}")
    return p


@app.get("/health")
def health():
    return {"status": "ok", **models.device_info(), "loaded_models": models.loaded_models()}


@app.post("/inspect")
def inspect(req: FileRef):
    return processing.inspect(_path(req.path), req.source_type)


@app.post("/process")
def process(req: ProcessRequest):
    path = _path(req.path)
    t0 = time.perf_counter()
    if req.source_type == "pdf":
        result = processing.process_pdf(path, req.doc_id, req.filename, req.page_start, req.page_end)
    elif req.source_type == "image":
        result = processing.process_image(path, req.doc_id, req.filename)
    else:
        result = processing.process_video(path, req.doc_id, req.filename)
    result["seconds"] = round(time.perf_counter() - t0, 2)
    log.info(
        "%s [%s-%s]: %d text, %d image points in %.1fs",
        req.filename, req.page_start, req.page_end,
        len(result["text_points"]), len(result["image_points"]), result["seconds"],
    )
    return result


@app.post("/embed/text")
def embed_text(req: TextsRequest):
    return {"vectors": models.embed_texts(req.texts, is_query=req.is_query)}


@app.post("/embed/clip-text")
def embed_clip_text(req: TextsRequest):
    return {"vectors": models.clip_texts(req.texts)}


@app.post("/caption")
def caption(req: FileRef):
    return {"caption": models.caption_images([Image.open(_path(req.path)).convert("RGB")])[0]}


@app.post("/ocr")
def ocr(req: FileRef):
    return {"text": models.ocr_image(Image.open(_path(req.path)))}
