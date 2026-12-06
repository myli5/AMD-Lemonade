"""FastAPI backend: uploads, ingestion jobs, LangGraph chat, asset serving, health."""
from __future__ import annotations

import logging
import re
import shutil
import uuid
from pathlib import Path

import httpx
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import agent
from .config import settings
from .ingest import SOURCE_TYPES, ingest_document
from .registry import DocumentRegistry
from .vector_store import VectorStore
from .worker_client import WorkerClient

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Local Multimodal AI — FastAPI + LangGraph")
store = VectorStore()
worker = WorkerClient()
registry = DocumentRegistry(settings.data_dir / "documents.json")
UPLOADS = settings.data_dir / "uploads"
ASSETS = settings.data_dir / "assets"


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []
    doc_ids: list[str] | None = None


@app.get("/health")
def health():
    out: dict = {}
    try:
        out["rocm_worker"] = {"ok": True, **worker.health()}
    except Exception as e:
        out["rocm_worker"] = {"ok": False, "error": str(e)}
    try:
        out["qdrant"] = {"ok": True, **store.ping()}
    except Exception as e:
        out["qdrant"] = {"ok": False, "error": str(e)}
    try:
        r = httpx.get(f"{settings.lemonade_base_url}/models", timeout=5)
        r.raise_for_status()
        models = [m["id"] for m in r.json().get("data", [])]
        out["lemonade"] = {"ok": True, "model": settings.lemonade_model, "available": models,
                           "model_available": settings.lemonade_model in models}
    except Exception as e:
        out["lemonade"] = {"ok": False, "error": str(e)}
    return out


@app.post("/documents")
def upload(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "upload").name)
    source_type = SOURCE_TYPES.get(Path(name).suffix.lower())
    if not source_type:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(SOURCE_TYPES))}")
    doc_id = uuid.uuid4().hex[:12]
    dest = UPLOADS / doc_id / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    doc = registry.add({
        "doc_id": doc_id, "filename": name, "source_type": source_type,
        "path": dest.relative_to(settings.data_dir).as_posix(),
        "status": "queued", "progress": 0.0, "message": "Queued",
    })
    background_tasks.add_task(ingest_document, doc_id, registry, worker, store)
    return doc


@app.get("/documents")
def list_documents():
    return registry.list()


@app.get("/documents/{doc_id}")
def get_document(doc_id: str):
    doc = registry.get(doc_id)
    if not doc:
        raise HTTPException(404, "Not found")
    return doc


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if not registry.get(doc_id):
        raise HTTPException(404, "Not found")
    store.delete_doc(doc_id)
    shutil.rmtree(UPLOADS / doc_id, ignore_errors=True)
    shutil.rmtree(ASSETS / doc_id, ignore_errors=True)
    registry.delete(doc_id)
    return {"deleted": doc_id}


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Empty question")
    try:
        return agent.answer(req.question, req.history, req.doc_ids, store, worker, registry)
    except Exception as e:
        raise HTTPException(502, str(e))


@app.get("/assets/{rel_path:path}")
def asset(rel_path: str):
    p = (settings.data_dir / rel_path).resolve()
    if not any(root.resolve() in p.parents for root in (ASSETS, UPLOADS)) or not p.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(p)
