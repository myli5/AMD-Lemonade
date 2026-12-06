"""FastAPI server: web UI + REST API for the GraphRAG knowledge-graph assistant."""
from __future__ import annotations

import json
import logging
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from lngraph.assistant import Assistant
from lngraph.communities import build_communities
from lngraph.config import settings
from lngraph.ingest import SUPPORTED, Ingestor, read_bytes
from lngraph.llm import Lemonade
from lngraph.store import GraphStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpx2", "httpcore", "neo4j", "openai"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("app")

STATIC = Path(__file__).parent / "static"
store, llm = GraphStore(), Lemonade()
assistant, ingestor = Assistant(store, llm), Ingestor(store, llm)
jobs: dict[str, dict] = {}
_job_lock = threading.Lock()  # one heavy job (ingest / communities) at a time: local LLM is the bottleneck

@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        store.verify()
        ingestor.ensure_schema()
        log.info("Neo4j + Lemonade ready")
    except Exception as e:  # keep the UI up so /api/health can explain what is wrong
        log.error("startup check failed: %s", e)
    yield
    store.close()


app = FastAPI(title="Lemonade GraphRAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    out = {"lemonade": {"url": settings.lemonade_base_url, "chat_model": settings.chat_model,
                        "embed_model": settings.embed_model, "rerank_model": settings.rerank_model},
           "neo4j": {"uri": settings.neo4j_uri}}
    try:
        models = llm.models()
        out["lemonade"]["ok"] = True
        out["lemonade"]["missing"] = [m for m in (settings.chat_model, settings.embed_model) if m not in models]
    except Exception as e:
        out["lemonade"].update(ok=False, error=str(e))
    try:
        store.verify()
        out["neo4j"]["ok"] = True
    except Exception as e:
        out["neo4j"].update(ok=False, error=str(e))
    return out


@app.get("/api/stats")
def stats() -> dict:
    return store.stats()


@app.get("/api/graph")
def graph(limit: int = 150, focus: str | None = None, hops: int = 1) -> dict:
    return store.graph_view(limit=min(limit, 1000), focus=focus or None, hops=hops)


@app.get("/api/entity/{key}")
def entity(key: str) -> dict:
    rows = store.run(
        """MATCH (e:Entity {key:$key})
           OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(e)
           WITH e, collect({doc:c.doc_name, text:left(c.text, 400)})[..5] AS chunks
           OPTIONAL MATCH (e)-[:IN_COMMUNITY]->(cm:Community)
           RETURN e.name AS name, e.type AS type, e.description AS description, e.mentions AS mentions,
                  chunks, collect(cm.title) AS communities""",
        key=key,
    )
    if not rows:
        raise HTTPException(404, "entity not found")
    return rows[0]


# ------------------------------------------------------------------ jobs
def _start_job(kind: str, fn) -> str:
    job_id = uuid.uuid4().hex[:8]
    jobs[job_id] = {"id": job_id, "kind": kind, "status": "queued", "message": "waiting...", "progress": 0.0, "result": None}

    def progress(msg: str, frac: float) -> None:
        jobs[job_id].update(message=msg, progress=round(frac, 3))

    def runner() -> None:
        with _job_lock:
            jobs[job_id]["status"] = "running"
            try:
                jobs[job_id]["result"] = fn(progress)
                jobs[job_id].update(status="done", progress=1.0)
            except Exception as e:
                log.exception("job %s failed", job_id)
                jobs[job_id].update(status="error", message=str(e))

    threading.Thread(target=runner, daemon=True).start()
    return job_id


@app.post("/api/ingest")
async def ingest(files: list[UploadFile] = File(default=[]), text: str = Form(default=""), name: str = Form(default="")) -> dict:
    docs: list[tuple[str, str]] = []
    for f in files:
        suffix = Path(f.filename or "").suffix.lower()
        if suffix not in SUPPORTED:
            raise HTTPException(400, f"unsupported file type: {f.filename}")
        try:
            content = read_bytes(f.filename or "upload", await f.read())
        except Exception as e:
            raise HTTPException(400, f"could not read {f.filename}: {e}")
        docs.append((f.filename or "upload", content))
    if text.strip():
        docs.append((name.strip() or "pasted-text", text))
    if not docs:
        raise HTTPException(400, "provide files or text")

    def work(progress):
        results = []
        for i, (doc_name, content) in enumerate(docs):
            sub = lambda m, f, i=i: progress(m, (i + f) / len(docs))
            results.append(ingestor.ingest_text(doc_name, content, progress=sub))
        return results

    return {"job_id": _start_job("ingest", work)}


@app.post("/api/communities")
def communities() -> dict:
    return {"job_id": _start_job("communities", lambda progress: {"communities": build_communities(store, llm, progress)})}


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    return jobs[job_id]


# ------------------------------------------------------------------ chat
class ChatRequest(BaseModel):
    message: str
    mode: str = "auto"
    history: list[dict] = []


@app.post("/api/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    """Streams NDJSON: {"type":"context",...} then {"type":"token","text":...}* then {"type":"done"}."""

    def gen():
        try:
            r, stream = assistant.answer_stream(req.message, req.mode, req.history)
            yield json.dumps({"type": "context", "mode": r.mode, "sources": r.sources, "graph": r.graph,
                              "cypher": r.cypher, "rows": (r.rows or [])[:20],
                              "entities": [{"key": e["key"], "name": e["name"], "type": e.get("type")} for e in r.entities]},
                             default=str) + "\n"
            for tok in stream:
                yield json.dumps({"type": "token", "text": tok}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        except Exception as e:
            log.exception("chat failed")
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")
