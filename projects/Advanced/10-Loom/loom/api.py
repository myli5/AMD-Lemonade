"""Optional FastAPI app: submit tasks, poll status and events, fetch deliverables.

    loom api --port 8765
    POST /runs {"task": "...", "workspace": "C:/path/to/project"}
    GET  /runs?workspace=...            GET /runs/{run_id}?workspace=...
    GET  /runs/{run_id}/events?workspace=...&after=0
    GET  /files/{path}?workspace=...    (e.g. report.html)
"""
from __future__ import annotations

import json
import os
import threading
import uuid
import datetime as dt
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .agent import AgentConfig, Loom
from .llm import DEFAULT_BASE_URL, DEFAULT_MODEL, LLM
from .tools import Workspace, build_local_tools

try:  # newer FastAPI ships native OpenTelemetry; Loom stays local and does not need it
    app = FastAPI(title="Loom", version="0.1.0", telemetry={"tracing": False, "metrics": False, "logs": False})
except TypeError:  # older FastAPI without the telemetry argument
    app = FastAPI(title="Loom", version="0.1.0")
_lock = threading.Lock()  # one local model -> one run at a time
_active: dict[str, str] = {}


class RunRequest(BaseModel):
    task: str
    workspace: str
    model: str | None = None
    max_steps: int = 16
    review: bool = True


def _runs_dir(workspace: str) -> Path:
    return Path(workspace).resolve() / ".loom" / "runs"


@app.get("/health")
def health():
    llm = LLM(os.environ.get("LOOM_BASE_URL", DEFAULT_BASE_URL), os.environ.get("LOOM_MODEL", DEFAULT_MODEL))
    try:
        models = llm.list_models()
        return {"ok": True, "model": llm.model, "model_available": llm.model in models, "active": _active}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.post("/runs", status_code=202)
def create_run(req: RunRequest):
    if not _lock.acquire(blocking=False):
        raise HTTPException(409, f"a run is already in progress: {list(_active)}")
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    _active[run_id] = req.workspace

    def work():
        try:
            ws = Workspace(Path(req.workspace))
            llm = LLM(os.environ.get("LOOM_BASE_URL", DEFAULT_BASE_URL),
                      req.model or os.environ.get("LOOM_MODEL", DEFAULT_MODEL))
            Loom(llm, ws, build_local_tools(ws), AgentConfig(max_steps=req.max_steps, review=req.review)
                 ).run(req.task, run_id=run_id)
        finally:
            _active.pop(run_id, None)
            _lock.release()

    threading.Thread(target=work, daemon=True).start()
    return {"run_id": run_id}


@app.get("/runs")
def list_runs(workspace: str):
    d = _runs_dir(workspace)
    out = []
    for p in sorted(d.glob("*/state.json"), reverse=True) if d.exists() else []:
        s = json.loads(p.read_text(encoding="utf-8"))
        out.append({k: s.get(k) for k in ("run_id", "task", "status", "started", "seconds")})
    return out


@app.get("/runs/{run_id}")
def get_run(run_id: str, workspace: str):
    p = _runs_dir(workspace) / run_id / "state.json"
    if not p.exists():
        raise HTTPException(404, "run not found")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/events")
def get_events(run_id: str, workspace: str, after: int = 0):
    p = _runs_dir(workspace) / run_id / "events.jsonl"
    if not p.exists():
        raise HTTPException(404, "run not found")
    lines = p.read_text(encoding="utf-8").splitlines()
    return {"next": len(lines), "events": [json.loads(l) for l in lines[after:]]}


@app.get("/files/{path:path}")
def get_file(path: str, workspace: str):
    ws = Workspace(Path(workspace))
    try:
        p = ws.path(path)
    except Exception as e:
        raise HTTPException(400, str(e))
    if not p.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(p)
