"""HTTP API so OpenClaw (or anything else) can call the agent: POST /ask {"question": "..."}."""
from fastapi import FastAPI
from pydantic import BaseModel

from . import store
from .agent import run

app = FastAPI(title="Agentic GraphRAG")


class Ask(BaseModel):
    question: str


@app.post("/ask")
def ask(body: Ask):
    res = run(body.question)
    return {"answer": res.get("answer"), "route": res.get("route"), "grounded": res.get("grounded"),
            "sources": sorted({c["source"] for c in res.get("context", [])}),
            "graph_path": res.get("graph_path", {}).get("edges", [])[:12], "trace": res.get("trace")}


@app.get("/graph")
def graph():
    g = store.load_graph()
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "communities": store.load_communities()}


@app.get("/health")
def health():
    return {"ok": True}
