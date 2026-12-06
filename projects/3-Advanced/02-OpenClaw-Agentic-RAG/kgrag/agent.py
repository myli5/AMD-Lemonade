"""Agentic RAG with LangGraph: route -> retrieve -> grade -> (rewrite & retry) -> generate -> verify."""
from __future__ import annotations

import operator
import time
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from . import lemonade as lm
from . import retrievers as R

ROUTES = ("vector", "local", "global", "hybrid")
MAX_RETRIES = 2


class State(TypedDict, total=False):
    question: str
    query: str
    route: str
    context: list[dict]
    graph_path: dict
    attempts: int
    answer: str
    grounded: bool
    regenerated: bool
    trace: Annotated[list[dict], operator.add]


def _step(node: str, **info) -> dict:
    return {"trace": [{"node": node, "t": round(time.time(), 2), **info}]}


# ---------------------------------------------------------------- nodes
def route(state: State) -> dict:
    q = state["question"]
    out = lm.ask_json(
        f"Question: {q}\n\nPick the best retrieval strategy:\n"
        "- vector: a single specific fact likely stated in one passage\n"
        "- local: about specific named entities and how they connect (multi-hop: who/what is linked to X)\n"
        "- global: broad themes or summaries across the whole knowledge base\n"
        "- hybrid: needs both passages and entity relationships\n"
        'Return ONLY JSON: {"route":"vector|local|global|hybrid","reason":"short reason"}',
        max_tokens=200,
    ) or {}
    r = out.get("route", "hybrid")
    r = r if r in ROUTES else "hybrid"
    return {"route": r, "query": q, "attempts": 0, **_step("router", route=r, reason=out.get("reason", ""))}


def retrieve(state: State) -> dict:
    q, r = state["query"], state["route"]
    ctx, path = [], {}
    if r in ("vector", "hybrid"):
        ctx += R.vector_search(q)
    if r in ("local", "hybrid"):
        facts, path = R.local_search(q)
        ctx += facts
    if r == "global":
        ctx += R.global_search(q)
    # de-duplicate chunks pulled in by several retrievers
    seen, uniq = set(), []
    for c in ctx:
        key = (c["kind"], c["text"][:80])
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    counts = {k: sum(c["kind"] == k for c in uniq) for k in ("chunk", "fact", "community")}
    return {"context": uniq, "graph_path": path,
            **_step("retrieve", route=r, query=q, **counts, seeds=path.get("seeds", []))}


def _ctx_text(ctx: list[dict], limit: int = 6000) -> str:
    out, n = [], 0
    for i, c in enumerate(ctx, 1):
        line = f"[{i}] ({c['kind']} | {c['source']}) {c['text']}"
        n += len(line)
        if n > limit:
            break
        out.append(line)
    return "\n".join(out)


def grade(state: State) -> dict:
    out = lm.ask_json(
        f"Question: {state['question']}\n\nRetrieved context:\n{_ctx_text(state['context'], 4000)}\n\n"
        "Does the context contain enough information to answer the question? "
        'Return ONLY JSON: {"sufficient": true|false, "missing": "what is missing, if anything"}',
        max_tokens=200,
    ) or {}
    ok = bool(out.get("sufficient", True))
    return {"grounded": ok, **_step("grade", sufficient=ok, missing=out.get("missing", ""))}


def after_grade(state: State) -> str:
    if state.get("grounded") or state.get("attempts", 0) >= MAX_RETRIES:
        return "generate"
    return "rewrite"


def rewrite(state: State) -> dict:
    new_q = lm.ask(
        f"Original question: {state['question']}\nPrevious search query: {state['query']}\n"
        "The search did not find enough information. Write ONE better search query that names the key "
        "entities and relationships explicitly. Return only the query.",
        max_tokens=80,
    ).strip().strip('"')
    # widen the search strategy on retry
    nxt = {"vector": "hybrid", "local": "hybrid", "global": "hybrid", "hybrid": "hybrid"}[state["route"]]
    return {"query": new_q or state["question"], "route": nxt, "attempts": state.get("attempts", 0) + 1,
            **_step("rewrite", query=new_q, route=nxt)}


def generate(state: State) -> dict:
    strict = state.get("regenerated", False)
    ans = lm.ask(
        f"Context:\n{_ctx_text(state['context'])}\n\nQuestion: {state['question']}\n\n"
        "Answer using ONLY the context. Be concise (2-5 sentences). Cite sources inline like [1], [3]. "
        "Follow multi-hop chains through the graph facts when needed."
        + (" Do not include any claim that is not explicitly supported by the context." if strict else ""),
        system="You are a precise knowledge-base assistant for Helios Robotics.",
        max_tokens=600,
    )
    return {"answer": ans, **_step("generate", strict=strict, chars=len(ans))}


def verify(state: State) -> dict:
    out = lm.ask_json(
        f"Context:\n{_ctx_text(state['context'], 4000)}\n\nAnswer: {state['answer']}\n\n"
        "Is every claim in the answer supported by the context? "
        'Return ONLY JSON: {"grounded": true|false, "unsupported": "unsupported claim, if any"}',
        max_tokens=200,
    ) or {}
    ok = bool(out.get("grounded", True))
    return {"grounded": ok, **_step("verify", grounded=ok, unsupported=out.get("unsupported", ""))}


def after_verify(state: State) -> str:
    if state.get("grounded") or state.get("regenerated"):
        return END
    return "regenerate"


def mark_regenerate(state: State) -> dict:
    return {"regenerated": True, **_step("regenerate")}


# ---------------------------------------------------------------- graph
def build_agent():
    sg = StateGraph(State)
    sg.add_node("router", route)
    sg.add_node("retrieve", retrieve)
    sg.add_node("grade", grade)
    sg.add_node("rewrite", rewrite)
    sg.add_node("generate", generate)
    sg.add_node("verify", verify)
    sg.add_node("regenerate", mark_regenerate)
    sg.add_edge(START, "router")
    sg.add_edge("router", "retrieve")
    sg.add_edge("retrieve", "grade")
    sg.add_conditional_edges("grade", after_grade, {"generate": "generate", "rewrite": "rewrite"})
    sg.add_edge("rewrite", "retrieve")
    sg.add_edge("generate", "verify")
    sg.add_conditional_edges("verify", after_verify, {END: END, "regenerate": "regenerate"})
    sg.add_edge("regenerate", "generate")
    return sg.compile()


_AGENT = None


def run(question: str, on_step: Callable[[dict], None] | None = None) -> State:
    global _AGENT
    _AGENT = _AGENT or build_agent()
    final: State = {"question": question, "trace": []}
    for update in _AGENT.stream({"question": question, "trace": []}, stream_mode="updates"):
        for _node, delta in update.items():
            if not delta:
                continue
            for k, v in delta.items():
                final[k] = final.get(k, []) + v if k == "trace" else v
            if on_step:
                for t in delta.get("trace", []):
                    on_step(t)
    return final
