"""Retrievers: vector search, GraphRAG local search (entity neighbourhood) and global search (communities)."""
from __future__ import annotations

import re
from functools import lru_cache

import networkx as nx
import numpy as np

from . import lemonade as lm
from . import store


@lru_cache(maxsize=1)
def graph() -> nx.MultiDiGraph:
    return store.load_graph()


def reload() -> None:
    graph.cache_clear()


def vector_search(query: str, k: int = 4) -> list[dict]:
    coll = store.collection(store.COLL_CHUNKS)
    res = coll.query(query_embeddings=lm.embed([query], kind="query"), n_results=k)
    return [
        {"kind": "chunk", "id": i, "source": m["source"], "text": d, "score": round(1 - dist, 3)}
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


STOP = set("the a an and or of to in on for with by from at is are was were who what which whose does do did "
           "that this how why when where team teams their its his her about".split())


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", s.lower()) if t not in STOP and len(t) > 2}


def seed_entities(query: str, top_chunks: list[dict] | None = None, k: int = 2) -> list[str]:
    """Entry points into the graph:
    (a) entities whose name shares a distinctive token with the query (lexical),
    (b) entities extracted from the best-matching vector chunk (vector -> graph bridge),
    (c) the nearest entity-description vectors."""
    g = graph()
    qt = _tokens(query)
    seeds = [n for n, d in g.nodes(data=True) if _tokens(d["name"]) & qt]
    for c in (top_chunks or [])[:1]:
        seeds += [n for n, d in g.nodes(data=True) if c["id"] in d.get("chunks", []) and n not in seeds]
    res = store.collection(store.COLL_ENTITIES).query(query_embeddings=lm.embed([query], kind="query"), n_results=k)
    seeds += [i for i in res["ids"][0] if i not in seeds]
    return seeds


def local_search(query: str, hops: int = 2, max_facts: int = 12) -> tuple[list[dict], dict]:
    """GraphRAG local search: seed entities -> multi-hop neighbourhood -> rerank facts by similarity."""
    g = graph()
    top = vector_search(query, k=3)
    seeds = seed_entities(query, top)
    und = g.to_undirected(as_view=True)
    dist = {s: 0 for s in seeds}
    frontier = set(seeds)
    for h in range(1, hops + 1):
        nxt = {m for n in frontier for m in und.neighbors(n)} - dist.keys()
        for m in nxt:
            dist[m] = h
        frontier = nxt
    sub = g.subgraph(dist)
    cand = list(sub.edges(data=True))
    if not cand:
        return top, {"seeds": [g.nodes[s]["name"] for s in seeds], "nodes": [], "edges": []}
    texts = [f"{g.nodes[u]['name']} {d['relation']} {g.nodes[v]['name']}. {d.get('description', '')}" for u, v, d in cand]
    qv = np.array(lm.embed([query], kind="query")[0])
    ev = np.array(lm.embed(texts))
    sims = ev @ qv / (np.linalg.norm(ev, axis=1) * np.linalg.norm(qv) + 1e-9)
    # rerank: semantic similarity, nudged towards edges close to the seeds
    score = [s - 0.05 * min(dist[u], dist[v]) for s, (u, v, _) in zip(sims, cand)]
    order = sorted(range(len(cand)), key=lambda i: -score[i])[:max_facts]
    facts, edges = [], []
    for i in order:
        u, v, d = cand[i]
        facts.append({"kind": "fact", "source": d.get("chunk", "").split("#")[0] + ".md",
                      "text": f"{g.nodes[u]['name']} -[{d['relation']}]-> {g.nodes[v]['name']}. {d.get('description', '')}".strip()})
        edges.append((g.nodes[u]["name"], d["relation"], g.nodes[v]["name"]))
    path = {"seeds": [g.nodes[s]["name"] for s in seeds], "nodes": [g.nodes[n]["name"] for n in dist], "edges": edges}
    # source passages first (small models read prose better than triples), then graph facts
    return top + facts, path


def global_search(query: str, k: int = 3) -> list[dict]:
    coll = store.collection(store.COLL_COMMUNITIES)
    n = coll.count()
    if not n:
        return []
    res = coll.query(query_embeddings=lm.embed([query], kind="query"), n_results=min(k, n))
    return [{"kind": "community", "source": f"community:{m['title']}", "text": d}
            for d, m in zip(res["documents"][0], res["metadatas"][0])]
