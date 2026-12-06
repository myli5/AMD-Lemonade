"""GraphRAG community detection (Louvain) + LLM-written community reports for global search."""
from __future__ import annotations

import logging
from typing import Callable

import networkx as nx

from .config import settings
from .llm import Lemonade
from .store import GraphStore

log = logging.getLogger(__name__)

REPORT_SYSTEM = """You write concise analytical reports about a cluster of related entities in a knowledge graph.
Using ONLY the entities and relationships given, write:
title: short descriptive title (max 8 words)
summary: 3-5 sentence overview of what connects these entities and why they matter
findings: 3-5 key facts, one sentence each"""

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "findings": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
    },
    "required": ["title", "summary", "findings"],
}


def build_communities(store: GraphStore, llm: Lemonade, progress: Callable[[str, float], None] | None = None,
                      resolution: float = 1.0) -> int:
    progress = progress or (lambda m, f: log.info(m))
    nodes, edges = store.entity_graph()
    g = nx.Graph()
    for n in nodes:
        g.add_node(n["key"], mentions=n["mentions"] or 1)
    for e in edges:
        w = float(e["weight"] or 1)
        if g.has_edge(e["source"], e["target"]):
            g[e["source"]][e["target"]]["weight"] += w
        else:
            g.add_edge(e["source"], e["target"], weight=w)

    g.remove_nodes_from([n for n in list(g.nodes) if g.degree(n) == 0])
    if g.number_of_nodes() == 0:
        progress("No relationships yet - ingest documents first.", 1.0)
        return 0

    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=42)
    comms = [sorted(c) for c in comms if len(c) >= 2]
    # rank: total mentions of members (bigger, more central communities first)
    ranked = sorted(comms, key=lambda c: -sum(g.nodes[k]["mentions"] for k in c))[: settings.max_communities]

    store.clear_communities()
    for i, keys in enumerate(ranked):
        material = store.community_material(keys)
        ent_txt = "\n".join(f"- {e['name']} [{e['type']}]: {e['description']}" for e in material["entities"])
        rel_txt = "\n".join(f"- {r['source']} -[{r['type']}]-> {r['target']}: {r['description']}" for r in material["relations"])
        report = llm.chat_json(
            [{"role": "system", "content": REPORT_SYSTEM},
             {"role": "user", "content": f"ENTITIES:\n{ent_txt}\n\nRELATIONSHIPS:\n{rel_txt}"}],
            schema=REPORT_SCHEMA, max_tokens=800, temperature=0.1,
        )
        if not report.get("summary"):
            names = ", ".join(e["name"] for e in material["entities"][:6])
            report = {"title": f"Cluster: {names[:60]}", "summary": f"Entities: {names}.", "findings": []}
        text = f"{report.get('title','')}\n{report.get('summary','')}\n" + "\n".join(map(str, report.get("findings", [])))
        rank = float(sum(g.nodes[k]["mentions"] for k in keys))
        store.save_community(f"c{i}", keys, report, llm.embed_one(text, kind="document"), rank)
        progress(f"Community {i + 1}/{len(ranked)}: {report.get('title')}", (i + 1) / len(ranked))
    return len(ranked)
