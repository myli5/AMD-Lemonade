"""Indexing pipeline: documents -> chunks -> vectors + GraphRAG knowledge graph.

GraphRAG-style steps (after Microsoft's GraphRAG paper, implemented locally):
  1. chunk documents and embed them into ChromaDB (vector RAG)
  2. LLM extracts entities + relationships from every chunk
  3. merge them into one NetworkX knowledge graph (provenance kept on every edge)
  4. detect communities (Louvain) and have the LLM write a report per community
  5. embed entity descriptions and community reports for graph retrieval
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

import networkx as nx

from . import lemonade as lm
from . import store

EXTRACT_SYSTEM = (
    "You extract a knowledge graph from text. Return ONLY JSON with this shape:\n"
    '{"entities":[{"name":"...","type":"PERSON|ORGANIZATION|PRODUCT|TECHNOLOGY|PROJECT|EVENT|LOCATION",'
    '"description":"one sentence"}],'
    '"relations":[{"source":"entity name","target":"entity name","relation":"short verb phrase",'
    '"description":"one sentence"}]}\n'
    "Use full canonical names (e.g. 'Maya Chen', not 'Maya' or 'Dr. Maya Chen'). Include named events and "
    "incidents (e.g. 'Incident HX-17'), teams (e.g. 'Perception team'), products, and funding rounds. "
    "Only use facts stated in the text."
)

COMMUNITY_SYSTEM = (
    "You write a short report about a cluster of related entities in a knowledge graph. "
    'Return ONLY JSON: {"title":"3-6 word title","summary":"3-5 sentences covering the key facts and how the entities relate"}'
)


def chunk_text(text: str, max_chars: int = 700) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > max_chars:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n\n{p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def _key(name: str) -> str:
    k = re.sub(r"\s+", " ", name).strip().lower()
    k = re.sub(r"^(dr|mr|ms|mrs|prof)\.?\s+", "", k)       # titles
    k = re.sub(r"^the\s+", "", k)
    if len(k) > 4 and k.endswith("s") and not k.endswith("ss") and " " in k:  # simple plural: "sparrow amrs"
        k = k[:-1]
    return k


def resolve_aliases(g: nx.MultiDiGraph, log: Callable[[str], None]) -> nx.MultiDiGraph:
    """Entity resolution: merge a node into a longer node whose name starts with it
    ("atlas" -> "atlas control stack", "helios" -> "helios robotics")."""
    keys = sorted(g.nodes, key=len)
    mapping = {}
    for short in keys:
        longer = [k for k in g.nodes if k != short and k.startswith(short + " ")]
        same_type = [k for k in longer if g.nodes[k]["type"] == g.nodes[short]["type"]]
        longer = longer if len(longer) == 1 else same_type
        if len(longer) == 1:  # unambiguous only
            mapping[short] = longer[0]
    for short, long_ in mapping.items():
        while long_ in mapping:
            long_ = mapping[long_]
        a, b = g.nodes[short], g.nodes[long_]
        b["descriptions"] += [d for d in a["descriptions"] if d not in b["descriptions"]]
        b["chunks"] += [c for c in a["chunks"] if c not in b["chunks"]]
        if b["type"] == "ENTITY":
            b["type"] = a["type"]
        g = _merge(g, short, long_)
        log(f"      merged alias '{a['name']}' -> '{b['name']}'")
    g.remove_edges_from([(u, v, k) for u, v, k in g.edges(keys=True) if u == v])
    return g


def _merge(g: nx.MultiDiGraph, src: str, dst: str) -> nx.MultiDiGraph:
    for u, _, d in list(g.in_edges(src, data=True)):
        g.add_edge(u, dst, **d)
    for _, v, d in list(g.out_edges(src, data=True)):
        g.add_edge(dst, v, **d)
    g.remove_node(src)
    return g


def build_index(docs_dir: Path, log: Callable[[str], None] = print) -> dict:
    files = sorted(Path(docs_dir).glob("*.md")) + sorted(Path(docs_dir).glob("*.txt"))
    chunks: list[dict] = []
    for f in files:
        for i, c in enumerate(chunk_text(f.read_text(encoding="utf-8"))):
            chunks.append({"id": f"{f.stem}#{i}", "source": f.name, "text": c})
    log(f"[1/5] {len(files)} documents -> {len(chunks)} chunks")

    # 1. vector store of chunks
    coll = store.collection(store.COLL_CHUNKS, reset=True)
    coll.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"]} for c in chunks],
        embeddings=lm.embed([c["text"] for c in chunks]),
    )
    log(f"[2/5] embedded {len(chunks)} chunks into ChromaDB ({lm.EMBED_MODEL})")

    # 2-3. entity / relation extraction -> graph
    g = nx.MultiDiGraph()
    for n, c in enumerate(chunks, 1):
        data = lm.ask_json(f"Text:\n{c['text']}", system=EXTRACT_SYSTEM, max_tokens=2000) or {}
        ents, rels = data.get("entities", []) or [], data.get("relations", []) or []
        for e in ents:
            if not isinstance(e, dict) or not e.get("name"):
                continue
            k = _key(e["name"])
            if k not in g:
                g.add_node(k, name=e["name"].strip(), type=e.get("type", "ENTITY"), descriptions=[], chunks=[])
            node = g.nodes[k]
            if e.get("description") and e["description"] not in node["descriptions"]:
                node["descriptions"].append(e["description"])
            if c["id"] not in node["chunks"]:
                node["chunks"].append(c["id"])
        for r in rels:
            if not isinstance(r, dict) or not r.get("source") or not r.get("target"):
                continue
            s, t = _key(r["source"]), _key(r["target"])
            for k, raw in ((s, r["source"]), (t, r["target"])):
                if k not in g:
                    g.add_node(k, name=raw.strip(), type="ENTITY", descriptions=[], chunks=[c["id"]])
            g.add_edge(s, t, relation=r.get("relation", "related to"),
                       description=r.get("description", ""), chunk=c["id"])
        log(f"      chunk {n}/{len(chunks)} {c['id']}: {len(ents)} entities, {len(rels)} relations")
    g = resolve_aliases(g, log)
    log(f"[3/5] knowledge graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")

    # 4. communities + LLM community reports
    und = nx.Graph(g)
    comms = nx.community.louvain_communities(und, seed=42) if und.number_of_edges() else []
    reports = []
    for cid, members in enumerate(sorted(comms, key=len, reverse=True)):
        if len(members) < 2:
            continue
        for m in members:
            g.nodes[m]["community"] = cid
        facts = [
            f"{g.nodes[u]['name']} --{d['relation']}--> {g.nodes[v]['name']}: {d.get('description', '')}"
            for u, v, d in g.subgraph(members).edges(data=True)
        ]
        ent_lines = [f"{g.nodes[m]['name']} ({g.nodes[m]['type']}): {' '.join(g.nodes[m]['descriptions'])[:200]}"
                     for m in members]
        rep = lm.ask_json("Entities:\n" + "\n".join(ent_lines) + "\n\nRelationships:\n" + "\n".join(facts[:40]),
                          system=COMMUNITY_SYSTEM, max_tokens=600) or {}
        reports.append({"id": cid, "title": rep.get("title", f"Community {cid}"),
                        "summary": rep.get("summary", "; ".join(facts[:8])),
                        "members": sorted(g.nodes[m]["name"] for m in members)})
        log(f"      community {cid}: {reports[-1]['title']} ({len(members)} entities)")
    log(f"[4/5] {len(reports)} communities summarised")

    # 5. embed entities and community reports
    ent_coll = store.collection(store.COLL_ENTITIES, reset=True)
    keys = list(g.nodes)
    ent_docs = [f"{g.nodes[k]['name']}: {' '.join(g.nodes[k]['descriptions'])}" for k in keys]
    ent_coll.add(ids=keys, documents=ent_docs, embeddings=lm.embed(ent_docs),
                 metadatas=[{"name": g.nodes[k]["name"], "type": g.nodes[k]["type"]} for k in keys])
    com_coll = store.collection(store.COLL_COMMUNITIES, reset=True)
    if reports:
        docs = [f"{r['title']}. {r['summary']}" for r in reports]
        com_coll.add(ids=[str(r["id"]) for r in reports], documents=docs, embeddings=lm.embed(docs),
                     metadatas=[{"title": r["title"]} for r in reports])
    store.save_graph(g)
    store.save_communities(reports)
    log(f"[5/5] saved graph + {len(keys)} entity vectors + {len(reports)} community vectors to {store.STORE_DIR}")
    return {"documents": len(files), "chunks": len(chunks), "nodes": g.number_of_nodes(),
            "edges": g.number_of_edges(), "communities": len(reports)}
