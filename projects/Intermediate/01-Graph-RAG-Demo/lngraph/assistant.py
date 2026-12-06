"""Knowledge-graph assistant: GraphRAG retrieval (local / global / cypher) + answer generation via Lemonade."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterator

from .llm import Lemonade
from .store import GraphStore

log = logging.getLogger(__name__)

ANSWER_SYSTEM = """You are a knowledge graph assistant. Answer the user's question using ONLY the CONTEXT,
which was retrieved from a Neo4j knowledge graph (entities, relationships, community reports and source excerpts).
- Be concise and factual. Use bullet points for lists.
- Cite source excerpts like [S1], community reports like [C1], or [Q] for Cypher query results.
- Never add facts that are not in the CONTEXT.
- If the context does not contain the answer, say you don't know based on the knowledge graph."""

CYPHER_SYSTEM = """You translate questions into a single read-only Neo4j Cypher query.
SCHEMA:
{schema}
Rules:
- Return ONLY the Cypher query, no explanation, no code fences.
- Match entity names case-insensitively: WHERE toLower(e.name) CONTAINS 'marie curie'
- Relationship types are stored in the `type` property of RELATED, e.g. (a)-[r:RELATED]->(b) WHERE r.type = 'WORKS_AT'
- Never use CREATE, MERGE, SET, DELETE, REMOVE, DROP or CALL dbms.
- Always end with LIMIT 50 or less.
Examples:
Q: Who did Marie Curie work with?
MATCH (a:Entity)-[r:RELATED]-(b:Entity) WHERE toLower(a.name) CONTAINS 'marie curie' RETURN a.name, r.type, b.name, b.type LIMIT 25
Q: How many people are in the graph?
MATCH (e:Entity {type:'Person'}) RETURN count(e) AS people"""

GLOBAL_HINTS = re.compile(
    r"\b(overall|overview|main (themes?|topics?|ideas?)|summar(y|ize|ise)|key (themes?|topics?|points?)|"
    r"what is (this|the) (corpus|dataset|collection) about|big picture|high[- ]level|trends?)\b", re.I
)
WRITE_CLAUSES = re.compile(r"\b(CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b|CALL\s+(dbms|apoc)", re.I)


@dataclass
class Retrieval:
    mode: str
    context: str
    sources: list[dict] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    graph: dict = field(default_factory=lambda: {"nodes": [], "edges": []})
    cypher: str | None = None
    rows: list[dict] | None = None


class Assistant:
    def __init__(self, store: GraphStore, llm: Lemonade):
        self.store, self.llm = store, llm

    # ------------------------------------------------------------ routing
    def route(self, question: str, mode: str = "auto") -> str:
        if mode in {"local", "global", "cypher"}:
            return mode
        return "global" if GLOBAL_HINTS.search(question) else "local"

    def retrieve(self, question: str, mode: str = "auto") -> Retrieval:
        mode = self.route(question, mode)
        if mode == "global":
            r = self.global_search(question)
            if r.sources:
                return r
            mode = "local"  # no communities built yet
        if mode == "cypher":
            try:
                return self.cypher_search(question)
            except Exception as e:
                log.warning("cypher mode failed (%s); falling back to local search", e)
        return self.local_search(question)

    # ------------------------------------------------------------ local search
    def local_search(self, question: str, k_entities: int = 8, k_chunks: int = 6) -> Retrieval:
        qv = self.llm.embed_one(question, kind="query")
        seeds: dict[str, dict] = {}
        for e in self.store.vector_search("entity_embedding", qv, k_entities):
            if e["score"] >= 0.55:
                seeds[e["key"]] = e
        for e in self.store.fulltext_entities(question, 5):  # exact-name hits the embedding may miss
            seeds.setdefault(e["key"], e)
        keys = list(seeds)

        rels = self.store.neighborhood(keys, 40) if keys else []
        candidates = {c["id"]: c for c in self.store.vector_search("chunk_embedding", qv, 8)}
        for c in self.store.chunks_for_entities(keys, 8) if keys else []:
            candidates.setdefault(c["id"], c)
        cand = list(candidates.values())
        ranked = self.llm.rerank(question, [c["text"] for c in cand], top_n=k_chunks)
        chunks = [cand[i] | {"score": s} for i, s in ranked]
        comms = self.store.communities_for_entities(keys, 2) if keys else []

        parts = []
        if seeds:
            parts.append("ENTITIES:\n" + "\n".join(
                f"- {e['name']} [{e.get('type')}]: {(e.get('description') or '')[:300]}" for e in seeds.values()))
        if rels:
            parts.append("RELATIONSHIPS:\n" + "\n".join(
                f"- {r['source']} -[{r['type']}]-> {r['target']}" + (f": {r['description'][:200]}" if r['description'] else "")
                for r in rels))
        for i, c in enumerate(comms, 1):
            parts.append(f"[C{i}] COMMUNITY REPORT - {c['title']}:\n{c['summary']}")
        sources = []
        for i, c in enumerate(chunks, 1):
            parts.append(f"[S{i}] (from {c['doc']}):\n{c['text']}")
            sources.append({"id": f"S{i}", "doc": c["doc"], "text": c["text"], "score": round(c["score"], 3)})
        sources += [{"id": f"C{i}", "doc": "community report", "text": f"{c['title']}: {c['summary']}"} for i, c in enumerate(comms, 1)]

        return Retrieval("local", "\n\n".join(parts), sources, list(seeds.values()), _graph_from_rels(rels))

    # ------------------------------------------------------------ global search
    def global_search(self, question: str, k: int = 8) -> Retrieval:
        qv = self.llm.embed_one(question, kind="query")
        comms = self.store.vector_search("community_embedding", qv, k)
        if not comms:
            return Retrieval("global", "")
        parts, sources = [], []
        for i, c in enumerate(comms, 1):
            findings = "\n".join(f"  * {f}" for f in (c.get("findings") or []))
            parts.append(f"[C{i}] {c['title']}\n{c['summary']}\n{findings}")
            sources.append({"id": f"C{i}", "doc": "community report", "text": f"{c['title']}: {c['summary']}",
                            "score": round(c["score"], 3)})
        return Retrieval("global", "COMMUNITY REPORTS:\n\n" + "\n\n".join(parts), sources)

    # ------------------------------------------------------------ text2cypher
    def cypher_search(self, question: str) -> Retrieval:
        system = CYPHER_SYSTEM.replace("{schema}", self.store.schema_text())  # template contains Cypher braces
        messages = [{"role": "system", "content": system}, {"role": "user", "content": f"Q: {question}"}]
        last_err: Exception | str | None = None
        for attempt in range(3):
            query = repair_cypher(_clean_cypher(self.llm.chat(messages, max_tokens=300, temperature=0.0)))
            if WRITE_CLAUSES.search(query):
                raise ValueError(f"refusing non read-only query: {query}")
            try:
                rows = self.store.run_read_only(query)[:50]
            except Exception as e:
                last_err = e
                feedback = f"That query failed: {str(e)[:300]}\nReturn a corrected query only."
            else:
                if rows:
                    ctx = f"CYPHER QUERY:\n{query}\n\nRESULTS ({len(rows)} rows):\n" + "\n".join(str(r) for r in rows)
                    return Retrieval("cypher", ctx, [{"id": "Q", "doc": "cypher query", "text": query}], cypher=query, rows=rows)
                last_err = "no rows"
                feedback = ("That query returned no rows. Match names loosely with toLower(x.name) CONTAINS '...' "
                            "and relation types with r.type CONTAINS '...'. Return a corrected query only.")
            messages += [{"role": "assistant", "content": query}, {"role": "user", "content": feedback}]
        # an empty result is far more often a bad query than a true "no", so let retrieve() fall back to local search
        raise RuntimeError(f"cypher generation failed: {last_err}")

    # ------------------------------------------------------------ answer
    def _messages(self, question: str, r: Retrieval, history: list[dict] | None) -> list[dict]:
        msgs = [{"role": "system", "content": ANSWER_SYSTEM}]
        for h in (history or [])[-6:]:
            if h.get("role") in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": h["role"], "content": str(h["content"])[:2000]})
        ctx = r.context or "(no relevant context found in the knowledge graph)"
        msgs.append({"role": "user", "content": f"CONTEXT:\n{ctx[:14000]}\n\nQUESTION: {question}"})
        return msgs

    def answer_stream(self, question: str, mode: str = "auto", history: list[dict] | None = None) -> tuple[Retrieval, Iterator[str]]:
        r = self.retrieve(question, mode)
        return r, self.llm.chat_stream(self._messages(question, r, history), max_tokens=1024)

    def answer(self, question: str, mode: str = "auto", history: list[dict] | None = None) -> tuple[Retrieval, str]:
        r, stream = self.answer_stream(question, mode, history)
        return r, "".join(stream)


def _clean_cypher(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"```(?:cypher)?\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        text = m.group(1)
    lines = [l for l in text.strip().splitlines() if not l.strip().lower().startswith(("q:", "cypher:"))]
    return "\n".join(lines).strip().rstrip(";")


SCHEMA_RELS = {"RELATED", "MENTIONS", "PART_OF", "NEXT", "IN_COMMUNITY"}
SCHEMA_LABELS = {"Entity", "Chunk", "Document", "Community"}


def repair_cypher(query: str) -> str:
    """Rewrites the most common small-model mistake for this property-typed schema:
    -[:WORKED_AT]->  =>  -[:RELATED {type:'WORKED_AT'}]->      (n:Person {...})  =>  (n:Entity {type:'Person', ...})"""

    def rel(m: re.Match) -> str:
        var, typ, rest = m.group(1), m.group(2), m.group(3) or ""
        if typ in SCHEMA_RELS or "*" in rest:
            return m.group(0)
        props = rest.strip()
        inner = f"type:'{typ}'" + (", " + props[1:-1].strip() if props.startswith("{") and props[1:-1].strip() else "")
        return f"[{var}:RELATED {{{inner}}}]"

    def node(m: re.Match) -> str:
        var, label, props = m.group(1), m.group(2), (m.group(3) or "").strip()
        if label in SCHEMA_LABELS:
            return m.group(0)
        inner = f"type:'{label}'" + (", " + props[1:-1].strip() if props[1:-1].strip() else "")
        return f"({var}:Entity {{{inner}}})"

    query = re.sub(r"\[(\w*):([A-Za-z_]+)(\s*\{[^}]*\})?\]", rel, query)
    return re.sub(r"\((\w*):([A-Za-z_]+)(\s*\{[^}]*\})?\)", node, query)


def _graph_from_rels(rels: list[dict]) -> dict:
    nodes, edges = {}, []
    for r in rels:
        nodes.setdefault(r["source_key"], {"id": r["source_key"], "label": r["source"], "type": r["source_type"]})
        nodes.setdefault(r["target_key"], {"id": r["target_key"], "label": r["target"], "type": r["target_type"]})
        edges.append({"from": r["source_key"], "to": r["target_key"], "label": r["type"], "description": r["description"]})
    return {"nodes": list(nodes.values()), "edges": edges}
