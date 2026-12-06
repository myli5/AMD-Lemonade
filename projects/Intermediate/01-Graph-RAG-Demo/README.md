# 🍋 Lemonade GraphRAG: a local knowledge graph assistant

GraphRAG that runs entirely on your machine:

| Piece | Role |
|---|---|
| **[Lemonade Server](https://lemonade-server.ai)** | Local LLMs through an OpenAI-compatible API: chat (extraction, reports, answers), embeddings, reranking |
| **Neo4j** | Stores the knowledge graph *and* the vector indexes (chunks, entities, communities) |
| **GraphRAG** | Entity/relation extraction → graph → Louvain communities → community reports → local + global search |

```
documents ─► chunks ─► Lemonade embeddings ───────────────────────────► (:Chunk) + vector index
                  └──► Lemonade LLM (JSON-schema grammar) ─► entities/relations ─► (:Entity)-[:RELATED]->(:Entity)
                                                                    └─► Louvain communities ─► LLM reports ─► (:Community)

question ─► route ─┬─ local : vector + full-text seed entities ─► graph neighbourhood ─► rerank source chunks
                   ├─ global: community reports most similar to the question
                   └─ cypher: LLM writes Cypher ─► executed in a READ-only transaction
                              └──► grounded, cited answer streamed from Lemonade
```

## Quick start (Windows)

```powershell
# 1. Lemonade Server running with a chat + embedding model (reranker optional)
#    defaults: Bonsai-8B-gguf, nomic-embed-text-v1-GGUF, jina-reranker-v1-tiny-en-GGUF on http://localhost:13305

# 2. Neo4j: portable install (Neo4j Community 5.26 LTS + JDK 21 into .\.neo4j, no admin or Docker)
powershell -ExecutionPolicy Bypass -File scripts\setup_neo4j.ps1
powershell -ExecutionPolicy Bypass -File scripts\start_neo4j.ps1     # keep running; browser at http://localhost:7474
#    (or use Neo4j Desktop / Docker / Aura: just set NEO4J_* in .env)

# 3. Python
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env        # adjust models / URLs if needed

# 4. Build the graph from the sample corpus and chat
.\.venv\Scripts\python cli.py ingest data/sample
.\.venv\Scripts\python cli.py communities
.\.venv\Scripts\python cli.py serve            # http://127.0.0.1:8080
```

## Starting again after a reboot

Double-click **`Start-GraphRAG.cmd`**. It starts Lemonade, Neo4j and the web front end in order, skips any that are
already running, waits for each one, and opens http://127.0.0.1:8080. Neo4j and the web server each run in their own
minimized window. To stop them: `powershell -ExecutionPolicy Bypass -File scripts\stop_all.ps1` (add `-KeepNeo4j`
to stop only the web front end). The graph is stored on disk, so stopping loses nothing.

## Demo kit

`examples/` reproduces the headline results with sample files: ingestion stats, answer quality and latency,
and the web API (background upload, file-type rejection, streamed chat). See [examples/DEMO.md](examples/DEMO.md).

```powershell
.\.venv\Scripts\python examples\demo_ingest.py --reset   # wipes Neo4j, ingests data/sample
.\.venv\Scripts\python examples\demo_ask.py
.\.venv\Scripts\python examples\demo_api.py              # needs `cli.py serve` running
```

## Web UI

* **Chat**: streamed answers with `[S1]` / `[C1]` citations and expandable sources. Modes: Auto, Local, Global, Cypher.
* **Graph**: interactive graph (vis-network). The subgraph used for each answer is shown automatically. Click a node for its description, source excerpts and communities. Double-click to focus on it.
* **Ingest**: drag and drop `.txt .md .pdf .html .csv .json` or paste text. Runs as a background job with progress, then *Build communities*.
* **Overview**: counts, entity types, documents, models.

## CLI

```
python cli.py init                          # constraints + vector/full-text indexes
python cli.py ingest <file-or-folder>...    # --force to re-ingest
python cli.py communities                   # (re)build communities + reports
python cli.py ask "How did Rutherford influence Bohr?" --mode local --show-context
python cli.py chat                          # REPL; prefix /local /global /cypher
python cli.py stats
python cli.py reset --yes                   # wipe the database
python cli.py serve --port 8080
```

## Graph model

```
(:Document {id, name})<-[:PART_OF]-(:Chunk {id, index, text, embedding})-[:NEXT]->(:Chunk)
(:Chunk)-[:MENTIONS]->(:Entity {key, name, type, description, mentions, embedding})
(:Entity)-[:RELATED {type, description, weight, chunks}]->(:Entity)
(:Entity)-[:IN_COMMUNITY]->(:Community {id, title, summary, findings, rank, embedding})
```
Entities are merged across chunks and documents by normalized name (`key`). Descriptions accumulate, and relationship `weight` grows each time a fact is restated.

Try in Neo4j Browser:
```cypher
MATCH p=(e:Entity {key:'marie curie'})-[:RELATED*1..2]-() RETURN p LIMIT 80
```

## Project layout

```
lngraph/config.py       settings from .env
lngraph/llm.py          Lemonade client: chat / stream / JSON-schema output / embeddings / rerank
lngraph/store.py        Neo4j schema, MERGE writes, vector + full-text search, graph queries
lngraph/ingest.py       read → chunk → extract (schema-constrained) → write → embed entities
lngraph/communities.py  Louvain (networkx) communities + LLM community reports
lngraph/assistant.py    routing, local / global / text2cypher retrieval, answer generation
app.py                  FastAPI: REST + NDJSON streaming chat + background jobs
static/index.html       single-file web UI
cli.py                  command line
```

## Notes & tuning

* **Model choice matters most.** Extraction uses `response_format: json_schema`, which Lemonade/llama.cpp turns into a grammar, so even a 1-bit 8B model always returns well-formed output. Fact *quality* still scales with the model: switch `CHAT_MODEL` to a larger Lemonade model (e.g. a Qwen3 / Llama 3.x 8B+ GGUF, or a Hybrid/NPU model) for better graphs.
* Embedding prefixes (`search_document:` / `search_query:`) suit nomic-embed. Clear them in `.env` for other embedding models. If you change embedding models, run `reset --yes` and re-ingest, because vector index dimensions are fixed.
* `EXTRACT_WORKERS` sends parallel extraction requests. Raise it only if your Lemonade backend runs multiple slots.
* Cypher mode runs generated queries in a read-only transaction, so Neo4j rejects any write. Small models often write invalid Cypher, and the assistant then falls back to local search.
* Without a reranker model, retrieval order is kept (logged as a warning).
