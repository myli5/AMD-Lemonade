---
name: helios-kb
description: Answer questions about Helios Robotics (people, teams, products, customers, suppliers, incidents, roadmap, funding) using the local Agentic GraphRAG knowledge base (LangGraph + knowledge graph + ChromaDB on Lemonade).
metadata: { "openclaw": { "emoji": "🕸️", "os": ["win32"] } }
---

# Helios knowledge base (Agentic GraphRAG)

Use this skill for ANY question about Helios Robotics or its people, teams, products (Sparrow AMR,
Heron Arm, Atlas Control Stack, Falcon), customers, partners, incidents or roadmap.
Never answer these from memory: always query the knowledge base first.

## Ask a question

Use the `exec` tool to run (keep the question in double quotes):

```
"C:\Users\cloud\ln-openclaw-agentic-rag-knowledge-graph\kb.cmd" ask "<the user's question>" --json
```

The command prints JSON with:
- `answer`: grounded answer with citations like [1]
- `route`: retrieval strategy the agent chose (vector | local | global | hybrid)
- `grounded`: whether the answer passed the hallucination check
- `sources`: documents used
- `graph_path`: knowledge-graph edges traversed `[source, relation, target]`

Reply to the user with the `answer`, then one line naming the route and the sources.
If `grounded` is false, tell the user the answer could not be fully verified.

`helios-kb` is a skill, not a tool: do not call it by name. Run the command above with `exec`.
If the command fails, report the error to the user. NEVER invent or simulate an answer.

## Inspect the knowledge graph

```
"C:\Users\cloud\ln-openclaw-agentic-rag-knowledge-graph\kb.cmd" graph
```

Lists the entity count, relationship count and community summaries.

