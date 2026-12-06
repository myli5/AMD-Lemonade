# Agentic RAG + Knowledge Graph — OpenClaw · Lemonade · LangGraph · GraphRAG · ChromaDB

A fully local knowledge assistant. Every model call is served by **Lemonade Server**:
Qwen3-4B for chat and tool use, nomic-embed for vectors, and Kokoro for the demo narration.

**Demo video:** `demo/agentic_graphrag_demo.mp4`, 2:25 at 1080p with narration. It was rendered from real captured runs in `demo/runs/`.

```
OpenClaw (agent, model = lemonade/Qwen3-4B-GGUF)
   └─ skill "helios-kb" ─ exec ─► kb.cmd ask "..." --json
                                     └─ LangGraph agent
                                          router ─► retrieve ─► grade ─┬─► generate ─► verify ─► END
                                             ▲                         │        ▲          │
                                             └──── rewrite (≤2) ◄──────┘        └─ regenerate (once)
                                     retrieve = ChromaDB vectors | GraphRAG local | GraphRAG global | hybrid
```

| Piece | Where | Role |
|---|---|---|
| Lemonade | `kgrag/lemonade.py` | OpenAI-compatible local LLM, embeddings and TTS at `http://localhost:13305/api/v1` |
| GraphRAG indexing | `kgrag/indexer.py` | chunk → embed → LLM entity/relation extraction → alias merge → Louvain communities → LLM community reports |
| Vector DB | `kgrag/store.py` | ChromaDB collections: `chunks`, `entities`, `communities` |
| Retrieval | `kgrag/retrievers.py` | vector search; **local** search (lexical + vector seeds → 2-hop expansion → embedding-reranked facts); **global** search (community reports) |
| Agent | `kgrag/agent.py` | LangGraph `StateGraph` with routing, grading, query-rewrite loop and a hallucination check |
| OpenClaw | `openclaw/` | non-interactive onboarding onto Lemonade and the `helios-kb` workspace skill |

GraphRAG here is a compact local implementation of the Microsoft GraphRAG method: entity graph, communities, and local and global search. It does not use the `graphrag` pip package, whose indexing is too heavy for a 4B local model.

## Setup

Requirements: Windows, Python 3.12, Lemonade Server with `Qwen3-4B-GGUF`, `nomic-embed-text-v1-GGUF` and `kokoro-v1` pulled, ffmpeg, and Node 24.16+.

```powershell
python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt
.\kb.cmd ingest                                    # build vectors + knowledge graph from data/docs
.\kb.cmd ask "Which team fixed incident HX-17, and who does that team's leader report to?"
.\kb.cmd graph --png graph.png                     # communities + graph picture
.\kb.cmd serve                                     # HTTP API: POST /ask {"question": "..."}

npm install -g openclaw@latest --allow-scripts=openclaw
powershell -ExecutionPolicy Bypass -File openclaw\setup_openclaw.ps1
openclaw agent --agent main --local --message "Which team fixed incident HX-17 at Helios?"
```

`setup_openclaw.ps1` runs `openclaw onboard --non-interactive --accept-risk` with Lemonade as a custom OpenAI-compatible provider, which writes `~/.openclaw/openclaw.json`. It also sets the workspace to `openclaw/workspace`, where the `helios-kb` skill lives.

## Demo video

```powershell
# 1. capture real runs into demo/runs/ (q_local.txt, q_global.txt, q_retry.txt, graph.png, openclaw_q1.json)
# 2. render: narration via Lemonade Kokoro TTS, frames via Pillow, encode via ffmpeg
.\.venv\Scripts\python.exe demo\make_video.py
# optional: live screen recording instead
powershell -File demo\record_screen.ps1
```

## Measured on this machine

| Question | What happened | Time |
|---|---|---|
| Multi-hop: which team fixed HX-17, and who does its leader report to? | Route `local`. Answer: Atlas platform team, led by Wei Zhang, who reports to Raj Patel. Grounded. | ~18 s |
| "Main themes" | Route `global`. Answer built from community reports. | — |
| "Stock price" | Graded insufficient, rewritten twice, then answered honestly that the data doesn't contain it. | — |
| Same multi-hop question through OpenClaw | One `exec` tool call, correct answer. | ~100 s |

The OpenClaw run is slow because its system prompt is about 17k tokens.

## Notes and limits

- `data/docs` is **synthetic**: Helios Robotics is a fictional company. Drop your own `.md` or `.txt` files there and re-run `ingest`.
- A 4B model is the weak link. Extraction quality and OpenClaw's tool use both improve with a larger Lemonade model. Change `LEMONADE_CHAT_MODEL` and re-run `setup_openclaw.ps1 -Model <id>`.
- `setup_openclaw.ps1` uses OpenClaw's `full` tool profile with `--accept-risk`, so the agent can run shell commands. Review this before connecting messaging channels.
