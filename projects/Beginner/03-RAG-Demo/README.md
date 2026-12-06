# Technical PDF Assistant: local RAG with Lemonade + ChromaDB

Ask questions about datasheets, manuals and specs, and get cited answers. Everything runs locally:
**Lemonade Server** serves the LLM, the embeddings and an optional reranker, and **ChromaDB** stores the vectors.

```
PDF ─► PyMuPDF (page text, TOC sections, header/footer removal, code/table-aware chunks)
    ─► Lemonade /embeddings ─► ChromaDB (cosine, persistent)
Question ─► follow-up rewrite (LLM) ─► vector search + exact-identifier match (SPI_CR1, 0x4000…)
         ─► optional Lemonade /reranking ─► Lemonade chat (streamed, cites [n] with file + page)
```

📘 **New here? Follow the step-by-step playbook: [docs/PLAYBOOK.md](docs/PLAYBOOK.md)**

## Setup

1. Install Lemonade Server from https://lemonade-server.ai and start it. Check it with `lemonade status`
   (version 2026.x listens on port **13305**).
2. Pull a chat model and an embedding model:
   ```
   lemonade pull Qwen3-4B-Instruct-2507-GGUF       # or any chat model you already have
   lemonade pull nomic-embed-text-v1-GGUF
   lemonade pull jina-reranker-v1-tiny-en-GGUF     # optional reranker (35 MB); bge-reranker-v2-m3-GGUF is stronger
   ```
   Any chat model works. On Ryzen AI NPUs you can use a `-Hybrid` model instead.
3. Install the Python dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   copy .env.example .env      # edit model names/port if needed
   ```

## Usage

```
python cli.py models                      # check the connection and list models
python cli.py ingest .\docs manual.pdf    # folders are scanned recursively
python cli.py ask "What is the max SPI clock in master mode?"
python cli.py ask "Reset sequence?" --source xr200.pdf
python cli.py chat                        # multi-turn, follow-ups understood
python cli.py sources | remove NAME | reset

streamlit run app.py                      # web UI: upload, filter by document, view sources
```

## Languages
Ask in any language, and choose the answer language in the sidebar or with `--lang Spanish` (by default answers match the question's language).
Questions that aren't in `DOC_LANGUAGE` are translated before searching, because `nomic-embed-text-v1` is English-only.
Code, commands, register names and units are kept as they appear in the PDF.
For PDFs that aren't in English, set `DOC_LANGUAGE` and use a multilingual embedder such as `nomic-embed-text-v2-moe-GGUF` or `Qwen3-Embedding-0.6B-GGUF`. Then re-index.

## Notes
- Re-ingesting a file that hasn't changed skips it. A changed file (detected by content hash) replaces its old chunks.
- `EMBED_BACKEND=chroma` uses ChromaDB's built-in MiniLM, so the vector store works without Lemonade.
  A collection is tied to the embedding model it was built with. If you switch models, set a new `COLLECTION` or run `reset`.
- Scanned PDFs have no text layer. Run OCR first (e.g. `ocrmypdf in.pdf out.pdf`).
- Tuning: increase `CHUNK_SIZE` for prose-heavy manuals, and increase `TOP_K` for questions that span sections.
