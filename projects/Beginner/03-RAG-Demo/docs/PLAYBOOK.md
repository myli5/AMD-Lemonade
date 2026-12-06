# Building a Technical PDF Assistant with Lemonade and ChromaDB

*Chat with your datasheets, reference manuals, and specs locally. Every answer cites the page it came from.*

| Details | |
|---|---|
| **Duration** | 30 min |
| **Difficulty** | Intermediate |
| **Tags** | `lemonade` `rag` `chromadb` `embeddings` `reranking` `local-llm` `python` |
| **Platform** | Windows (validated), Linux (untested commands provided) |

| Requirements | |
|---|---|
| **Chat model** | `Bonsai-8B-gguf` (1.1 GB) or `Qwen3-4B-Instruct-2507-GGUF` (2.5 GB) |
| **Embedding model** | `nomic-embed-text-v1-GGUF` (75 MB) |
| **Reranker (optional)** | `jina-reranker-v1-tiny-en-GGUF` (35 MB) or `bge-reranker-v2-m3-GGUF` (640 MB) |
| **Recommended system memory** | 16 GB |
| **Software** | Lemonade Server, Python 3.10+ |

<details>
<summary><b>Validation &amp; Versions</b></summary>

| Component | Version |
|---|---|
| OS | Windows 11 Home |
| Processor / GPU | AMD Ryzen AI MAX+ 395 with Radeon 8060S Graphics |
| Lemonade | 2026.49.0 |
| Python | 3.12.10 |
| chromadb | 1.5.9 |
| pymupdf | 2.2 |
| openai (Python SDK) | 3.62.2 |
| streamlit | 1.68.0 |

Last validated: December 2026, on Windows only.
</details>

---

## On this page

- [Overview](#overview)
- [What You'll Learn](#what-youll-learn)
- [Installing Software Prerequisites](#installing-software-prerequisites)
- [Core Concepts: How RAG Works](#core-concepts-how-rag-works)
- [Main Activity: Ask Your First Question](#main-activity-ask-your-first-question)
- [Using the Web Interface](#using-the-web-interface)
- [Going Deeper: How the Code Works](#going-deeper-how-the-code-works)
- [Asking in Other Languages (Optional)](#asking-in-other-languages-optional)
- [Improving Answer Quality (Optional)](#improving-answer-quality-optional)
- [Troubleshooting](#troubleshooting)
- [Reference](#reference)
- [Next Steps](#next-steps)

---

## Overview

General chat models don't know what's in *your* hardware manual. When you ask them about one, they guess, and in technical work a confident wrong register address or clock limit is worse than no answer.

**Retrieval-augmented generation (RAG)** solves this. Before answering, the assistant searches your documents for relevant passages and gives them to the model, along with an instruction to answer only from those passages and to cite them.

In this playbook you'll build a complete RAG assistant that runs entirely on your own machine:

- **Lemonade Server** runs three models behind one OpenAI-compatible API: a chat model, an embedding model, and a reranker.
- **ChromaDB** stores the indexed PDF passages on disk.
- **PyMuPDF** extracts text from your PDFs with page numbers and section titles.

No document text or question leaves your computer.

## What You'll Learn

- How a RAG pipeline works, from PDF to cited answer
- How to serve chat, embedding, and reranking models from a single Lemonade Server
- How to index PDFs into ChromaDB and keep the index current as files change
- Why technical documents need extra care (register names, hex addresses, tables, code) and how to handle it
- How to ask questions from a terminal and from a web interface
- How to ask and answer in languages other than the documents' language

---

## Installing Software Prerequisites

### Lemonade

1. Download and install Lemonade Server from [lemonade-server.ai](https://lemonade-server.ai).
2. Start the Lemonade app. The server runs in the background.

#### Verifying Lemonade Installation

Terminal window:

```powershell
lemonade --version
lemonade status
```

You should see:

```
lemonade version 2026.49.0
Server is running on port 13305
```

> **Note**
> Recent Lemonade versions listen on port **13305**. Older guides and versions used port 8000. If yours differs, change `LEMONADE_BASE_URL` in Step 2.

### Python

Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/). Check it:

```powershell
python --version
```

### The Project

Get the project folder, which contains `rag/`, `cli.py`, `app.py`, and `requirements.txt`. Then create a virtual environment and install the dependencies.

Terminal window (Windows):

```powershell
cd path\to\project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Terminal window (Linux):

```bash
cd path/to/project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Core Concepts: How RAG Works

### Two Phases

RAG has an **indexing** phase, which runs once per document, and a **question** phase, which runs on every question:

```
INDEXING   PDF ─► extract text by page ─► split into chunks ─► embed (Lemonade) ─► store (ChromaDB)

QUESTION   question ─► rewrite / translate ─► embed ─► search ChromaDB ─► rerank (Lemonade)
                    ─► top passages + question ─► chat model (Lemonade) ─► answer with [n] citations
```

An **embedding** is a list of numbers (768 of them for `nomic-embed-text-v1`) that represents the meaning of a passage. Passages with similar meanings get similar numbers, so the database can find relevant ones even when the wording differs from your question.

### One Server, Three Models

| Model role | Lemonade endpoint | What it does in this project |
|---|---|---|
| Embedding | `/api/v1/embeddings` | Turns passages and questions into vectors for search |
| Reranking | `/api/v1/reranking` | Re-scores the search results by reading each passage against the question |
| Chat | `/api/v1/chat/completions` | Rewrites follow-up questions and writes the final cited answer |

Because Lemonade speaks the OpenAI API standard, the project uses the regular `openai` Python package and just points it at `http://localhost:13305/api/v1`.

### Why Technical PDFs Need Extra Care

| Pattern | Problem | How this project handles it |
|---|---|---|
| Running headers, footers, and page numbers | They repeat on every page and add noise to every passage | Lines that repeat at the top or bottom of many pages are removed |
| Identifiers like `SPI_CR1`, `0x40013000`, `--baud` | Meaning-based search treats them as noise | Each identifier in the question also triggers an exact-text match |
| Code, commands, register tables | Reflowing them into prose breaks them | Blocks of short lines keep their original line breaks |
| Hex values and tables | They turn into many tokens, which can exceed the embedding model's limit | Oversized passages are split and their embeddings averaged |
| "Which page was that on?" | Readers need to verify answers | Every passage carries its file name, page, and section title |

---

## Main Activity: Ask Your First Question

### Step 1: Download the Models

Terminal window:

```powershell
lemonade pull nomic-embed-text-v1-GGUF
lemonade pull jina-reranker-v1-tiny-en-GGUF
lemonade pull Bonsai-8B-gguf
```

Check what's downloaded:

```powershell
lemonade list --downloaded
```

> **Tip**
> `Bonsai-8B-gguf` is very small (1.1 GB) and fast. For long or complex manuals, `Qwen3-4B-Instruct-2507-GGUF` (2.5 GB) writes better answers and translations. Any chat model you have pulled will work.

### Step 2: Configure the Project

Copy the example settings:

```powershell
copy .env.example .env        # Linux: cp .env.example .env
```

Open `.env` and set the models you pulled:

```ini
LEMONADE_BASE_URL=http://localhost:13305/api/v1
CHAT_MODEL=Bonsai-8B-gguf
EMBED_BACKEND=lemonade
EMBED_MODEL=nomic-embed-text-v1-GGUF
RERANK_MODEL=jina-reranker-v1-tiny-en-GGUF
```

### Step 3: Check the Connection

```powershell
python cli.py models
```

Here's what you should see:

```
Lemonade at http://localhost:13305/api/v1
  Bonsai-8B-gguf <- chat
  jina-reranker-v1-tiny-en-GGUF
  nomic-embed-text-v1-GGUF <- embed
```

The arrows confirm which models the project will use. If you see `Cannot reach Lemonade`, see [Troubleshooting](#troubleshooting).

### Step 4: Index Your PDFs

Point the indexer at individual PDFs or at whole folders. Folders are searched recursively.

```powershell
python cli.py ingest C:\docs\manuals my-datasheet.pdf
```

Here's what you should see:

```
+ xr200.pdf: 5 chunks
Done. 5 new chunks. Collection size: 5
```

Run the same command again:

```
= xr200.pdf: unchanged, skipped
Done. 0 new chunks. Collection size: 5
```

> **What is happening under the hood?**
> Each file is fingerprinted by its content. Unchanged files are skipped, and changed files have their old passages replaced. If indexing fails partway, the file's partial passages are removed so the next run starts clean.

### Step 5: Ask a Question

```powershell
python cli.py ask "What is the maximum SPI clock in master mode, and which register enables SPI?"
```

Here's what you should see:

```
The maximum SPI clock in master mode is 30 MHz [1]. The SPI peripheral is enabled via
register SPI_CR1 at address 0x40013000, with bit 6 (SPE) enabling the peripheral [1].

Sources:
  [1] xr200.pdf p.2 - 2 SPI Interface  (score 0.136)
  [2] xr200.pdf p.2 - 2 SPI Interface  (score 0.127)
  [3] xr200.pdf p.1 - 1 Overview  (score 0.002)
```

Each `[n]` in the answer matches a numbered source with its file, page, and section. You can open the PDF to that page and check the answer.

To search only some documents, repeat `--source`:

```powershell
python cli.py ask "Reset sequence?" --source xr200.pdf
```

### Step 6: Have a Conversation

```powershell
python cli.py chat
```

Follow-up questions work because the assistant rewrites them into complete questions before searching:

```
> How do I flash firmware onto it?
... xrflash --port COM3 --baud 921600 firmware.bin ...

> What baud rate does that command use?
The command uses a baud rate of 921600.
```

It also says when the documents don't contain an answer, instead of guessing:

```
> What is the operating temperature range?
The operating temperature range is not specified in the provided context excerpts.
```

Chat commands: `/sources` lists indexed files, `/clear` resets the conversation, and `/quit` exits.

**Congratulations! You are asking questions about your own documents with a fully local AI stack.**

---

## Using the Web Interface

### Step 7: Launch the App

```powershell
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser. The sidebar gives you:

| Control | What it does |
|---|---|
| Connection status | Shows whether Lemonade is reachable and warns if the chat model is missing |
| **Add PDFs** → **Index uploaded PDFs** | Uploads and indexes files, with a progress log |
| **Search only in** | Limits answers to the documents you select |
| ✕ next to a file | Removes that file from the index |
| **Excerpts per answer** | How many passages the model sees (2–15) |
| **Answer language** | The language answers are written in |
| **Clear chat** | Starts a new conversation |

Under each answer, expand **Sources** to read the exact passages the answer was based on.

---

## Going Deeper: How the Code Works

### Project Layout

```
rag/
  config.py      settings loaded from .env
  lemonade.py    Lemonade client: chat, embeddings, reranking
  ingest.py      PDF → cleaned, page- and section-aware chunks
  store.py       ChromaDB storage and search (meaning + exact match + rerank)
  assistant.py   question rewriting, prompt, cited answer
cli.py           command-line interface
app.py           Streamlit web interface
```

### Calling Lemonade

Lemonade is OpenAI-compatible, so embeddings and chat use the standard client (`rag/lemonade.py`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:13305/api/v1", api_key="lemonade")

vectors = client.embeddings.create(model="nomic-embed-text-v1-GGUF",
                                   input=["search_document: SPI supports 30 MHz ..."])

stream = client.chat.completions.create(model="Bonsai-8B-gguf", messages=messages, stream=True)
```

> **Key insight:** `nomic-embed-text` models expect the prefixes `search_document:` for passages and `search_query:` for questions. The project adds them automatically. Without them, search quality drops.

Reranking uses a plain HTTP call to `/api/v1/reranking` with a `query` and a list of `documents`. It returns a relevance score for each document.

### Storing and Searching in ChromaDB

The project computes embeddings itself and passes them to ChromaDB, so ChromaDB is only the storage and search layer (`rag/store.py`):

```python
col = chromadb.PersistentClient(path="./chroma_db").get_or_create_collection(
    "tech_pdfs", metadata={"hnsw:space": "cosine"})

col.add(ids=ids, documents=texts, embeddings=vectors, metadatas=metas)  # metas: source, page, section

# meaning-based search
col.query(query_embeddings=[qvec], n_results=12)
# exact-identifier search, e.g. for "SPI_CR1"
col.query(query_embeddings=[qvec], n_results=6, where_document={"$contains": "SPI_CR1"})
```

Results from both searches are merged. Passages that contain the exact identifier get a score bonus. The reranker then re-orders the top results, and the best `TOP_K` go to the chat model.

### The Prompt

The chat model gets a system prompt with the rules: answer only from the excerpts, cite every claim with `[n]`, keep values and identifiers exact, and say so when the answer isn't there. Each excerpt is labelled with its source:

```
[1] xr200.pdf p.2 | 2 SPI Interface
The SPI peripheral supports clock rates up to 30 MHz in master mode. ...
```

The citation rule is repeated right after the question, because small models follow instructions placed near the question more reliably.

### What This Demonstrates

- One local server can run every model a RAG pipeline needs.
- Search quality depends as much on preparing the text (cleaning, chunking, metadata) as on the models.
- Combining meaning-based search with exact matching is essential for technical vocabulary.
- Citations make answers checkable, which matters most when the answer is a number.

#### Bonus Challenge

Add a `--pages` option to `cli.py ask` that limits search to a page range. Hint: every chunk already stores `page` metadata, and ChromaDB filters support `{"page": {"$gte": 10}}`.

---

## Asking in Other Languages (Optional)

### Step 8: Choose an Answer Language

You can ask in any language. Answers match the language of your question unless you pick one:

```powershell
python cli.py ask "What is the maximum SPI clock in master mode?" --lang Spanish
```

```
La interfaz SPI soporta velocidades de reloj hasta 30 MHz en modo maestro [1].
```

```powershell
python cli.py ask "Wie hoch ist der Stromverbrauch im STOP-Modus?"
```

```
Der Stromverbrauch im STOP-Modus beträgt typischerweise 4,2 uA [1].
```

In the web interface, use **Answer language** in the sidebar.

> **What is happening under the hood?**
> `nomic-embed-text-v1` only matches well in English. So a question that doesn't look English is first translated by the chat model (the German question above becomes *"What is the power consumption in the STOP mode?"*), then searched, then answered in your language. Identifiers and units are kept exactly as written.

> **Note**
> If your PDFs aren't in English, set `DOC_LANGUAGE` in `.env` and switch to a multilingual embedding model such as `nomic-embed-text-v2-moe-GGUF` or `Qwen3-Embedding-0.6B-GGUF`. Then rebuild the index (see [Troubleshooting](#troubleshooting)).

---

## Improving Answer Quality (Optional)

| Change | When to try it | How |
|---|---|---|
| Larger chat model | Answers are shallow, ignore citations, or translate poorly | `lemonade pull Qwen3-4B-Instruct-2507-GGUF`, then set `CHAT_MODEL` |
| Stronger reranker | The right page is found but ranked too low | `lemonade pull bge-reranker-v2-m3-GGUF`, then set `RERANK_MODEL` |
| More excerpts | Questions span several sections | Increase `TOP_K` or the web UI slider |
| Larger chunks | Manuals are mostly long prose | Increase `CHUNK_SIZE` (characters), then re-index |
| Smaller chunks | Dense tables and register maps | Decrease `CHUNK_SIZE`, then re-index |
| NPU models | Your Ryzen AI processor has an NPU and you want to free up the GPU | Lemonade lists `-NPU` and `-Hybrid` variants (e.g. `Qwen3-4B-Instruct-2507-NPU`). Set one as `CHAT_MODEL`. *Not validated in this playbook.* |

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Cannot reach Lemonade at http://localhost:8000/...` | Wrong port. Recent Lemonade versions use 13305 | Run `lemonade status` and set `LEMONADE_BASE_URL` to the port it reports |
| `input (522 tokens) is too large to process` | A passage exceeded the embedding server's 512-token batch | Fixed in this project: oversized passages are split automatically. Update `rag/lemonade.py` if you have an older copy |
| `Collection 'tech_pdfs' was built with '...' but current embedder is '...'` | You changed the embedding model. Old and new vectors can't be compared | Set a new `COLLECTION` name in `.env`, or run `python cli.py reset` and re-index |
| `no extractable text (scanned PDF?)` | The PDF is a scanned image with no text layer | Add a text layer with OCR first, e.g. `ocrmypdf in.pdf out.pdf` |
| Web UI warns the chat model isn't available | `CHAT_MODEL` in `.env` doesn't match a downloaded model | Run `lemonade list --downloaded` and copy the exact name |
| Answers have no `[n]` citations | Very small models sometimes ignore the citation rule | Use a larger chat model (see above) |
| The first answer takes much longer | Lemonade loads each model into memory on first use | Expected. Later answers are faster |
| A question finds the wrong pages | Wording or language mismatch | Include exact terms from the manual (register or command names), lower `CHUNK_SIZE`, or enable a reranker |

---

## Reference

### Commands

| Command | Description |
|---|---|
| `python cli.py models` | Check the Lemonade connection and list models |
| `python cli.py ingest PATH...` | Index PDF files or folders |
| `python cli.py ask "QUESTION" [-k N] [--source FILE] [--lang LANG]` | Ask one question |
| `python cli.py chat [--source FILE] [--lang LANG]` | Interactive chat with follow-ups |
| `python cli.py sources` | List indexed files and their chunk counts |
| `python cli.py remove FILE` | Remove one file from the index |
| `python cli.py reset` | Delete the whole index |
| `streamlit run app.py` | Start the web interface |

### Settings (`.env`)

| Setting | Default | Description |
|---|---|---|
| `LEMONADE_BASE_URL` | `http://localhost:13305/api/v1` | Lemonade API address |
| `LEMONADE_API_KEY` | `lemonade` | API key. Any value works for a local server |
| `CHAT_MODEL` | `Qwen3-4B-Instruct-2507-GGUF` | Model that writes answers |
| `EMBED_BACKEND` | `lemonade` | `lemonade`, or `chroma` for ChromaDB's built-in MiniLM (no server needed) |
| `EMBED_MODEL` | `nomic-embed-text-v1-GGUF` | Embedding model on Lemonade |
| `RERANK_MODEL` | *(empty = off)* | Reranking model on Lemonade |
| `CHROMA_DIR` | `./chroma_db` | Where the index is stored |
| `COLLECTION` | `tech_pdfs` | Index name |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1200` / `200` | Passage length and overlap, in characters |
| `TOP_K` | `6` | Passages given to the chat model per answer |
| `DOC_LANGUAGE` | `English` | Language of your PDFs |
| `ANSWER_LANGUAGE` | *(empty = match question)* | Default answer language |

---

## Next Steps

1. **Index your real documentation.** Start with one manual you know well, so you can judge whether the answers are right.
2. **Try a larger chat model** and compare answer quality on the same questions.
3. **Add OCR** to the ingest step so scanned PDFs work too.
4. **Expose the assistant as an API** (for example with FastAPI) so other tools and agents can query your documents.
5. **Measure retrieval.** Write 20 questions with known answer pages and check how often the right page appears in the sources.

---

### Need help with this playbook?

- Lemonade: [lemonade-server.ai](https://lemonade-server.ai)
- ChromaDB: [docs.trychroma.com](https://docs.trychroma.com)
- Project quick reference: [`README.md`](../README.md)
