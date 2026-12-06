# Local Multimodal AI on AMD Ryzen AI (ROCm + Lemonade)

A fully local application for chatting with your PDFs, images and videos. All parts, from the UI down to the GPU, run on one AMD Ryzen AI Max machine with a **Radeon 8060S (gfx1151)**.

```mermaid
flowchart TD
    UI["Streamlit Interface<br/>PDF · Images · Video · Questions"] --> API
    API["FastAPI + LangGraph<br/>Agent orchestration and tool selection"] --> ROCM & LEM
    ROCM["ROCm container<br/>PyTorch · OCR · Vision · Embeddings"] --> QD
    LEM["Lemonade<br/>Local LLM · Reasoning · Tool calling"] --> QD
    QD[("Qdrant Vector Database<br/>Document and image embeddings")] --> GPU
    GPU["AMD Radeon 8060S GPU<br/>ROCm · gfx1151"]
```

| Layer | Folder | What it does |
|---|---|---|
| Streamlit | `frontend/` | Upload files, see indexing progress, chat with cited sources and figure thumbnails |
| FastAPI + LangGraph | `backend/` | Upload/ingestion jobs, a LangGraph agent (`retrieve → agent ⇄ tools`), and Qdrant I/O |
| ROCm container | `rocm_worker/` | PyMuPDF extraction, **EasyOCR**, **BLIP** captions, **CLIP** image embeddings, **BGE** text embeddings, all in PyTorch on the GPU |
| Lemonade | (host) | OpenAI-compatible local LLM that handles reasoning, answers and tool calls |
| Qdrant | `qdrant` service, or embedded | `doc_text` (BGE vectors) and `doc_images` (CLIP vectors) collections |

## What happens to a 100-page PDF

1. **Upload** it in Streamlit. The backend saves it to `data/uploads/` and starts a background job.
2. The **ROCm worker** handles 10 pages per batch:
   - **Text layer**: split into chunks. Scanned pages (with no text layer) are rendered and **OCR'd**.
   - **Tables**: found with `page.find_tables()` and stored as Markdown.
   - **Images**: raster images are extracted. Pages full of vector drawings, which is how most charts are stored, are rendered as figures.
   - Each figure gets a **BLIP caption**, an **OCR** pass for axis labels and legends, and a **CLIP** vector.
   - All text items are embedded with **BGE**.
3. The backend **upserts** both kinds of vector into **Qdrant** and reports progress to the UI.
4. You **ask a question**, and the LangGraph agent runs:
   - `retrieve`: fetches the top text chunks and CLIP image matches up front.
   - `agent`: the Lemonade LLM answers with `[S1]`-style citations, or calls a tool:
     - `search_documents`: rephrased semantic search
     - `search_images`: text-to-image search with CLIP
     - `read_page`: reads a whole page
     - `list_documents`
   - If the model or server can't call tools, the backend falls back to plain retrieve-then-answer (`mode: rag`).

Video is handled the same way: frames are sampled every 5 s (up to 120 frames), then captioned, OCR'd and embedded with CLIP, with timestamps attached.

---

## 1. Start Lemonade (host)

Install Lemonade Server from AMD, then pull a model that supports tool calling and serve it:

```bash
lemonade-server pull Qwen3-4B-GGUF      # any model from `lemonade-server list`
lemonade-server serve                   # http://localhost:13305/api/v1
```

If the backend runs in Docker on Linux, Lemonade must listen on more than loopback: `lemonade-server serve --host 0.0.0.0`.

Set `LEMONADE_MODEL` in `.env` to the exact model id. The UI sidebar shows whether that model is available.

## 2a. Run with Docker (Linux host, GPU passthrough)

```bash
cp .env.example .env
docker compose up --build
# UI http://localhost:8501 · API docs http://localhost:8080/docs · worker http://localhost:8765/health
```

The worker image is built on `rocm/pytorch`. Use a **ROCm 7.x** tag, which includes gfx1151 support (`ROCM_BASE_IMAGE` in `.env`). The Dockerfile pins the image's ROCm torch so pip can't swap it for a CUDA or CPU wheel. Check the GPU with:

```bash
docker compose exec rocm-worker python - < scripts/check_gpu.py
curl localhost:8765/health      # expect "arch": "gfx1151"
```

## 2b. Run natively on Windows (no Docker)

Docker Desktop on Windows can't pass `/dev/kfd` through, so the native route is easier on Windows:

```powershell
copy .env.example .env
python -m venv .venv
# Install AMD's ROCm-enabled PyTorch for Windows into .venv (see AMD's "PyTorch on Windows" ROCm docs).
# A plain `pip install torch` also works, but the worker will run on CPU.
.\scripts\run_local.ps1 -Install    # installs the rest and runs scripts/check_gpu.py
.\scripts\run_local.ps1             # opens worker, backend, UI in three windows
```

With `QDRANT_URL` left empty, the backend uses **embedded Qdrant** (stored on disk in `data/qdrant`), so you don't need a server. To use a Qdrant server, run `docker run -p 6333:6333 qdrant/qdrant` and set `QDRANT_URL=http://localhost:6333`.

## 3. Try it

```bash
python scripts/smoke_test.py report.pdf "What does the revenue chart on page 12 show?"
```

Or use the UI. Upload a PDF, wait for ✅, then ask a question, for example:
- "Summarize section 3 and list its key numbers."
- "Which table compares 2024 and 2025 costs? Reproduce it."
- "Find the chart showing growth by region and explain the trend."
- "At what time in the video does the presenter show the architecture slide?"

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status of the ROCm worker (GPU name and arch), Qdrant and Lemonade |
| POST | `/documents` | Upload a file (multipart `file`); indexing starts in the background |
| GET | `/documents`, `/documents/{id}` | Status, progress and counts |
| DELETE | `/documents/{id}` | Removes the vectors, the upload and extracted assets |
| POST | `/chat` | `{question, history?, doc_ids?}` → `{answer, sources, steps, mode}` |
| GET | `/assets/{path}` | Extracted figures and video frames |

The worker exposes `/health`, `/inspect`, `/process`, `/embed/text`, `/embed/clip-text`, `/caption` and `/ocr`.

## Configuration

All settings are env vars; see `.env.example`. The useful ones are:

- `AGENT_MODE`: `tools` or `rag`
- `TOP_K`, `IMAGE_TOP_K`, `MAX_AGENT_STEPS`, `PDF_BATCH_PAGES`
- Worker models: `TEXT_EMBED_MODEL`, `CLIP_MODEL`, `CAPTION_MODEL`, `OCR_LANGS`, `FIGURE_OCR`
- Video sampling: `VIDEO_FRAME_INTERVAL`, `VIDEO_MAX_FRAMES`
- `WARMUP=true` preloads all models when the worker starts.

If you change `TEXT_EMBED_MODEL` or `CLIP_MODEL`, the vector size changes, so delete `data/` and the Qdrant collections and re-index.

## Demo video

`demo/` rebuilds a narrated walkthrough from the live app (stack must be running):

```powershell
.\.venv\Scripts\python.exe demo\make_sample_pdf.py   # fictional 12-page report (text, tables, charts, scanned page)
cd demo
..\.venv\Scripts\python.exe record_demo.py           # Playwright drives Streamlit, records + logs scene times
..\.venv\Scripts\python.exe build_video.py           # Kokoro TTS via Lemonade + ffmpeg -> output\*.mp4 + .srt
```

`build_video.py` refuses to build if the recorded answers lack the facts the narration states.

## Notes & troubleshooting

- **Windows + ROCm nightly wheels:** MIOpen's runtime kernel compile fails for gfx1151 (`'type_traits' file not found`), so the worker disables MIOpen on Windows (`DISABLE_MIOPEN`, default `1` there) and PyTorch uses native HIP kernels.
- **Use `127.0.0.1`, not `localhost`, on Windows.** `localhost` tries IPv6 first, and a refused connection costs about 2 s per request.
- **Qwen3 thinking is off** (`LLM_THINKING=false`). With it on, a 4B model can reason until the token budget runs out and return nothing.
- **Page questions** ("summarize page 7") are routed straight to `read_page` by the LangGraph graph, because small models often skip the tool when the retrieved snippets look sufficient.
- **Figure captions:** when OCR finds text in a figure, the figure is described by that text, not by the BLIP caption. BLIP-base invents chart content ("a graph of flu patients").

- **First run is slow.** The worker downloads about 1.5 GB of models from Hugging Face. With Docker they are cached in the `hf_cache` volume.
- **`torch.cuda.is_available()` is False in the container.** Check `/dev/kfd` and `/dev/dri` permissions (your user needs the `video` and `render` groups), and use a ROCm 7.x image. `HSA_OVERRIDE_GFX_VERSION` is only a last resort.
- **Answers lack tool calls.** Some models or backends don't support function calling. The agent falls back to RAG automatically, or you can set `AGENT_MODE=rag`.
- The 8060S shares system memory, so the BIOS/driver setting for GPU-allocatable memory limits both the LLM size and the vision models.
