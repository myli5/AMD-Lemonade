# 🎙️ AMD Multilingual Voice Intelligence Assistant

A fully local, speech-to-speech AI assistant. Ask a question out loud in any of **17 languages**. It
recognizes the language, generates an answer with a local LLM on **Lemonade Server**, and speaks the
reply in the same language with **XTTS-v2**. Everything runs on your machine; nothing leaves it.

▶ **Demo video:** [`video/Beginner-multilingual-ai-voice-assistant-demo.mp4`](video/Beginner-multilingual-ai-voice-assistant-demo.mp4) ([YouTube](https://youtu.be/0gP7G_BuZ5M))

```mermaid
flowchart LR
    U([🗣️ User]) -->|mic / upload| UI[Streamlit UI :8501]
    UI -->|POST /v1/voice| API[FastAPI orchestrator :8080]
    subgraph Local AMD hardware
      API -->|audio| ASR[Whisper<br/>PyTorch + ROCm]
      ASR -->|text + language| API
      API -->|OpenAI-compatible chat| LEM[🍋 Lemonade Server :8000<br/>Ryzen AI NPU / Radeon GPU]
      LEM -->|answer| API
      API -->|text + language| TTS[XTTS-v2<br/>PyTorch + ROCm]
      TTS -->|wav| API
    end
    API -->|transcript, answer, audio, timings| UI
    API -->|/metrics| P[Prometheus :9090] --> G[Grafana :3000]
```

| Layer | Technology | Where |
|---|---|---|
| Speech recognition + language ID | OpenAI Whisper (`tiny` … `large-v3`, `turbo`) | `backend/app/services/asr.py` |
| LLM inference | Lemonade Server, OpenAI-compatible `/api/v1/chat/completions` | `backend/app/services/llm.py` |
| Speech synthesis | Coqui XTTS-v2 (GPU, voice cloning) or Piper (lightweight, real time on CPU) | `backend/app/services/tts.py` |
| GPU compute | PyTorch on ROCm (AMD GPUs appear as `cuda`) | `backend/app/config.py` |
| Orchestration | FastAPI: sessions, fallback, metrics | `backend/app/pipeline.py`, `main.py` |
| UI | Streamlit: record, upload, type, demo phrases, latency chart | `frontend/streamlit_app.py` |
| Deployment | Docker Compose (ROCm stack and portable demo stack) | `docker/`, `docker-compose*.yml` |
| Monitoring | Prometheus metrics plus a provisioned Grafana dashboard | `monitoring/` |

**Languages:** English, Spanish, French, German, Italian, Portuguese, Polish, Turkish, Russian, Dutch,
Czech, Arabic, Chinese, Japanese, Hungarian, Korean, Hindi. These are the languages both Whisper and XTTS-v2 support.

---

## 🚀 Quick demo (any machine, no GPU, about 1 minute)

Demo mode swaps in mock engines. The ASR uses a transcript you type, the LLM gives a canned multilingual
reply, and the TTS plays a synthetic "voice" melody. You can try the whole product flow, API, UI and
metrics without downloading any models.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt

python scripts/demo.py         # CLI demo: 7-language conversation + voice round trip, wavs in demo_output/
pytest                         # 25 tests
```

To use the interactive UI:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1     # Windows
```
```bash
scripts/run_demo.sh                                               # Linux / macOS
```

Then open **http://localhost:8501**. The API docs are at http://localhost:8080/docs.

**Real voices in demo mode:** set `TTS_ENGINE=piper` to keep the placeholder answers but speak them with real,
local Piper voices for all 17 languages. Voices download on first use, about 60 MB each, into `models/piper/`.

```bash
DEMO_MODE=true TTS_ENGINE=piper uvicorn app.main:app --app-dir backend --port 8080
```

**Narrated demo video:** with the backend (Piper voices) and the UI running, this records a walkthrough. It uses your
installed Edge or Chrome and needs ffmpeg on PATH. An English narrator voice reads the captions, and the assistant's
spoken replies are mixed in at the moment each one plays.

```bash
python scripts/record_demo.py      # -> demo_output/demo_video.mp4 (4K, 3840x2160; --scale 1 for 1080p)
```

To run the demo with Docker, including Prometheus and Grafana:

```bash
docker compose -f docker-compose.demo.yml up --build
```

## 🟦 Full local stack on AMD hardware

### 1. Lemonade Server (LLM)

Install it from [lemonade-server.ai](https://lemonade-server.ai) (Windows and Linux), then pull a model and serve it:

```bash
lemonade-server pull Qwen3-4B-Instruct-2507-GGUF       # any chat model from `lemonade-server list`
lemonade-server serve --host 0.0.0.0                   # OpenAI-compatible API on :8000
```

Set `LEMONADE_MODEL` to the model you pulled. Use a Hybrid/NPU model on Ryzen AI PCs, or a GGUF model
(llama.cpp Vulkan/ROCm) on Radeon GPUs. If your Lemonade version serves on a different port, change `LEMONADE_BASE_URL`.

### 2a. Docker on Linux with ROCm (recommended)

```bash
cp .env.example .env          # adjust LEMONADE_MODEL, WHISPER_MODEL, XTTS_SPEAKER ...
docker compose up --build
```

The backend image is based on `rocm/pytorch` and passes through `/dev/kfd` and `/dev/dri`. Whisper and
XTTS-v2 weights download on first start into the `model-cache` volume. `WARMUP=true` makes them load
at boot instead of on the first request.

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| API + Swagger | http://localhost:8080/docs |
| Prometheus | http://localhost:9090 |
| Grafana (dashboard opens on the home page) | http://localhost:3000 (admin / admin) |

### 2b. Bare metal (Linux ROCm or Windows)

```bash
# Install PyTorch first. On ROCm:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/rocm6.4
# (on Windows/CPU, use the default PyTorch wheel)
pip install -r requirements-dev.txt -r backend/requirements-ml.txt
# ffmpeg must be on PATH (Whisper uses it to decode audio)

cp .env.example .env   # then export the variables, or set them in your shell
scripts/run_demo.sh --real          # or: scripts\run_demo.ps1 -Real
```

If you have Lemonade but no GPU speech stack yet, `python scripts/demo.py --real --llm-only` runs the real
LLM with mock ASR and TTS.

## 🔌 API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/voice` | multipart `audio` (wav/webm/mp3/ogg/m4a), optional `session_id`, `language`, `speak`. Runs the full speech-to-speech pipeline |
| `POST` | `/v1/chat` | `{"text", "session_id?", "language?", "speak?"}`. Typed question with an optional spoken reply |
| `POST` | `/v1/transcribe` | Whisper only |
| `POST` | `/v1/synthesize` | `{"text", "language"}`. Returns `audio/wav` |
| `DELETE` | `/v1/sessions/{id}` | Forget the conversation history |
| `GET` | `/health`, `/languages`, `/metrics` | Status (engines, Lemonade, GPU/ROCm), supported languages, Prometheus |

Example response (`/v1/voice`):

```json
{
  "session_id": "4f…", "transcript": "¿Cuál es la capital de Perú?",
  "language": "es", "language_name": "Spanish",
  "response_text": "La capital de Perú es Lima, …",
  "audio_base64": "UklGR…", "audio_seconds": 4.1,
  "model": "Qwen3-4B-Instruct-2507-GGUF",
  "engines": {"asr": "whisper", "llm": "lemonade", "tts": "xtts"},
  "degraded": [],
  "timings": {"asr_ms": 412.3, "llm_ms": 958.1, "tts_ms": 1320.7, "total_ms": 2701.4}
}
```

How the pipeline behaves:

- **Language follows the speaker.** Whisper detects the spoken language. Typed text is detected by Unicode script, a stop-word vote, and `langdetect`. The system prompt tells the LLM to answer in that language, and XTTS speaks it.
- **Conversation memory.** Each `session_id` keeps the last `MAX_HISTORY_TURNS` exchanges in memory.
- **Graceful degradation.** With `FALLBACK_TO_MOCK=true`, a failing engine (for example, Lemonade not running) is replaced by its mock for that request. The problem is reported in `degraded`, and the `va_engine_fallback_total` metric is incremented.
- **Speech-safe output.** Markdown, URLs and `<think>` blocks from reasoning models are removed before synthesis.

## 📈 Monitoring

`/metrics` exposes:

- `va_stage_latency_seconds{stage=asr|llm|tts|total}` (histograms)
- `va_requests_total`
- `va_language_total`
- `va_llm_tokens_total`
- `va_llm_tokens_per_second`
- `va_tts_real_time_factor`
- `va_audio_input_seconds` and `va_audio_output_seconds`
- `va_engine_fallback_total`
- `va_gpu_available` and `va_gpu_memory_bytes`
- `va_active_sessions`

The Grafana dashboard (`monitoring/grafana/dashboards/voice-assistant.json`) is provisioned automatically. It shows p50/p95 latency per stage, throughput, tokens/s, TTS real-time factor, language mix, GPU memory and fallbacks.

## ⚙️ Configuration

All settings are environment variables. See [`.env.example`](.env.example). The main ones:

| Variable | Default | Notes |
|---|---|---|
| `DEMO_MODE` | `false` | `true` uses mock engines everywhere |
| `ASR_ENGINE` / `LLM_ENGINE` / `TTS_ENGINE` | `whisper` / `lemonade` / `xtts` | Any can be `mock`; `TTS_ENGINE` can also be `piper`. With `DEMO_MODE` they default to `mock`, but an explicit value still wins |
| `DEVICE` | `auto` | `cuda` for ROCm GPUs, or `cpu` |
| `WHISPER_MODEL` | `small` | `turbo` or `large-v3` give the best accuracy on a big GPU |
| `LEMONADE_BASE_URL` | `http://localhost:8000/api/v1` | |
| `LEMONADE_MODEL` | `Qwen3-4B-Instruct-2507-GGUF` | |
| `XTTS_SPEAKER` / `XTTS_SPEAKER_WAV` | `Ana Florence` / unset | Built-in voice, or a reference clip for cloning |

## 🗂️ Project layout

```
backend/app/
  main.py            FastAPI routes
  pipeline.py        ASR → LLM → TTS orchestration, sessions, fallback
  services/          asr.py (Whisper), llm.py (Lemonade), tts.py (XTTS-v2, Piper) + mocks
  languages.py       language list + text language detection
  metrics.py         Prometheus metrics, ROCm GPU stats
frontend/streamlit_app.py
docker/              backend (ROCm) and frontend Dockerfiles
monitoring/          Prometheus config, Grafana provisioning + dashboard
scripts/             demo.py, run_demo.ps1, run_demo.sh, record_demo.py (narrated video)
tests/               API, language detection, fallback tests
```

## 📝 Notes

- XTTS-v2 is released under the Coqui Public Model License (non-commercial). Use another multilingual TTS for commercial use; the engine interface is a single `synthesize(text, language)` method.
- Only clone voices you have permission to use.
