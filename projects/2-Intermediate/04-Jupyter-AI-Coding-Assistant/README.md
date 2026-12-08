# Jupyter AI Coding Assistant

A local AI coding assistant for JupyterLab 4. You pick a cell and ask it to **explain, debug, optimize or
generate** code. A Qwen Coder model on **Lemonade Server** writes the answer. You review the proposed code,
and it runs only after you approve it. PyTorch uses **ROCm** on the AMD GPU when one is available.

The target machine is an AMD Ryzen AI Max+ 395 (Radeon 8060S, unified memory) running Windows 11 with
Ubuntu 24.04 on WSL2. It also runs on any machine with Python 3.10+. Without Lemonade, the assistant uses
an offline **mock backend**, and every reply it gives is labelled as mock output.

```
JupyterLab 4  ── %ai magics · ipywidgets panel (right sidebar via sidecar)
   │
Extension (kernel side) ── context manager · approval-gated executor · ROCm detection
   │  HTTP
FastAPI assistant API ── prompt builder · code extraction · safety scan · /metrics
   │  OpenAI SDK
Lemonade Server ── Qwen Coder (OpenAI-compatible, http://localhost:8000/api/v1)
   │
AMD Ryzen AI Max+ 395 ── CPU · Radeon 8060S (ROCm PyTorch runs the approved code)
```

## Request flow

| # | Step | Where |
|---|------|-------|
| 1 | You select a cell (`%ai … --cell N`, the previous cell, or the panel's dropdown) | `magics.py`, `ui.py` |
| 2 | You choose explain / debug / optimize / generate | `schemas.Action` |
| 3 | The extension collects the code, earlier cells, variables (shapes and dtypes), the failing cell's traceback, and the GPU/env info | `context.py`, `gpu.py` |
| 4 | FastAPI builds a structured prompt and sends it to Lemonade | `server.py`, `prompts.py`, `llm.py` |
| 5 | The model generates a response | Lemonade |
| 6 | The explanation and proposed code are shown, with warnings for risky calls | `ui.py`, `executor.scan_code` |
| 7 | You approve it with **Approve & Run** (optionally after **Edit**) or `%ai_run <id>` | `ui.ApprovalBar` |
| 8 | The code runs in your kernel, on the GPU when available | `executor.ProposalStore` |

The API never executes code. Each proposal runs at most once, and a rejected proposal cannot run.

## Quick start (any machine, mock backend)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[jupyter,dev]"
python -m ipykernel install --sys-prefix --name jupyter-ai-assistant --display-name "Python (AI assistant)"
jupyter lab notebooks/demo.ipynb
```

In JupyterLab, choose the **Python (AI assistant)** kernel. If a global Python also has a `python3`
kernel, that one doesn't have this package and `%ai` isn't found.

[`video/Intermediate-jupyter-ai-coding-assistant-demo.mp4`](video/Intermediate-jupyter-ai-coding-assistant-demo.mp4) ([YouTube, part 2](https://youtu.be/1VfwvsfwY_0)) is a narrated 4K (3840×2160) recording of the demo. JupyterLab is laid out at 1920×1080
and rendered at 2× scale, so text stays sharp. Re-record it with `python scripts/record_demo.py` (writes `docs/demo.mp4`)
(needs `pip install playwright kokoro-onnx soundfile && playwright install chromium`, plus ffmpeg).
The voice-over is generated offline with the [Kokoro-82M](https://github.com/thewh1teagle/kokoro-onnx) neural
voice `af_heart`. Put `kokoro-v1.0.onnx` and `voices-v1.0.bin` from its releases in `.models/`.
Edit the lines in `scripts/narration.py`, choose another voice with `--voice am_michael` (or `bf_emma`,
`bm_george`, ...), use `--engine windows` for the built-in Windows voices, or `--no-voice`.

`notebooks/configure_assistant.ipynb` walks through setup and configuration (environment variables, backend
choice, starting and checking the API, changing a setting). [`video/Intermediate-jupyter-ai-coding-assistant-config-demo.mp4`](video/Intermediate-jupyter-ai-coding-assistant-config-demo.mp4) ([YouTube, part 1](https://youtu.be/sMmTlK3g1TI)) is its narrated 4K recording;
rebuild the notebook with `python scripts/build_config_notebook.py --execute` and re-record it with
`python scripts/record_config_demo.py` (writes `docs/config_demo.mp4`).

`notebooks/demo.ipynb` is committed with outputs from a mock-backend run on CPU, so you can read it
without running anything.

## With Lemonade Server (real model)

1. Install [Lemonade Server](https://lemonade-server.ai) on Windows or in WSL2, then pull and load a
   Qwen Coder model, e.g. `lemonade-server pull Qwen3-Coder-30B-A3B-Instruct-GGUF`.
   With 128 GB of unified memory the 30B-A3B MoE fits comfortably. Smaller Qwen2.5-Coder models also work.
2. Point the assistant at it (these are the defaults):
   ```bash
   export LEMONADE_BASE_URL=http://localhost:8000/api/v1
   export ASSISTANT_MODEL=Qwen3-Coder-30B-A3B-Instruct-GGUF
   ```
3. Run the API with `jupyter-ai-assistant-server`, or run `%ai_start` inside the notebook.
   `%ai_status` shows which backend and model are in use.

`ASSISTANT_BACKEND=auto` (the default) uses Lemonade when it answers. Otherwise it uses mock and re-checks
every 30 s, so starting Lemonade later switches over without a restart. Set `lemonade` to never fall back,
or `mock` to always use mock.

## ROCm on WSL2

`scripts/setup_wsl_rocm.sh` installs ROCm with the WSL use case (the Windows driver provides the GPU
through `/dev/dxg`/ROCDXG), installs PyTorch ROCm, and checks that the GPU is visible. The installer
URLs depend on the ROCm release, so check them against AMD's Radeon/Ryzen WSL guide for ROCm 7.2.1 and
pass them in as environment variables. On a ROCm build, `torch.cuda.is_available()` returns True and
`torch.device("cuda")` is the Radeon GPU. The prompts tell the model to write device-agnostic code for
this reason.

## Notebook commands

```text
%load_ext jupyter_ai_assistant
%ai explain                      # previous cell
%ai optimize --cell 12 use torch # In [12], with an instruction
%ai debug                        # the most recent failing cell, with its traceback
%%ai generate                    # cell body = what you want
plot a histogram of df.price
%ai optimize --insert            # put the proposal in a new cell below instead (you run it yourself)
%ai_run [id]   %ai_reject [id]   # approve / discard (latest pending if no id)
%ai_panel [--inline]             # interactive panel (JupyterLab right sidebar with `sidecar`)
%ai_status     %ai_start [--mock] [--port N]
```

## Docker Compose

```bash
cp .env.example .env
docker compose up --build                                               # CPU / any host
docker compose -f docker-compose.yml -f docker-compose.rocm-wsl.yml up --build   # WSL2 + ROCm GPU
```

| Service | URL |
|---|---|
| JupyterLab (token from `JUPYTER_TOKEN`) | http://localhost:8888 |
| Assistant API (`/docs`, `/health`, `/metrics`) | http://localhost:8765 |
| Prometheus | http://localhost:9090 |
| Grafana, "Jupyter AI Assistant" dashboard | http://localhost:3000 |

Lemonade runs on the host. Containers reach it at `host.docker.internal:8000`.

## Monitoring

| Metric | Meaning |
|---|---|
| `assistant_requests_total{action,backend,status}` | Requests and errors |
| `assistant_llm_latency_seconds` | LLM latency histogram (the dashboard shows p50/p95) |
| `assistant_tokens_total{kind}` | Prompt and completion tokens |
| `assistant_completion_tokens_per_second` | Generation throughput |
| `assistant_lemonade_up` | Whether Lemonade answered the last probe |

## Tests

```bash
pytest                      # unit, API, magics, widgets, and the demo notebook end to end (mock)
pytest -m lemonade          # integration test against a running Lemonade Server (skipped otherwise)
```

## Configuration

| Variable | Default |
|---|---|
| `LEMONADE_BASE_URL` | `http://localhost:8000/api/v1` |
| `LEMONADE_API_KEY` | `lemonade` |
| `ASSISTANT_MODEL` | `Qwen3-Coder-30B-A3B-Instruct-GGUF` |
| `ASSISTANT_BACKEND` | `auto` (`lemonade`, `mock`) |
| `ASSISTANT_API_URL` | `http://127.0.0.1:8765` |
| `ASSISTANT_TEMPERATURE` / `ASSISTANT_MAX_TOKENS` | `0.2` / `2048` |
| `ASSISTANT_MAX_CONTEXT_CHARS` / `ASSISTANT_MAX_HISTORY_CELLS` | `12000` / `6` |

## Layout

```
jupyter_ai_assistant/
  magics.py    %ai magics, per-kernel session, failing-cell tracking
  ui.py        ipywidgets: response view, ApprovalBar, AssistantPanel (sidebar)
  context.py   context manager: cells, variables, tracebacks, environment
  executor.py  safety scan + approval-gated ProposalStore
  gpu.py       ROCm / CUDA / CPU detection
  client.py    kernel → API HTTP client
  server.py    FastAPI app, backend selection, /metrics
  prompts.py   prompt builder and code extraction
  llm.py       Lemonade (OpenAI SDK) and mock backends
notebooks/demo.ipynb   scripts/build_demo_notebook.py   tests/   docker/   monitoring/
```
