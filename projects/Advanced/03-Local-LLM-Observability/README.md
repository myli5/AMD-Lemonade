# Local LLM Observability: Lemonade + Prometheus + Grafana

Monitor a local [Lemonade](https://lemonade-server.ai) server on Windows: **tokens/sec, latency (TTFT, end-to-end, inter-token), memory and GPU utilization**, per model.

![dashboard](docs/dashboard.png)

```
 your app ──► llmobs proxy :13306 ──► Lemonade :13305 ──► llama-server / koko / ...
                   │  (latency histograms)        │ /metrics (native)
                   ▼                              ▼
             llmobs :9877/metrics ◄── Windows GPU counters, psutil
                   │                              │
                   └────────► Prometheus :9090 ◄──┘ ──► Grafana :3000
```

| Source | What it provides |
|---|---|
| **Lemonade `/metrics`** (built in) | per-model last tokens/sec and TTFT, token and request counters, llama.cpp decode/prefill counters, queue depth, system CPU/RAM/GPU/VRAM/NPU |
| **`exporter/llmobs.py`** (this repo) | **histograms** of TTFT, end-to-end latency, decode/prefill tok/s, inter-token latency (via the measuring proxy and the synthetic probe); **GPU utilization per engine and per model process**, GPU dedicated/shared memory per adapter and per model, RAM/CPU per model process |

Lemonade's own metrics only hold the *latest* TTFT/tok/s. The proxy turns every request into histogram samples, so you get p50/p95/p99.

## Quick start (Windows, no Docker needed)

```powershell
# 1. Lemonade must be running (default port 13305)
lemonade status

# 2. one-time: Python venv + native Prometheus 3.16 and Grafana 13.3 into .tools\
.\scripts\setup.ps1

# 3. start exporter + Prometheus + Grafana (background; logs in .\logs)
.\scripts\start.ps1

# 4. optional: generate traffic so latency panels fill in
.venv\Scripts\python scripts\loadgen.py --requests 30 --concurrency 2
```

Open **http://127.0.0.1:3000/d/local-llm-observability**. Anonymous users get read-only access; log in as `admin` / `admin` to edit.
Stop everything with `.\scripts\stop.ps1`. Lemonade is left running.

> If PowerShell blocks the scripts: `powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1`

## Getting latency histograms for your own apps

Point any OpenAI-compatible client at the proxy instead of Lemonade:

```python
client = OpenAI(base_url="http://127.0.0.1:13306/api/v1", api_key="lemonade")
```

The proxy forwards every request unchanged (streaming included). For chat/completions it records TTFT from the first content token on the wire. It reads decode and prefill speed from llama.cpp's `timings` block, and token counts from `usage`. Requests sent straight to `:13305` still appear in the Lemonade-native panels, but not in the histograms.

**Synthetic probe:** every 60 s the exporter sends a tiny streaming request (32 tokens) to the LLM that is *already loaded*. This keeps latency visible when there is no traffic. It never loads a model, and it skips a round when Lemonade is busy. The dashboard's **Traffic** filter separates `proxy` from `probe` traffic. Disable it with `.\scripts\start.ps1 -ProbeInterval 0`.

## Configuration

`start.ps1` parameters: `-LemonadeUrl`, `-ProbeInterval`, `-ProbeModel`. For the exporter alone, use `python exporter\llmobs.py --help` or environment variables:

| Env var | Default | |
|---|---|---|
| `LEMONADE_URL` | `http://127.0.0.1:13305` | upstream Lemonade |
| `LLMOBS_METRICS_PORT` | `9877` | exporter `/metrics` |
| `LLMOBS_PROXY_PORT` | `13306` | measuring proxy (`0` = off) |
| `LLMOBS_PROBE_INTERVAL` | `60` | seconds (`0` = off) |
| `LLMOBS_PROBE_MODEL` | loaded LLM | model to probe |
| `LLMOBS_GPU_LUID` | auto | pin the "primary" GPU adapter (auto = the adapter Lemonade's processes use most) |
| `LLMOBS_BIND` | `127.0.0.1` | set `0.0.0.0` only if Prometheus runs elsewhere |

## Metrics reference (llmobs)

| Metric | Type | Labels |
|---|---|---|
| `llmobs_time_to_first_token_seconds` | histogram | source, model |
| `llmobs_request_duration_seconds` | histogram | source, model, endpoint, stream |
| `llmobs_decode_tokens_per_second`, `llmobs_prefill_tokens_per_second` | histogram | source, model |
| `llmobs_inter_token_latency_seconds` | histogram | source, model |
| `llmobs_requests_total` | counter | source, model, endpoint, status |
| `llmobs_prompt_tokens_total`, `llmobs_output_tokens_total`, `llmobs_cached_prompt_tokens_total` | counter | source, model |
| `llmobs_inflight_requests` | gauge | source |
| `llmobs_gpu_utilization_percent` / `llmobs_gpu_engine_utilization_percent` | gauge | luid (, engtype) |
| `llmobs_gpu_primary` | gauge | luid |
| `llmobs_gpu_adapter_memory_bytes` | gauge | luid, kind=dedicated/shared |
| `llmobs_process_gpu_utilization_percent`, `llmobs_process_gpu_memory_bytes` | gauge | pid, process, model, model_type, … |
| `llmobs_process_memory_bytes`, `llmobs_process_cpu_percent` | gauge | pid, process, model, model_type (, kind) |
| `llmobs_host_memory_bytes`, `llmobs_host_cpu_percent` | gauge | state |

Recording rules and alerts live in `prometheus/rules/llm.yml`:

- **Recording rules:** `llmobs:ttft_seconds:p95_5m`, `lemonade:decode_tokens_per_second:avg1m`, and others.
- **Alerts:** LemonadeDown, SlowTimeToFirstToken (p95 > 2 s), LowDecodeThroughput (< 10 tok/s), LLMRequestErrors, SyntheticProbeFailing, HostMemoryPressure, GPUSaturated.

Firing alerts show at the bottom of the dashboard and at http://127.0.0.1:9090/alerts. No Alertmanager is configured.

## Narrated demo video

`demo/out/local-llm-observability-demo.mp4` (with a `.srt` caption file) walks through the whole flow:

- starting the stack and checking every listening port;
- Lemonade's `/metrics`, the proxy, and the exporter;
- Prometheus targets, rules and alerts;
- each row of the Grafana dashboard under live load.

To regenerate it:

```powershell
.venv\Scripts\python -m pip install playwright      # once; uses your installed Microsoft Edge
.venv\Scripts\python demo\make_demo.py              # restarts the stack, records, renders (~6 min)
.venv\Scripts\python demo\make_demo.py --only overview,latency --out demo\build\test.mp4   # quick test
```

How it is made:

- The narration is spoken by the **Kokoro TTS model on the same Lemonade server**, one clip per sentence.
- Each clip is placed at the exact moment its caption appears.
- Frames come from Edge's DevTools screencast; ffmpeg muxes frames and audio into the MP4.

## Notes

- **GPU numbers** come from the Windows `GPU Engine` and `GPU Adapter/Process Memory` performance counters, the same source Task Manager uses. They are vendor-neutral (AMD/NVIDIA/Intel). On an iGPU with unified memory (for example the Radeon 8060S), model weights mostly count as *shared* GPU memory.
- **Editing the dashboard:** change `grafana/build_dashboard.py`, then run `.venv\Scripts\python grafana\build_dashboard.py`. Grafana reloads the file within 30 s.
- **Data locations:** Prometheus data is in `data/prometheus` (15-day retention); Grafana's database is in `data/grafana`.
