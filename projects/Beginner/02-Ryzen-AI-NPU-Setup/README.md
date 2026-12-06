# AMD Hybrid NPU + iGPU AI Pipeline

A heterogeneous on-device AI pipeline for AMD Ryzen AI PCs. Every stage runs on
the engine that suits it, and the pipeline measures what each stage costs.

```
images ──► NPU: vision classify ──► iGPU: cross-check + batch ──► LLM: reason over results
           ONNX Runtime +            ONNX Runtime +                  Lemonade Server
           Vitis AI EP               DirectML EP                     (OpenAI-compatible API)
                    └──────────── telemetry: latency · memory · utilisation · power ────────────┘
```

1. **NPU stage.** An ImageNet classifier (ResNet-50 by default) runs on the Ryzen AI NPU
   through `VitisAIExecutionProvider`. This is the low-power, per-image latency path.
2. **iGPU stage.** The same model runs batched on the Radeon iGPU via `DmlExecutionProvider`.
   It measures throughput and cross-checks the NPU's top-1 predictions (NPU BF16/INT8 vs iGPU FP32).
3. **LLM stage.** The results go to a local LLM served by [Lemonade](https://lemonade-server.ai).
   The LLM describes each image and flags low-confidence results and device disagreements.
   Depending on the model's recipe, the LLM itself runs on the iGPU (llama.cpp), the NPU (FLM / OGA)
   or both (OGA hybrid).
4. **Telemetry.** Sampled every 200 ms for the whole run and cut per stage.
5. **Display.** A live terminal view while the pipeline runs, a summary at the end, and a
   self-contained HTML report with the pipeline diagram, KPIs and time-series charts.

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[directml,dev]"
.\.venv\Scripts\hybrid-ai models        # ResNet-50 / MobileNetV2 ONNX, ImageNet labels, 3 sample images
.\.venv\Scripts\hybrid-ai devices       # what was found: NPU, iGPU, EPs, Lemonade, telemetry sources
.\.venv\Scripts\hybrid-ai run --open    # run the pipeline, open the HTML report
```

Without Ryzen AI Software installed, the NPU stage **falls back to the CPU and says so**:
it is marked "fell back" in yellow in every view. Use `--strict` to fail instead.

## Running the NPU stage on the NPU (Ryzen AI Software 1.9)

**Video walkthrough:** `docs/video/out/ryzen-ai-npu-setup.mp4` is a 6-minute narrated video
with subtitles and chapters. It covers every step from a clean machine to a `--strict` run, using
commands and outputs captured from a real install. The transcript is in
`docs/video/out/ryzen-ai-npu-setup.md`, and every step is a script in `docs/video/steps/`.

1. **Prerequisites:** Windows 11 build ≥ 26100, the NPU driver (check with
   `C:\Windows\System32\AMD\xrt-smi.exe examine`), Python, and CMake ≥ 3.26
   (`winget install --id Kitware.CMake --scope user`).
2. **Download** `https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen-ai-1.9.0-msi.zip`
   (6.6 GB, public), then extract it and check the MSI's AMD signature (`docs/video/steps/04-verify-installer.ps1`).
3. **Install** as admin:
   `msiexec /i ryzen-ai-1.9.0.msi /l*v install.log`. Version 1.9 installs the SDK to
   `C:\Program Files\RyzenAI\1.9.0` and creates a **Python 3.12 venv** (not a conda env) at
   `C:\Program Files\RyzenAI\ryzen-ai-1.9.0`. Its onnxruntime 1.30 has the Vitis AI, DirectML and CPU EPs.
4. **Verify:** set `RYZEN_AI_INSTALLATION_PATH=C:\Program Files\RyzenAI\1.9.0` and run
   `quicktest\quicktest.py` with that venv's Python. Look for "Actually running on NPU" and "Test Finished".
5. **Run this project as-is.** The installer's venv is read-only for normal users, so nothing is
   installed into it. With `[npu] python = "auto"` (the default), the NPU stage runs as a worker
   process using the Ryzen AI venv's Python, and the orchestrator and iGPU stage stay in this
   project's `.venv`. `hybrid-ai devices` shows both onnxruntime builds.
   ```powershell
   .\.venv\Scripts\hybrid-ai run --strict
   ```

Measured on a Ryzen AI Max+ 395 (Strix Halo) with this setup: the FP32 ResNet-50 runs on the NPU at
**6.1 ms p50 / 165 img/s** with all 122 of 122 graph nodes in the NPU partition. The CPU fallback
managed 10 ms / 82 img/s, and DirectML on the iGPU 553 img/s at batch 8.

**First-run compile:** the first NPU run compiles the model, which took 7.5–17 minutes here. The
result is cached in `cache/vitisai/<cache_key>` (`enable_cache_file_io_in_mem = "0"`), and after
that the session starts in about 0.7 s. Compile time is reported as session init. The report and
telemetry cut each ONNX stage into *compile* and *inference* windows, so NPU utilisation and power
are measured over inference only.

**NPU offload** is read from the Vitis AI cache: `context.json` lists the nodes in each NPU
partition and `original_graph_nodes.json` the whole graph. This works for cached runs too.

For INT8 models (AMD Quark), point `[npu] model` at the quantized model. On STX/KRK, do **not**
set `xclbin`. If the orchestrator's own onnxruntime already has the Vitis AI EP, `"auto"` runs the
stage in-process instead.

## Lemonade

`base_url = "auto"` finds a running Lemonade Server: it checks the ports the `LemonadeServer`
process listens on, then 13305 (current default) and 8000 (older default). Model choice, in order:

1. `[llm] model` / `--llm-model`
2. a chat LLM that is already loaded
3. the smallest downloaded chat model without the `reasoning` label (thinking tokens would use up `max_tokens`)

TTS, embedding, reranking and image models are never picked. A model that isn't loaded yet is
loaded explicitly first, so load time (`load_s`) is kept out of time-to-first-token. Once loaded,
the backend PID Lemonade reports is pinned for memory and utilisation attribution. If no
Lemonade server is running, the LLM stage is skipped (or fails under `--strict`).

## What is measured

| Metric | Source | Notes |
|---|---|---|
| Latency mean / p50 / p90 / p99 | `perf_counter` around `session.run` | after warmup; per batch on the iGPU |
| Throughput | images / mean latency | img/s |
| Session init / compile | session creation time | includes NPU compile on a cold cache |
| Preprocess / postprocess | CPU timing | per image |
| LLM TTFT, decode tok/s | client-side SSE timing | plus Lemonade's `GET /stats` server numbers in the JSON |
| Pipeline RSS | psutil | orchestrator + stage workers |
| LLM server RSS | psutil | Lemonade router + the model's backend process |
| NPU / iGPU utilisation | Windows `\GPU Engine(*)\Utilization Percentage` (PDH via ctypes) | "this pipeline" (attributed by PID) and "all processes" |
| NPU / iGPU memory | `\GPU Adapter Memory(*)` | shared / dedicated |
| Platform power | `\Power Meter(*)\Power` (Energy Metering Interface) | system-wide, coarse update rate |
| SoC package power | `\Energy Meter(RAPL_Package0_PKG)\Power` | system-wide |
| Energy per stage | trapezoid ∫P dt over the stage window | plus "above idle", using a 2 s idle baseline taken before the run |

The NPU is identified among the Windows adapters as the compute-only (MCDM) adapter: Compute
engines, no 3D engine. The iGPU is the adapter with a 3D engine and the richest engine set.
Metrics that aren't available on a machine are shown as **n/a**, never as 0.

The platform Power Meter sometimes stops reporting and reads 0 W. That was seen on this laptop
after a power-state change. A 0 W reading is recorded as n/a, and energy falls back to the SoC
package (RAPL) meter, labelled as such in every view.

Power counters are system-wide. With other work running on the machine, compare "above idle"
energy between runs rather than reading absolute values.

## Commands

```
hybrid-ai devices [--json]
hybrid-ai models [--force]
hybrid-ai run [--images PATH ...] [--iterations N] [--strict]
              [--no-npu] [--no-igpu] [--no-llm]
              [--llm-model ID] [--lemonade-url URL]
              [--npu-python EXE] [--igpu-python EXE] [--plain] [--open]
hybrid-ai report results/run-*.json [--out FILE] [--open]
hybrid-ai -c my.toml run          # alternative config
```

Each run writes `results/run-<timestamp>.json` (all stage results and every telemetry sample)
and `results/run-<timestamp>.html`.

## Layout

```
configs/default.toml        all knobs, commented
hybrid_pipeline/
  cli.py                    commands
  pipeline.py               orchestration, cross-check, LLM prompt
  onnx_stage.py             ONNX Runtime classification stage (NPU and iGPU)
  worker.py                 out-of-process stage host (other interpreter / env)
  lemonade.py               Lemonade client: discovery, model choice, load, SSE streaming
  telemetry.py              background sampler + per-stage window stats / energy
  winperf.py                Windows PDH counters via ctypes (GPU engines, adapter memory, power)
  devices.py                hardware / EP / Lemonade discovery
  display.py                Rich live view and summary
  report.py                 self-contained HTML report (inline SVG, no dependencies)
tests/                      unit tests + fake Lemonade SSE server
```

## Tests

```powershell
.\.venv\Scripts\python -m pytest
```
