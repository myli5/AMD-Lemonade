# GPU-Accelerated Monte Carlo Simulation Engine

**JAX + Lemonade + AMD ROCm**

A Monte Carlo engine written in pure JAX. XLA compiles it into fused kernels, so the same Python
runs on an **AMD GPU through ROCm/HIP**, on any other XLA device, or on CPU. A local
**AMD Lemonade Server** turns the results into plain-language risk commentary with an on-device LLM,
and also voices the demo video through its Kokoro text-to-speech model.

▶ **Narrated demo:** [`video/Advanced-jax-gpu-accelerated-monte-carlo-demo.mp4`](video/Advanced-jax-gpu-accelerated-monte-carlo-demo.mp4) ([YouTube](https://youtu.be/-6fhuMU7UTw)) (≈4 min, 4K 3840×2160, English subtitle track),
plus its [script](demo/output/narration_script.md), [subtitles](demo/output/demo.srt) and [raw results](demo/output/results.json).
`python demo/make_video.py` rebuilds it from a live run as `demo/output/demo.mp4` (`--resolution 720p|1080p|4k`, default 4k).

## What's inside

| Model | Technique | JAX features |
|---|---|---|
| π estimation (warm-up) | hit-or-miss sampling | `lax.scan` streaming batches |
| European call / put | exact terminal sampling, antithetic variates, standard error | `jit`, static batch plan |
| Greeks (Δ, vega, ρ) | **pathwise derivatives through the simulation** | `jax.grad` over the whole pricer |
| Asian (arithmetic-average) call | 252-step GBM paths | `cumsum` paths inside `scan` |
| Portfolio VaR / CVaR | 4 correlated assets via Cholesky, 10-day horizon | `linalg.cholesky`, on-device histogram |
| Benchmark | NumPy vs JAX running the same algorithm | `block_until_ready` timing |

Memory stays flat at any path count: paths stream through `lax.scan` in fixed batches, and only
running sums leave the device.

## Results from the recorded run

Measured on an AMD Ryzen AI Max machine (Radeon 8060S) on **native Windows, where JAX uses its CPU
backend** (see *ROCm* below). 16.8 M paths:

| | Monte Carlo | Analytic |
|---|---|---|
| European call (S=100, K=105, σ=20 %, r=3 %, T=1) | 7.1338 ± 0.0025 | 7.1281 (Black-Scholes) |
| Delta / Vega / Rho via `jax.grad` | 0.5023 / 39.87 / 43.11 | 0.5024 / 39.89 / 43.11 |
| 10-day 99 % VaR / CVaR on a $9 M portfolio | $400 K / $458 K | – |
| Throughput at 67 M paths | **≈320 M paths/s, 5.4× NumPy** (5–7× across sizes) | – |

Exact numbers vary slightly from run to run; see `demo/output/results.json`.

## Quick start

```bash
pip install -e ".[demo,test]"      # CPU / any XLA backend
python -m mc_engine backend        # which device JAX sees
python -m mc_engine all            # run every model, print JSON
python -m mc_engine explain        # + Lemonade AI analyst commentary
python -m mc_engine bench          # NumPy vs JAX throughput
pytest                             # 8 accuracy tests (Black-Scholes, parity, Greeks, VaR)
```

```python
import jax
from mc_engine import price_european, mc_greeks

res = price_european(jax.random.key(0), s0=100., k=105., r=0.03, sigma=0.2, T=1., n_paths=1 << 24)
print(res.price, res.stderr, res.ci95())
print(mc_greeks(jax.random.key(1), 100., 105., 0.03, 0.2, 1.))
```

## Running on an AMD GPU (ROCm)

JAX's ROCm wheels are **Linux-only**. Use either:

* **Docker** (Linux host, or WSL2 with the AMD GPU exposed):
  ```bash
  docker compose -f docker/docker-compose.yml run mc          # python -m mc_engine all
  docker compose -f docker/docker-compose.yml run mc bench
  ```
  It builds from `rocm/jax` and passes through `/dev/kfd` and `/dev/dri`. Some consumer or
  integrated Radeon GPUs need `HSA_OVERRIDE_GFX_VERSION` (for example `11.0.0`).
* **Bare-metal Linux:** `pip install "jax[rocm]"`, then use the same commands.

`python -m mc_engine backend` should print `AMD ROCm GPU · …`. The engine has no code paths
specific to ROCm.

## Lemonade integration

[`mc_engine/lemonade.py`](mc_engine/lemonade.py) calls Lemonade's OpenAI-compatible API:

* `POST /api/v1/chat/completions`: the engine's results JSON goes to a local LLM
  (default `Qwen3-4B-Instruct-2507-GGUF`), which replies as a concise risk analyst.
* `POST /api/v1/audio/speech`: Kokoro TTS (`kokoro-v1`) voices every scene of the demo.

| Env var | Default |
|---|---|
| `LEMONADE_BASE_URL` | `http://127.0.0.1:13305/api/v1` |
| `LEMONADE_MODEL` | `Qwen3-4B-Instruct-2507-GGUF` |
| `LEMONADE_TTS_MODEL` / `LEMONADE_TTS_VOICE` | `kokoro-v1` / `am_michael` |

Everything stays on the machine. If Lemonade's TTS fails, the video builder falls back to
`edge-tts`, which is a cloud service, and records the fallback in `results.json` → `tts_engine`.

## How the demo video is built

`demo/make_video.py`:
1. runs the engine for real
2. sends the results to the Lemonade LLM
3. writes narration for each scene; the numbers come from the run, and the analyst scene reads the LLM's own words
4. synthesizes each line with Lemonade Kokoro
5. renders animated matplotlib scenes timed to each voice track
6. encodes with ffmpeg, then concatenates and adds a soft subtitle track

Requires `ffmpeg` on PATH. `--quick` uses fewer paths and builds faster.

## Layout

```
mc_engine/   backend.py (device detection) · models.py (kernels) · benchmark.py · lemonade.py · __main__.py (CLI)
demo/        make_video.py → output/demo.mp4, demo.srt, narration_script.md, results.json
docker/      Dockerfile + docker-compose.yml for rocm/jax
tests/       accuracy tests
```
