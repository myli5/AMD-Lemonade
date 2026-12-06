# Dynamic Model Loading & Unloading with Lemonade

A small Python manager that sits in front of [Lemonade Server](https://lemonade-server.ai) and decides
which models stay in memory. It looks at the available memory and at the workload. A narrated demo
runs a real workload against Lemonade and renders the run into an MP4. The narration is also served by
Lemonade, using Kokoro TTS.

## What the manager does (`lemonade_dmm/manager.py`)

| Feature | How |
|---|---|
| Load on demand | `with mgr.use(model):` loads the model if it isn't resident (`POST /api/v1/load`) |
| Memory budget | Estimates each model's footprint (`size × 1.25 + 0.15 GB`, overridable). Before a load it keeps usage ≤ `budget_gb` and system RAM ≥ `reserve_gb` (psutil). |
| Value-per-GB eviction | When room is needed, it evicts the model with the lowest *(decayed demand + recency) / GB*. Small, frequently used models stay; large, rarely used models go first. |
| Slot limits | Respects Lemonade's `max_models` per type (for example, 1 LLM at a time) |
| Workload-aware prefetch | Learns model→model transitions (embed → rerank). It preloads the likely next model in the background, but only if it fits without evicting anything. |
| Background monitor | Unloads models idle longer than `idle_ttl_s`. Sheds models when over budget or when system RAM drops below the reserve. |
| Safe on a shared server | Pinned, in-flight and busy models are never evicted. Models loaded by *other* clients count toward memory but are never evicted, unless `evict_external=True`. |

```python
from lemonade_dmm import LemonadeClient, DynamicModelManager

mgr = DynamicModelManager(LemonadeClient(), budget_gb=16, reserve_gb=4, idle_ttl_s=900)
mgr.start()                                   # background monitor
text, secs, cold = mgr.chat("Qwen3-4B-GGUF", "Hello! /no_think")
vecs, secs, cold = mgr.embed("nomic-embed-text-v1-GGUF", ["some text"])
mgr.listeners.append(lambda ev: print(ev.kind, ev.message))   # observe decisions
```

## Run the narrated demo

Requirements: Lemonade Server running (default `http://localhost:13305/api/v1`; override with
`LEMONADE_BASE_URL` or `--base-url`), `ffmpeg` on PATH, and these models pulled:
`kokoro-v1`, `nomic-embed-text-v1-GGUF`, `jina-reranker-v1-tiny-en-GGUF`, `Qwen3-0.6B-GGUF`,
`Qwen3-4B-GGUF`, `SD-Turbo-GGUF`.

```powershell
pip install -r requirements.txt
python demo.py            # narrates aloud while it runs, then renders the video
python demo.py --silent   # no live audio (the video is still narrated)
python render.py          # re-render the video from output/run.json
```

Options: `--budget 5` (demo budget in GB), `--pressure-budget 1.5`, `--reserve 4`, `--voice af_heart`,
`--no-video`, `--no-restore`. By default the demo reloads, at the end, the models that were loaded before it started.

Outputs in `output/`:
- `lemonade_dynamic_models_demo.mp4`: about 4 minutes, narrated, 1280×720
- `clips/*.wav`: narration clips
- `transcript.md`: the narration script
- `events.json`: every manager decision
- `run.json`: recorded snapshots
- `lemonade.png`: the image SD-Turbo generated in scene 8

## The 12 scenes
1. Introduction and clean slate (narrator pinned)
2. Tight 5 GB budget on a 64 GB machine
3. Cold start vs. warm request (≈1.1 s vs 0.05 s)
4. Learning the embed → rerank pattern
5. Prefetch: reranker preloaded in parallel, so the rerank is warm (≈0.03 s)
6. Chat on demand (Qwen3-0.6B)
7. LLM slot limit: 0.6B swapped for 4B
8. Value-per-GB eviction: 4B evicted to fit SD-Turbo, while the small, frequently used embedding and reranker models stay
9. Workload shift: SD-Turbo evicted, 4B returns
10. Memory pressure: budget 5 → 1.5 GB, monitor sheds the 4B
11. Idle timeout (10 s for the demo)
12. Summary
