# Synthetic dataset generation with Lemonade

Generates instruction/response datasets locally with [Lemonade Server](https://lemonade-server.ai)
(OpenAI-compatible API, default `http://localhost:13305/api/v1`). Pure Python standard library — no pip installs.

## Quick start

```powershell
lemonade status                 # server must be running (Lemonade app or `lemonade-server serve`)
python generate.py configs/topics_example.json        # topic-driven dataset
python generate.py configs/documents_example.json     # QA grounded in your own .txt/.md files
```

## Pipeline

| Stage | What happens |
|---|---|
| 1. seeds | **topics**: each seed topic → N subtopics. **documents**: files in `seeds/docs` → ~1800-char passages |
| 2. prompts | one realistic user message per (seed × persona × task type × difficulty) for diversity |
| 3. answers | assistant responses (documents mode: answered only from the passage) |
| 4. judge | LLM-as-judge lists issues and scores 1–10; rows below `min_score` are dropped |
| 5. dedup | `nomic-embed-text` embeddings; near-duplicate instructions (cosine ≥ threshold) removed, best-scored kept |
| 6. export | files below |

Each stage caches to `<output_dir>/_work/*.jsonl`, so a crashed or stopped run resumes. Use `--fresh` to start over.

## Output (`output/<run>/`)

- `dataset_chat.jsonl` — `{"messages": [system, user, assistant]}` (OpenAI / TRL / Unsloth chat format)
- `dataset_alpaca.jsonl` — `{"instruction", "input", "output"}`
- `train.jsonl` / `val.jsonl` — chat-format split (`split.val_fraction`)
- `raw_with_metadata.jsonl` — everything, incl. persona, task type, judge score/issues (also rejected rows)
- `stats.json` — counts, score histogram, distribution by task type / difficulty

In documents mode the passage is included in the exported prompt (`include_context_in_export`, default true),
so the trained model learns to answer *from context*, not to memorise the document.

## Config keys worth changing

- `seed_topics`, `personas`, `task_types`, `difficulties` — these drive diversity more than anything else
- `subtopics_per_topic` × `samples_per_subtopic` × topics = dataset size (documents: chunks × `samples_per_chunk`)
- `models.generator` / `models.judge` — any LLM from `lemonade list`; pull new ones with `lemonade pull <name>`
- `quality.min_score`, `quality.dedup_threshold`
- `concurrency` — parallel requests

CLI overrides: `--samples N --generator X --judge Y --no-judge --concurrency N --output DIR --fresh`.

## Demo video

`demo/lemonade_synthgen_demo.mp4` (+ `.srt`) is a narrated walkthrough: start the server, check its ports,
optional LAN/firewall setup, load models, generate, inspect, stop. To re-make it:

```powershell
python demo\record.py   # Kokoro TTS narration, then runs every step for real from a stopped server
python demo\render.py   # renders the recording + narration to MP4 (needs ffmpeg and Pillow)
```

Edit `demo\scenes.py` to change the commands or the script. The recorder leaves Lemonade **stopped**.

## Tips

- **Use a bigger judge than generator** (e.g. `--judge Qwen3-8B-GGUF` or `Qwen3.5-9B-GGUF`). With the 4B model as
  its own judge, scoring is lenient and misses subtle factual and code bugs. Stages run sequentially, so
  Lemonade only swaps models once per stage.
- `generation.no_think` appends Qwen3's `/no_think` switch for faster output; `<think>` blocks are stripped either way.
- Spot-check `raw_with_metadata.jsonl` before training. For code datasets, consider running the code as an extra filter.
