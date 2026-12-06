# Automated LLM fine-tuning pipeline for Lemonade

One command takes a raw dataset to a fine-tuned model running in [Lemonade Server](https://lemonade-server.ai), with an evaluation gate:

```
prepare ──► train (LoRA) ──► export (merge + GGUF) ──► deploy (Lemonade) ──► evaluate + gate ──► report
```

| Stage | What it does | Output (`runs/<run_name>/`) |
|---|---|---|
| `prepare` | Loads JSONL/JSON/CSV or `hf:<dataset>`. It normalizes chat, Alpaca, prompt/completion and ShareGPT formats to `messages`, adds a system prompt, validates turn order, de-duplicates, and makes a seeded train/val/test split. | `data/{train,val,test}.jsonl`, `data/stats.json` |
| `train` | LoRA with transformers + PEFT. The loss covers assistant tokens only. It uses bf16/fp16 automatically, early stopping on validation loss, gradient checkpointing, and optional 4-bit QLoRA. | `adapter/`, `train_log_history.json` |
| `export` | Merges the adapter into the base model, then converts it to GGUF with llama.cpp (cloned automatically). Optional `llama-quantize` step. | `merged/`, `gguf/*.gguf` |
| `deploy` | Registers the GGUF with Lemonade (`user.*` model), loads it, and runs a smoke test. | model live in Lemonade |
| `evaluate` | Runs the test split through Lemonade's OpenAI-compatible API for the fine-tuned model and a baseline. Scores exact match, token F1, ROUGE-L, latency and tok/s. If the release gate fails, the model is removed again (rollback). | `eval/results.json`, `eval/predictions.jsonl`, `report.md` |

Every stage records its status and outputs in `runs/<run>/state.json`, so a rerun skips finished stages. If a stage fails, fix the cause and rerun the same command.

## Setup (Windows, AMD Ryzen AI / Radeon)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Install PyTorch for your hardware FIRST:
#    AMD Radeon 8060S / Ryzen AI Max (gfx1151), ROCm on Windows — tested working:
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]==2.15.0+rocm10.2.0"
#    (other AMD GPUs: swap device-gfx1151 for your architecture; see
#     https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)
#    Check: python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
#    CPU only (slow, but works anywhere):
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Install the pipeline
pip install -e ".[train,hub,dev]"

# 3. Start Lemonade Server, then check everything is wired up
ftpipe check -c configs/unit_converter.yaml
```

You also need `git` on PATH, because the export stage clones llama.cpp for its GGUF converter.

## Run it

```powershell
python scripts/make_sample_data.py                 # 800-example unit-conversion demo set
ftpipe run -c configs/unit_converter.yaml          # all stages
ftpipe status -c configs/unit_converter.yaml
```

Useful variations:

```powershell
ftpipe run -c cfg.yaml --to export                 # train + export only, no Lemonade needed
ftpipe run -c cfg.yaml --from deploy --force       # redeploy and re-evaluate an existing model
ftpipe evaluate -c cfg.yaml --force                # re-run just the evaluation
ftpipe run -c cfg.yaml -s train.epochs=1 -s lora.r=8 -s run_name=quick   # override any config key
```

Exit codes: `0` = gate passed, `2` = gate failed, `1` = a stage errored. You can use this in CI or a scheduled job.

After a run that passes, the model can be used like any other Lemonade model:

```powershell
curl http://localhost:13305/v1/chat/completions -H "Content-Type: application/json" `
  -d '{"model":"user.unit-converter","messages":[{"role":"user","content":"Convert 10 km to miles."}]}'
```

## Using your own data

Point `data.source` at a file whose records use any of these formats (detected automatically):

```jsonc
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
{"instruction": "...", "input": "...", "output": "..."}
{"prompt": "...", "completion": "..."}
```

Or use a Hugging Face dataset: `source: hf:yahma/alpaca-cleaned`.

The metrics compare generated text with the reference answer. Exact match suits tasks with one correct answer, as in the demo. For open-ended tasks, use `primary_metric: rouge_l` or `token_f1`.

## Deployment strategies (`lemonade.deploy_strategy`)

| Strategy | How | Notes |
|---|---|---|
| `local_path` (default) | `POST /v1/models/register` with `"source": "local_path"` and the GGUF's absolute path. Falls back to `/v1/pull`. | Tested against Lemonade 2026.49. Nothing is uploaded or copied. |
| `extra_models_dir` | Copies the GGUF into the folder set with `lemonade config set extra_models_dir=...`. The model appears as `extra.<file stem>`. | For Lemonade versions without `local_path`. |
| `huggingface` | Uploads the GGUF to a private HF repo (`lemonade.hf_repo`), then `pull`s it. | Needs `hf auth login`. Use this for sharing or deploying to other machines. |

With `evaluate.baseline_model: auto`, the untuned base model is converted with identical quantization and deployed temporarily as `<model_name>-base`. This gives a direct before/after comparison, and the baseline is removed when evaluation finishes. You can also name any installed Lemonade model, or set `null` to skip the baseline.

## Notes

- **Older Lemonade:** the client tries `/v1` first and then falls back to the older `/api/v1` paths. Releases before the port change used `base_url: http://localhost:8000`.
- **Reasoning models:** `lemonade.enable_thinking: false` (the default) disables thinking for smoke tests and evaluation, so the token budget goes to the answer.
- **Choice of base model:** it must be a Hugging Face transformers chat model with a chat template that llama.cpp can convert. Qwen2.5/Qwen3, Llama 3.x, Phi, Gemma and Mistral families work.
- **Memory:** the merge runs on CPU in fp16, so it needs roughly 2× the model size in RAM.

## Demo video

`demo/ftpipe_demo.mp4` is a narrated walkthrough (3 min 14 s, 1080p) of a real run. To regenerate it after any run:

```powershell
pip install pillow                     # plus ffmpeg on PATH
ftpipe run -c configs/unit_converter.yaml -s run_name=demo *> runs/demo/console.log
python demo/make_demo_video.py --run runs/demo -s run_name=demo
```

All numbers, logs and charts come from that run's own files. The narration is synthesized by Kokoro through Lemonade (`/v1/audio/speech`). If the model passes the evaluation gate, the video ends with a live query to it instead of the rollback scene.

## Layout

```
configs/                 pipeline configs (YAML)
scripts/make_sample_data.py
src/ftpipe/
  cli.py pipeline.py     CLI and resumable stage orchestration
  data.py                stage 1: dataset prep
  train.py               stage 2: LoRA training
  export.py              stage 3: merge + GGUF
  deploy.py lemonade.py  stage 4: Lemonade API client + deployment
  evaluate.py metrics.py stage 5: evaluation, gate, rollback, report
tests/                   unit tests (no GPU / server needed)
```
