# Intelligent Model Router

A FastAPI service that sits in front of [Lemonade Server](https://lemonade-server.ai) and sends each chat
request to a local model sized for the task: a tiny model for greetings and lookups, a mid-size model
for everyday tasks, and the largest model for multi-step reasoning, math and debugging.

It speaks the OpenAI Chat Completions API, so any OpenAI client can use it by changing `base_url`.

```
client --> router :8080 --classify--> simple  -> Qwen3-0.6B-GGUF
           /v1/chat/completions       medium  -> Qwen3-4B-GGUF
                                      complex -> Qwen3-8B-GGUF   --> Lemonade :13305
```

## Quick start

```powershell
# 1. Lemonade: install from https://lemonade-server.ai and start Lemonade Server, then pull models
lemonade status                  # confirms the server is running (default port 13305)
lemonade pull Qwen3-0.6B-GGUF    # simple tier
lemonade pull Qwen3-4B-GGUF      # medium tier + borderline-request grader
lemonade pull Qwen3-8B-GGUF      # complex tier (or keep any other large chat model you have)

# 2. Router
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python main.py          # http://127.0.0.1:8080, docs at /docs
```

Any models work; list yours in `config.yaml` under each tier (see `lemonade list --downloaded`).

## Demo video

`demo/output/router-demo.mp4` is a narrated walkthrough. Every command and answer in it was recorded live
against this router and Lemonade, and the narration was spoken by Lemonade's Kokoro text-to-speech model. To rebuild it:

```powershell
.\.venv\Scripts\pip install pillow openai     # plus ffmpeg on PATH
.\.venv\Scripts\python demo\make_demo.py       # --reuse skips the live capture
```

`demo\ask.py` is the small CLI used in the video: `python demo\ask.py --route "..."`, `--stream`, `--tiers`, `--stats`.

## Using it

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")

r = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "hi!"}])
print(r.model)  # the model the router picked; full routing details are in r.x_router
```

| `model` value                          | Behaviour                                         |
|----------------------------------------|---------------------------------------------------|
| `auto` (or omitted)                    | Classify and route                                |
| `router/simple`, `simple`, ...         | Force a tier (fallbacks still apply)              |
| any other name, e.g. `Qwen3-8B-GGUF`   | Pass straight through to that model, no routing   |

You can also force a tier with an `X-Router-Tier: complex` header. Streaming (`stream: true`) is supported.

Every response carries `X-Router-Tier`, `X-Router-Model`, `X-Router-Score`, `X-Router-Method` and
`X-Router-Attempts` headers. Non-streaming responses also include an `x_router` field with the reasons.

### Endpoints

| Endpoint                     | Purpose                                                             |
|------------------------------|---------------------------------------------------------------------|
| `POST /v1/chat/completions`  | OpenAI-compatible chat, routed                                      |
| `POST /v1/route`             | Dry run: shows tier, score, reasons and candidate models; generates nothing |
| `GET  /v1/models`            | `auto`, the `router/<tier>` aliases, and the models installed in Lemonade |
| `GET  /v1/tiers`             | Tier config, with whether each model is installed                   |
| `GET  /stats`                | Requests per tier/model, fallbacks, errors, average latency         |
| `GET  /health`               | Router and Lemonade health                                          |

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8080/v1/route -ContentType application/json `
  -Body '{"messages":[{"role":"user","content":"Debug this traceback step by step"}]}'
```

## How classification works

`router/classifier.py` scores the conversation from 0 to 1 using signals from the last user message:
length, reasoning vocabulary (*why, prove, trade-offs, design, debug, step by step*...), generation
verbs (*write, explain, summarize*...), code and language names, math, numbered/multi-step instructions,
several questions in one prompt, conversation depth and total context size. Greetings and short lookups
are scored down. The score falls into the first tier whose `max_score` it doesn't exceed.

`classifier.mode` in `config.yaml`:

- `heuristic`: rules only, adds no latency.
- `hybrid` (default): rules, but when the score is within `ambiguity_margin` of a tier boundary, the
  smallest available model is asked to pick the tier. `<think>` output is stripped.
- `llm`: ask the small model every time.

If the grader fails or answers nonsense, the heuristic result is used.

## Fallbacks

Each tier lists models in preference order. Models that Lemonade doesn't report as installed are skipped.
If a model fails, the router tries the tier's next model, then **higher** tiers (so a request is never
quietly downgraded while a stronger model works), then lower tiers. Streaming falls back the same way
until the first byte is sent. If Lemonade itself is unreachable, it stops at the first attempt and returns a 502 that says so.
Set `routing.fallback_across_tiers: false` to stay within the chosen tier.

## Configuration

`config.yaml` holds the settings. These environment variables override it:

| Variable                         | Example                                  |
|----------------------------------|------------------------------------------|
| `ROUTER_CONFIG`                  | path to another config file              |
| `LEMONADE_BASE_URL`              | `http://localhost:13305/api/v1` (older Lemonade: port 8000)           |
| `LEMONADE_API_KEY`               | `lemonade`                               |
| `ROUTER_CLASSIFIER_MODE`         | `heuristic` / `hybrid` / `llm`           |
| `ROUTER_TIER_<NAME>_MODELS`      | `ROUTER_TIER_COMPLEX_MODELS=Qwen3-14B-GGUF,Qwen3-8B-GGUF` |
| `ROUTER_HOST`, `ROUTER_PORT`     | `127.0.0.1`, `8080`                      |
| `LOG_LEVEL`                      | `INFO`                                   |

`model_options` sets default request parameters per model, and anything the client sends overrides them. The shipped
config uses it to turn off Qwen3's thinking on the simple and medium tiers
(`chat_template_kwargs: {enable_thinking: false}`). Otherwise the thinking can use up a small `max_tokens`
budget and the answer comes back empty.

Lemonade keeps one chat model in memory by default, so switching between tiers reloads a model (a few seconds).
If you have the memory, raise Lemonade's limit on loaded chat models (`lemonade config`) so tier switches don't reload.

You can add, rename or remove tiers. They're ordered by `max_score`, and the top tier must have `max_score: 1.0`.

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

The tests use a mocked Lemonade, so they don't need a running server or downloaded models.

## Layout

```
main.py               entry point (uvicorn)
config.yaml           tiers, models, classifier and routing settings
router/config.py      settings loading + env overrides
router/classifier.py  complexity scoring + optional LLM grader
router/routing.py     candidate ordering / fallback, stats
router/lemonade.py    async Lemonade client (chat, streaming, models, health)
router/app.py         FastAPI endpoints
tests/                pytest suite with a fake Lemonade
```
