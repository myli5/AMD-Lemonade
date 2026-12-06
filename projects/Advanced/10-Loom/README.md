# Loom: a local agent harness

Loom takes a complex task, breaks it into subtasks, carries each one out with local tools, checks its own work, and delivers a final result. Every model call runs locally on **Lemonade Server** (Ryzen AI Max+ 395 / Radeon 8060S), and no data leaves the machine.

```
task â”€â”€â–º PLAN (JSON, schema-constrained)
          â”‚
          â–¼  for each subtask   (context: task, finished-subtask notes, files, live DuckDB schema, playbook)
        ACT  â”€â”€ tool loop: list/read/write/edit files Â· inspect_csv Â· run_python Â· run_sql
          â”‚                describe_database Â· build_html_report Â· MCP tools
          â–¼
        VERIFY â”€â”€ deterministic checks + LLM reviewer (judges the final state, sees the files)
          â”œâ”€â”€ fail â†’ retry the subtask with the concrete issues fed back (max_attempts)
          â–¼
        FINAL CHECK of all declared outputs â”€â”€â–º SUMMARY (summary.md) + deliverables
```

### How Loom checks its work

The deterministic checks decide pass or fail, and the reviewer can only add issues:

| Output | Check |
|---|---|
| `*.py` | the script was run with `run_python` and its last run exited 0 |
| `*.csv` | loads and is not empty. Files named `*clean*` are re-profiled and fail if any of these remain: duplicate rows or keys, case/whitespace variants, malformed emails, future dates, zero or negative quantities/prices |
| `*.duckdb` | has tables with rows |
| `*.sql` | every `SELECT` in it runs against the workspace database |
| `*.html` | parses, has content, and contains no failed queries. A Loom-rendered report must contain data tables |

### Built for small local models

These were all found by running Qwen3-4B on the demo, and each one is covered by a test:

- **Runaway reasoning**: thinking turns are capped (`think_budget`). If a turn hits the cap, it is redone without thinking, and thinking stays off for the rest of that attempt.
- **Truncated or malformed tool calls** are never echoed back into the history. llama-server re-parses the history and would otherwise return HTTP 500 for every later request. An LLM error fails one attempt, not the run.
- **Error loops**: failed scripts return a condensed traceback (the script's own frames plus the error). Syntax errors show the real source line with `repr`, because Python hides indentation mistakes. `edit_file` lets the model fix one line, and a failed match shows the closest real lines. After the same error occurs 4 times, the attempt ends and a fresh one starts.
- **Backslashes** in model-written code are mangled by tool-call JSON parsing, so prompts and playbooks steer toward `[.]`/`[0-9]` and `regex=False`.
- **Playbooks** (`loom/playbooks.py`, or your own in `<workspace>/.loom/playbooks/*.md` with a first line `keywords: a, b`) inject a short checklist into matching subtasks.
- **The report** comes from `build_html_report(..., sql_file="analytics.sql")`: each `-- name:` query becomes a section with a table, plus a bar chart for label/number results.

## Setup

```powershell
cd loom
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[api,dashboard,dev]"
```

Lemonade must be running (`http://localhost:13305`) with a tool-calling chat model. The default is `Qwen3-4B-GGUF`. Any model with the `tool-calling` label works; larger models plan and code better:

```powershell
$env:LOOM_MODEL = "Qwen3-4B-GGUF"                       # or pass --model
$env:LOOM_BASE_URL = "http://localhost:13305/api/v1"    # any OpenAI-compatible endpoint
```

## Use

```powershell
# Demo: generates a deliberately messy customer_orders.csv, then runs the task below
.\.venv\Scripts\loom demo -w workspace

# Any task, in any project folder
.\.venv\Scripts\loom run "Analyze the customer_orders.csv file, identify data-quality problems, clean the data, create a DuckDB database, generate SQL analytics, and produce an HTML report." -w workspace

.\.venv\Scripts\loom plan "<task>" -w workspace --out plan.json   # just decompose; edit the plan if you like
.\.venv\Scripts\loom run "<task>" -w workspace --plan plan.json   # execute a fixed plan
.\.venv\Scripts\loom tools -w workspace [--mcp-config mcp.json]   # list tools
```

Useful flags: `--model`, `--max-steps 16` (tool turns per attempt), `--max-attempts 3`, `--no-review` (file checks only), `--no-think` (no reasoning on executor turns; faster), `-v` (print tool outputs and model text).

**Model choice.** With the default Qwen3-4B, the latest demo run passed all 5 subtasks in 17 minutes (36 LLM calls). An independent audit of that run found 621 → 577 rows, no duplicates, 6 countries, 5 statuses, and no invalid quantities, prices or dates. The cleaning step needed a second attempt, driven by the verifier's residual-data check. The run just before it ended "partial" (4/5 subtasks), so with a 4B model, expect the verifier and retries to do real work. A 128 GB Ryzen AI Max+ 395 runs much stronger MoE models at similar speed. Two from Lemonade's catalog are `Qwen3-Coder-30B-A3B-Instruct-GGUF` (18.6 GB) and `Qwen3-30B-A3B-Instruct-2507-GGUF` (17.4 GB). Pull one in Lemonade and pass `--model`.

Note: Lemonade also has an inference backend called `loom` (the `*-Loom` models). It is unrelated to this harness, and those models work with it like any other.

Every run is recorded in `<workspace>/.loom/runs/<run_id>/`:

| File | Contents |
|---|---|
| `state.json` | the plan, the status of each subtask with its summary and issues, deliverables, LLM token stats |
| `events.jsonl` | the full trace: every LLM turn, tool call and output, check, review and retry |
| `summary.md` | the final summary for the user |

## The demo task

The generated `customer_orders.csv` (621 rows) contains seeded problems: 15 exact duplicate rows, 6 order IDs reused with conflicting data, missing and malformed emails, zero or negative quantities, missing prices and `$`-formatted prices, mixed date formats, invalid and future dates, country spelling and case variants (`USA`, `uk`, ` Canada `), status typos, and stray whitespace.

Loom then produces, in the workspace, files such as `data_quality_findings.md`, `clean_orders.py`, `customer_orders_clean.csv`, `analytics.duckdb`, `analytics.sql` and the deliverable `report.html`. The planner chooses the exact names, and you can pin them with `--plan`.

`build_html_report` handles report layout deterministically. The model writes the words and the SQL, and Loom runs the queries and renders tables and bar charts with light and dark styling. This keeps the deliverable clean even with a 4B model.

## MCP

**Use external MCP servers as tools.** Write a Claude-Desktop-style config and pass `--mcp-config`. The servers' tools appear to the agent as `<server>__<tool>`.

```json
{"mcpServers": {
  "fs":    {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/data"]},
  "fetch": {"command": "uvx", "args": ["mcp-server-fetch"]}
}}
```

**Expose Loom's tools as an MCP server** (stdio) for any MCP client:

```powershell
.\.venv\Scripts\loom mcp-serve -w C:\path\to\project
```

## API and dashboard (optional)

```powershell
.\.venv\Scripts\loom api --port 8765
#   POST /runs {"task": "...", "workspace": "C:/.../workspace"}  -> {"run_id"}
#   GET  /runs/{id}?workspace=...   GET /runs/{id}/events?workspace=...&after=N
#   GET  /files/report.html?workspace=...   GET /health

.\.venv\Scripts\streamlit run dashboard.py   # start runs, watch the plan and trace live, view the report
```

## Layout

```
loom/llm.py      Lemonade/OpenAI-compatible client: tool calls, <tool_call> text fallback, reasoning, JSON schema
loom/agent.py    planner Â· executor loop Â· retry Â· reviewer Â· summary Â· run recorder
loom/tools.py    workspace sandbox (paths can't escape) and the local tools
loom/verify.py   deterministic output checks
loom/playbooks.py task-type checklists for the executor
loom/report.py   HTML report renderer
loom/mcp.py      MCP stdio client and server
loom/demo.py     messy-data generator
loom/api.py      FastAPI         dashboard.py  Streamlit
tests/           offline tests (scripted fake LLM, MCP round-trip)
```

## Safety note

`run_python` runs model-written code as your user, with the workspace as its working directory. File tools are confined to the workspace, but a Python script is not sandboxed. Run Loom on project folders you are willing to let it modify, and review scripts before you reuse them.

## Demo video

`demo_video/loom_demo.mp4` (7.2 min, 1080p, narrated, with captions) walks through a recorded run. It is built entirely from the run record, and every number and code snippet on screen is read from `.loom/runs/<id>/` and the workspace files:

```powershell
.\.venv\Scripts\python.exe demo_video\make_video.py --workspace workspace   # needs Lemonade (Kokoro TTS), Edge, ffmpeg
.\.venv\Scripts\python.exe demo_video\make_video.py --slides-only           # preview slides without audio
```

It also writes `loom_demo.srt` (captions) and `loom_demo_narration.txt` (script).
