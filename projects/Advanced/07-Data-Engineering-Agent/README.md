# AI Data Engineering Agent (Spark + SQL, powered by Lemonade)

A local, private data engineering assistant. It uses an LLM served by
[Lemonade Server](https://lemonade-server.ai) on your own machine (on AMD Ryzen AI NPU/iGPU, or on the CPU),
and it runs real work on **Apache Spark** (PySpark) or **DuckDB**.

Ask it things like:

- "Load samples/orders.csv and samples/customers.csv and profile both for data-quality issues"
- "Revenue by country and segment for shipped orders, top 5"
- "Write a PySpark pipeline that cleans orders, joins customers and writes parquet partitioned by order_date"
- "Explain this query's plan and how to make the join faster"

The agent checks schemas, runs and checks its SQL, fixes its own errors, and writes pipeline files into `./workspace`.

## How it works

```
you ──► CLI ──► Agent loop ──► Lemonade (OpenAI-compatible /chat/completions + tools)
                   │  ▲
                   ▼  │ tool results
                Toolbox: list_tables · describe_table · register_dataset · run_sql
                         explain_sql · profile_table · run_python · write_file · read_file
                   │
                   ▼
             Spark (local[*])  or  DuckDB
```

**Safety:** read-only SQL runs right away. Write or DDL SQL, Python execution and file writes ask you `[y/N]` first.
`--auto-approve` turns the prompts off. File writes can't go outside the workspace folder.

## New: PostgreSQL, metadata, data quality, ETL, MCP

| Capability | How |
|---|---|
| Connect to DuckDB or PostgreSQL | `--engine duckdb` or `--engine postgres --dsn postgresql://user:pass@host:5432/db` (or `DE_POSTGRES_DSN`) |
| Generate SQL from natural language | ask a question; the agent reads schemas, writes SQL, runs it, fixes its own errors |
| Inspect schemas and metadata | `get_metadata`: rows, and per column type / nulls / distinct / min / max, plus sample rows |
| Validate data quality | `check_data_quality`: `not_null`, `unique`, `accepted_values`, `range`, `references` (foreign key) |
| Build ETL workflows | `run_etl`: ordered SELECT steps materialized as tables, saved to `workspace/pipelines/<name>.sql`; DuckDB also exports parquet |
| MCP | `python -m de_agent.mcp_server` (stdio). Read-only `run_sql`, plus the tools above. Example client: `demo/mcp_client.py` |

Lemonade's default port is now `13305` (`LEMONADE_BASE_URL=http://localhost:13305/api/v1`).

### Demo video

`demo/capture.py` runs every scene for real (Lemonade + DuckDB + PostgreSQL + MCP) and checks each answer
against known results. `demo/render.py` turns the transcript into `demo/out/data_engineering_agent_demo.mp4`,
narrated by Kokoro TTS on Lemonade. PostgreSQL for the demo comes from `pip install pgserver` (embedded server).

## Setup

1. **Install and start Lemonade Server**, then pull a model that supports tool calling, for example a Qwen3 or
   Qwen2.5-Coder GGUF. Note the API URL that Lemonade prints when it starts.
2. **Install the agent** (Python 3.10+):
   ```powershell
   python -m venv .venv; .\.venv\Scripts\Activate.ps1
   pip install -e ".[spark,dev]"      # leave out 'spark' to use only DuckDB
   copy .env.example .env             # set LEMONADE_BASE_URL / LEMONADE_MODEL
   ```
3. **Spark needs Java 17+** (`JAVA_HOME` set). On Windows, writing files with Spark also needs
   `HADOOP_HOME` with `winutils.exe`. If Java isn't found, `DE_ENGINE=auto` uses DuckDB instead.

## Run

```powershell
python -m de_agent --check                                    # test the Lemonade connection, list models
python -m de_agent --load samples/orders.csv samples/customers.csv
python -m de_agent --engine duckdb -q "top 3 products by revenue" --load samples/orders.csv
```

Commands you can type in the chat: `/tables`, `/load <path> [name]`, `/models`, `/auto on|off`, `/reset`, `/exit`.

If your model doesn't support function calling, use `--tool-mode text`. The agent then asks the model to reply with
JSON tool calls. Native mode also falls back to this when a model prints JSON instead of calling a tool.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LEMONADE_BASE_URL` | `http://localhost:8000/api/v1` | Lemonade OpenAI-compatible endpoint |
| `LEMONADE_MODEL` | `Qwen3-8B-GGUF` | model id (see `--check`) |
| `DE_ENGINE` | `auto` | `spark`, `duckdb` or `auto` |
| `DE_TOOL_MODE` | `native` | `native` or `text` |
| `DE_WORKSPACE` | `./workspace` | where generated pipelines and SQL go |
| `DE_MAX_STEPS` | `12` | tool calls allowed per question |
| `DE_AUTO_APPROVE` | `false` | skip confirmation prompts |
| `SPARK_MASTER` | `local[*]` | Spark master URL |
| `DUCKDB_PATH` | `:memory:` | DuckDB database file |

## Tests

```powershell
pytest -q     # offline: uses DuckDB and a scripted fake LLM
```

## Layout

```
de_agent/
  config.py   settings from env/.env
  llm.py      Lemonade client (OpenAI SDK)
  engines.py  SparkEngine / DuckDBEngine
  tools.py    tool schemas, execution, approval rules
  agent.py    agent loop (native + text tool calling)
  cli.py      REPL and one-shot CLI
samples/      demo CSVs (with a few deliberate data-quality issues)
tests/
```
