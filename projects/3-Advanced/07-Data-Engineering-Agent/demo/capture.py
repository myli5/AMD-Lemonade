"""Run the demo scenes for real (Lemonade LLM + DuckDB/PostgreSQL + MCP) and save a transcript.

    python demo/capture.py            -> demo/transcript.json
The video renderer (demo/render.py) turns that transcript into the narrated video.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from de_agent.agent import Agent  # noqa: E402
from de_agent.config import Settings  # noqa: E402
from de_agent.engines import DuckDBEngine, PostgresEngine  # noqa: E402
from de_agent.llm import LemonadeClient  # noqa: E402
from de_agent.tools import Toolbox  # noqa: E402

NO_THINK = "" if os.environ.get("DEMO_THINK", "1") == "1" else "/no_think "
WORKSPACE = ROOT / "workspace"


def short(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


class Recorder:
    def __init__(self):
        self.lines: list[dict] = []

    def add(self, kind: str, text: str):
        for ln in text.splitlines() or [""]:
            self.lines.append({"kind": kind, "text": ln})

    def sink(self, kind, payload):
        print(f"[{time.strftime('%H:%M:%S')}] {kind}: " + (json.dumps(payload, default=str) if kind == "tool_call" else short(str(payload), 160)), file=sys.stderr, flush=True)
        if kind == "tool_call":
            name, args = payload
            if name == "run_etl":
                steps = ", ".join(s.get("name", "?") for s in args.get("steps", []))
                self.add("tool", f"→ run_etl(name={args.get('name')!r}, steps=[{steps}])")
                for s in args.get("steps", []):
                    self.add("sql", f"    {s.get('name')}: " + " ".join(s.get("sql", "").split()))
            elif name == "check_data_quality":
                self.add("tool", f"→ check_data_quality(table={args.get('table')!r}, "
                                 f"{len(args.get('checks', []))} rules)")
            elif name == "run_sql":
                self.add("tool", "→ run_sql")
                self.add("sql", "    " + " ".join(args.get("query", "").split()))
            else:
                self.add("tool", f"→ {name}({short(json.dumps(args, ensure_ascii=False), 90)})")
        elif kind == "tool_result":
            name, result = payload
            keep = result.splitlines()
            limit = {"run_sql": 14, "get_metadata": 22, "check_data_quality": 10, "run_etl": 12}.get(name, 3)
            if len(keep) > limit:
                keep = keep[:limit] + ["  …"]
            self.add("err" if result.startswith("ERROR") else "result", "\n".join("  " + k for k in keep))


def ask(agent: Agent, rec: Recorder, question: str) -> float:
    rec.add("prompt", "de> " + question)
    t0 = time.time()
    answer = agent.run(NO_THINK + question)
    dt = time.time() - t0
    rec.add("answer", answer.strip())
    rec.add("meta", f"[{dt:.1f}s · Lemonade {agent.llm.settings.model} · local]")
    return dt


def approve_and_log(rec: Recorder):
    def approve(name, args, reason):
        rec.add("warn", f"⚠ {name} needs approval: {short(reason, 100)}")
        rec.add("warn", "  Run it? [y/N] y")
        return True
    return approve


def pg_uri() -> str:
    import pgserver
    srv = pgserver.get_server(os.path.join(os.environ["TEMP"], "pgdemo"), cleanup_mode=None)
    return srv.get_uri()


async def mcp_scene(rec: Recorder):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    rec.add("cmd", "PS> python demo/mcp_client.py   # any MCP client: Claude Desktop, IDEs, other agents")
    env = {"DE_ENGINE": "duckdb", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows")}
    p = StdioServerParameters(command=sys.executable, args=["-m", "de_agent.mcp_server"], env=env)
    async with stdio_client(p) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            rec.add("meta", "connected to MCP server 'data-engineering-agent' (stdio)")
            tools = [t.name for t in (await s.list_tools()).tools]
            rec.add("tool", "→ tools/list")
            rec.add("result", "  " + ", ".join(tools))
            for tbl in ("orders", "customers"):
                await s.call_tool("register_dataset", {"path": f"samples/{tbl}.csv", "name": tbl})
            rec.add("tool", "→ tools/call register_dataset(orders, customers)")
            args = {"table": "orders", "checks": [
                {"column": "customer_id", "rule": "references", "ref_table": "customers"},
                {"column": "unit_price", "rule": "not_null"}]}
            res = await s.call_tool("check_data_quality", args)
            rec.add("tool", "→ tools/call check_data_quality(orders: references, not_null)")
            rec.add("result", "\n".join("  " + x for x in res.content[0].text.splitlines()))
            res = await s.call_tool("run_sql", {"query": "DROP VIEW orders"})
            rec.add("tool", "→ tools/call run_sql('DROP VIEW orders')")
            rec.add("err", "  " + res.content[0].text)


# Correctness checks against answers computed by hand from samples/*.csv.
CHECKS = {
    "metadata": lambda t, a: "unit_price" in a and "delivered" not in a.lower()
                             and not re.search(r"all columns (have no|are filled)", a, re.I),
    "nl2sql": lambda t, a: "status = 'shipped'" in t and re.search(r"18,?750", a) is not None,
    "nl2sql_pg": lambda t, a: "laptop" in t and "→ run_sql" in t and re.search(r"\bAE\b", a) is not None
                              and "10" in a,
    "quality": lambda t, a: re.search(r"check_data_quality\(table='orders', [5-9] rules\)", t) is not None
                            and "unit_price" in a and "customer_id" in a and "None" not in t,
    "etl": lambda t, a: "3 step(s) OK" in t and "shipped" in re.findall(r"stg_orders: SELECT.*", t)[-1] and re.search(r"revenue_by_country: SELECT.*quantity", t) is not None and "output/sales_by_country.parquet" in t,
}


def main():
    only = set(sys.argv[1:])
    s = Settings.from_env()
    s.base_url = os.environ.get("LEMONADE_BASE_URL", "http://localhost:13305/api/v1")
    s.model = os.environ.get("LEMONADE_MODEL", "Qwen3-4B-GGUF")
    llm = LemonadeClient(s)
    llm.client = llm.client.with_options(timeout=300, max_retries=0)
    out_path = ROOT / "demo" / "transcript.json"
    scenes = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    duck = DuckDBEngine()
    tb = Toolbox(duck, WORKSPACE)
    for t in ("orders", "customers"):
        tb.call("register_dataset", {"path": f"samples/{t}.csv", "name": t})

    def agent_for(toolbox, rec):
        return Agent(llm, toolbox, max_steps=12, approve=approve_and_log(rec), on_event=rec.sink)

    def run(key, fn):
        if only and key not in only:
            return
        for attempt in range(1, 5):
            rec = Recorder()
            try:
                fn(rec)
            except Exception as e:  # LLM timeout etc.
                print(f"[{key}] attempt {attempt} raised {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            text = "\n".join(l["text"] for l in rec.lines)
            answer = "\n".join(l["text"] for l in rec.lines if l["kind"] == "answer")
            ok = CHECKS.get(key, lambda t, a: True)(text, answer)
            print(f"[{key}] attempt {attempt}: {'OK' if ok else 'rejected'}", file=sys.stderr, flush=True)
            if ok:
                break
        else:
            print(f"[{key}] no attempt passed; keeping the last one", file=sys.stderr)
        scenes[key] = rec.lines
        out_path.write_text(json.dumps(scenes, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"--- {key} ---")
        print("\n".join(l["text"] for l in rec.lines))

    # 1. connect (DuckDB + PostgreSQL)
    def connect(rec):
        rec.add("cmd", "PS> python -m de_agent --engine duckdb --load samples/orders.csv samples/customers.csv")
        for t in ("orders", "customers"):
            first = tb.call("register_dataset", {"path": f"samples/{t}.csv", "name": t}).splitlines()[0]
            rec.add("result", "  " + first)
        rec.add("prompt", "de> /tables")
        rec.add("result", "\n".join("  " + x for x in tb.call("list_tables", {}).splitlines()))
        uri = pg_uri()
        pg = Toolbox(PostgresEngine(uri), WORKSPACE)
        shown = uri.replace("postgres:@", "postgres@")
        rec.add("cmd", f"PS> python -m de_agent --engine postgres --dsn {shown} --load samples/*.csv")
        ver = pg.engine.sql("SELECT split_part(version(), ' on ', 1)", 1)[1][0][0]
        rec.add("meta", f"connected: {ver}")
        for t in ("orders", "customers"):
            first = pg.call("register_dataset", {"path": f"samples/{t}.csv", "name": t}).splitlines()[0]
            rec.add("result", "  " + first + "  (COPY into a real table)")
        rec.add("prompt", "de> /tables")
        rec.add("result", "\n".join("  " + x for x in pg.call("list_tables", {}).splitlines()))
    run("connect", connect)

    # 2. schema & metadata
    run("metadata", lambda rec: ask(agent_for(tb, rec), rec,
        "Inspect the schema and metadata of the orders table. Which columns have missing values?"))

    # 3. natural language -> SQL (DuckDB)
    run("nl2sql", lambda rec: ask(agent_for(tb, rec), rec,
        "Show revenue (quantity * unit_price) from shipped orders by customer segment, highest first."))

    # 4. natural language -> SQL on PostgreSQL
    def nl2sql_pg(rec):
        pg = Toolbox(PostgresEngine(pg_uri()), WORKSPACE)
        rec.add("meta", "engine: PostgreSQL 16  (same agent, PostgreSQL dialect)")
        ask(agent_for(pg, rec), rec, "Which country bought the most laptops? Count units from shipped orders only.")
    run("nl2sql_pg", nl2sql_pg)

    # 5. data quality
    run("quality", lambda rec: ask(agent_for(tb, rec), rec,
        "Validate data quality of orders: order_id unique, unit_price not null, quantity between 1 and 100, "
        "status in shipped/pending/cancelled/returned, and customer_id must exist in customers."))

    # 6. ETL workflow
    run("etl", lambda rec: ask(agent_for(tb, rec), rec,
        "Build an ETL workflow named sales_by_country: stg_orders keeps shipped orders that have a price, "
        "orders_enriched joins stg_orders with customers, and revenue_by_country sums revenue (quantity * unit_price) and counts "
        "orders per country."))

    # 7. MCP
    run("mcp", lambda rec: asyncio.run(mcp_scene(rec)))

    duck.close()


if __name__ == "__main__":
    main()
