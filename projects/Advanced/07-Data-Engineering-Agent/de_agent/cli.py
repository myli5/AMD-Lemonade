"""Command-line interface: interactive chat or one-shot question."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import Agent
from .config import Settings
from .engines import make_engine
from .tools import Toolbox

BANNER = """AI Data Engineering Agent  ·  Lemonade + {engine}
model: {model}   endpoint: {url}
Commands: /tables  /load <path> [name]  /models  /auto on|off  /reset  /exit
"""


def _short(value, n: int = 300) -> str:
    s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "…"


def _print_event(verbose: bool):
    def sink(kind, payload):
        if kind == "tool_call":
            name, args = payload
            print(f"  → {name}({_short(args, 200 if not verbose else 4000)})")
        elif kind == "tool_result" and verbose:
            print("    " + payload[1].replace("\n", "\n    "))
        elif kind == "tool_result":
            first = payload[1].splitlines()[0] if payload[1] else ""
            print(f"    {_short(first, 160)}")
    return sink


def _approve(name: str, args: dict, reason: str) -> bool:
    print(f"\n  ⚠ {name} needs approval: {reason}")
    body = args.get("query") or args.get("code") or args.get("content") or json.dumps(args)
    print("    " + str(body).replace("\n", "\n    "))
    try:
        return input("  Run it? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def _load(toolbox: Toolbox, path: str, name: str | None = None) -> None:
    p = Path(path)
    view = name or p.stem.replace("-", "_").replace(" ", "_").lower()
    print(toolbox.call("register_dataset", {"path": str(p), "name": view}))


def main(argv: list[str] | None = None) -> int:
    s = Settings.from_env()
    ap = argparse.ArgumentParser(prog="de-agent", description="AI data engineering agent for DuckDB, PostgreSQL & Spark on Lemonade")
    ap.add_argument("-q", "--question", help="ask one question and exit")
    ap.add_argument("--engine", choices=["auto", "spark", "duckdb", "postgres"], default=s.engine)
    ap.add_argument("--model", default=s.model, help="Lemonade model id")
    ap.add_argument("--base-url", default=s.base_url, help="Lemonade OpenAI-compatible URL")
    ap.add_argument("--tool-mode", choices=["native", "text"], default=s.tool_mode,
                    help="'text' for models without function-calling support")
    ap.add_argument("--dsn", default=s.postgres_dsn, help="PostgreSQL connection string (with --engine postgres)")
    ap.add_argument("--load", nargs="*", default=[], metavar="PATH", help="files/folders to register as views")
    ap.add_argument("--auto-approve", action="store_true", default=s.auto_approve,
                    help="run write SQL / Python / file writes without asking")
    ap.add_argument("--check", action="store_true", help="check the Lemonade connection and list models")
    ap.add_argument("-v", "--verbose", action="store_true", help="print full tool results")
    a = ap.parse_args(argv)

    s.engine, s.model, s.base_url, s.tool_mode, s.postgres_dsn = a.engine, a.model, a.base_url, a.tool_mode, a.dsn

    from .llm import LemonadeClient
    llm = LemonadeClient(s)

    if a.check:
        try:
            models = llm.list_models()
        except Exception as e:
            print(f"Cannot reach Lemonade at {s.base_url}: {e}")
            return 1
        print(f"Lemonade OK at {s.base_url}. Models:")
        for m in models:
            print(f"  {'*' if m == s.model else ' '} {m}")
        if s.model not in models:
            print(f"\nConfigured model {s.model!r} is not loaded; set LEMONADE_MODEL or --model.")
        return 0

    engine_kind = s.resolved_engine()
    engine = make_engine(engine_kind, s.spark_master, s.duckdb_path, s.postgres_dsn)
    toolbox = Toolbox(engine, s.workspace)
    agent = Agent(llm, toolbox, tool_mode=s.tool_mode, max_steps=s.max_steps,
                  approve=_approve, auto_approve=a.auto_approve, on_event=_print_event(a.verbose))

    try:
        for path in a.load:
            _load(toolbox, path)

        if a.question:
            print(agent.run(a.question))
            return 0

        print(BANNER.format(engine=engine_kind, model=s.model, url=s.base_url))
        while True:
            try:
                line = input("de> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.startswith("/"):
                cmd, *rest = line.split()
                if cmd in {"/exit", "/quit"}:
                    break
                elif cmd == "/tables":
                    print(toolbox.call("list_tables", {}))
                elif cmd == "/load" and rest:
                    _load(toolbox, rest[0], rest[1] if len(rest) > 1 else None)
                elif cmd == "/models":
                    print("\n".join(llm.list_models()))
                elif cmd == "/auto" and rest:
                    agent.auto_approve = rest[0] == "on"
                    print(f"auto-approve {'on' if agent.auto_approve else 'off'}")
                elif cmd == "/reset":
                    agent.reset()
                    print("conversation cleared (tables kept)")
                else:
                    print("unknown command")
                continue
            try:
                print("\n" + agent.run(line) + "\n")
            except KeyboardInterrupt:
                print("\n(interrupted)")
            except Exception as e:
                print(f"\nLLM error: {e}\nIs Lemonade running? Try: python -m de_agent --check\n")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
