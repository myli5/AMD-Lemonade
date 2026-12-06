"""loom CLI: run | plan | demo | tools | mcp-serve | api"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

from .llm import DEFAULT_BASE_URL, DEFAULT_MODEL, LLM


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def build(args):
    from .agent import AgentConfig, Loom
    from .tools import Workspace, build_local_tools

    ws = Workspace(Path(args.workspace))
    reg = build_local_tools(ws, exec_timeout=args.exec_timeout)
    clients = []
    if getattr(args, "mcp_config", None):
        from .mcp import attach_mcp_servers
        clients = attach_mcp_servers(reg, args.mcp_config)
    llm = LLM(base_url=args.base_url, model=args.model, temperature=args.temperature)
    cfg = AgentConfig(max_steps=args.max_steps, max_attempts=args.max_attempts, review=not args.no_review,
                      think=not args.no_think)
    return Loom(llm, ws, reg, cfg, on_event=ConsolePrinter(args.verbose)), clients


class ConsolePrinter:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def __call__(self, ev: dict) -> None:
        k = ev["kind"]
        if k == "run_started":
            print(f"\n== Loom | model={ev['model']} | workspace={ev['workspace']}")
        elif k == "phase":
            print(f"\n-- {ev['name']} ...")
        elif k == "plan":
            print(f"\nPLAN: {ev['goal']}")
            for s in ev["subtasks"]:
                print(f"  {s['id']}. {s['title']}  -> {', '.join(s['outputs']) or '-'}")
        elif k == "subtask_started":
            print(f"\n[{ev['id']}] {ev['title']} (attempt {ev['attempt']})")
        elif k == "tool":
            args = ", ".join(f"{a}={str(v)[:50]!r}" for a, v in ev["arguments"].items()
                             if a not in ("content", "sections", "summary"))
            mark = "ok " if ev["ok"] else "ERR"
            print(f"    {mark} {ev['name']}({args})")
            if self.verbose or not ev["ok"]:
                print(textwrap.indent(ev["output"][:800], "        | "))
        elif k == "llm" and self.verbose and ev.get("content"):
            print(textwrap.indent(ev["content"][:400], "    > "))
        elif k == "checks":
            for c in ev["checks"]:
                print(f"    check {'PASS' if c['ok'] else 'FAIL'} {c['path']}: {c['detail']}")
        elif k == "review":
            print(f"    review: {'PASS' if ev['passed'] else 'FAIL'} {('; '.join(ev['issues']))[:300]}")
        elif k == "retry":
            print("    -> retrying with reviewer feedback")
        elif k == "subtask_finished":
            print(f"    => {ev['status'].upper()}: {ev['summary'][:300]}")
        elif k in ("warning", "error"):
            print(f"  !! {ev['message']}")
        elif k == "run_finished":
            llm = ev["llm"]
            print(f"\n== {ev['status'].upper()} in {ev['seconds']}s | {llm['calls']} LLM calls, "
                  f"{llm['prompt_tokens']} prompt + {llm['completion_tokens']} completion tokens")
        sys.stdout.flush()


def cmd_run(args) -> int:
    from .agent import load_plan
    task = args.task or (Path(args.task_file).read_text(encoding="utf-8") if args.task_file else None)
    if not task:
        print("give a task string or --task-file", file=sys.stderr)
        return 2
    loom, clients = build(args)
    try:
        plan = load_plan(args.plan) if args.plan else None
        state = loom.run(task, plan=plan)
    finally:
        for c in clients:
            c.close()
    print("\n" + (state.get("summary") or state.get("error") or ""))
    print(f"\nrun record: {loom.ws.root / '.loom' / 'runs' / state['run_id']}")
    return 0 if state["status"] in ("passed", "passed_with_warnings") else 1


def cmd_plan(args) -> int:
    from dataclasses import asdict
    loom, clients = build(args)
    plan = loom.plan(args.task)
    for c in clients:
        c.close()
    out = json.dumps(asdict(plan), indent=2)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    print(out)
    return 0


def cmd_demo(args) -> int:
    from .demo import DEMO_TASK, make_orders
    p = make_orders(Path(args.workspace) / "customer_orders.csv")
    print(f"created {p}")
    if args.setup_only:
        return 0
    args.task, args.task_file, args.plan = DEMO_TASK, None, args.plan
    return cmd_run(args)


def cmd_tools(args) -> int:
    from .tools import Workspace, build_local_tools
    reg = build_local_tools(Workspace(Path(args.workspace)))
    clients = []
    if args.mcp_config:
        from .mcp import attach_mcp_servers
        clients = attach_mcp_servers(reg, args.mcp_config)
    for t in reg.tools.values():
        print(f"{t.name:28s} [{t.source}] {t.description.splitlines()[0][:90]}")
    for c in clients:
        c.close()
    return 0


def cmd_mcp_serve(args) -> int:
    from .mcp import serve
    from .tools import Workspace, build_local_tools
    serve(build_local_tools(Workspace(Path(args.workspace))))
    return 0


def cmd_api(args) -> int:
    import uvicorn
    os.environ["LOOM_BASE_URL"], os.environ["LOOM_MODEL"] = args.base_url, args.model
    uvicorn.run("loom.api:app", host=args.host, port=args.port)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="loom", description="Local agent harness on Lemonade Server")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-w", "--workspace", default=".", help="project workspace (default: cwd)")
    common.add_argument("--base-url", default=_env("LOOM_BASE_URL", DEFAULT_BASE_URL))
    common.add_argument("--model", default=_env("LOOM_MODEL", DEFAULT_MODEL))
    common.add_argument("--temperature", type=float, default=0.3)
    common.add_argument("--max-steps", type=int, default=16)
    common.add_argument("--max-attempts", type=int, default=3)
    common.add_argument("--exec-timeout", type=int, default=300)
    common.add_argument("--no-review", action="store_true", help="skip the LLM reviewer (file checks still run)")
    common.add_argument("--no-think", action="store_true",
                        help="disable model reasoning on executor turns (faster, less careful)")
    common.add_argument("--mcp-config",help="JSON file with {'mcpServers': {...}}")
    common.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", parents=[common], help="run a task end to end")
    r.add_argument("task", nargs="?")
    r.add_argument("--task-file")
    r.add_argument("--plan", help="use this plan JSON instead of planning")
    r.set_defaults(fn=cmd_run)

    pl = sub.add_parser("plan", parents=[common], help="only decompose a task, print the plan")
    pl.add_argument("task")
    pl.add_argument("--out")
    pl.set_defaults(fn=cmd_plan)

    d = sub.add_parser("demo", parents=[common], help="create the messy customer_orders.csv and run the demo task")
    d.add_argument("--setup-only", action="store_true")
    d.add_argument("--plan")
    d.set_defaults(fn=cmd_demo)

    t = sub.add_parser("tools", parents=[common], help="list available tools (local + MCP)")
    t.set_defaults(fn=cmd_tools)

    m = sub.add_parser("mcp-serve", parents=[common], help="serve Loom's tools as an MCP stdio server")
    m.set_defaults(fn=cmd_mcp_serve)

    a = sub.add_parser("api", parents=[common], help="start the FastAPI server")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8765)
    a.set_defaults(fn=cmd_api)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
