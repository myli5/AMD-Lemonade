"""CLI: `python -m kgrag.cli ingest | ask "question" [--json] | graph | serve`."""
from __future__ import annotations

import argparse
import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import store

console = Console()
ICON = {"router": "ROUTE", "retrieve": "FETCH", "grade": "GRADE", "rewrite": "RETRY",
        "generate": "WRITE", "verify": "CHECK", "regenerate": "REDO "}


def fmt_step(t: dict) -> str:
    n = t["node"]
    if n == "router":
        return f"route = [bold]{t['route']}[/]  ({t.get('reason', '')})"
    if n == "retrieve":
        s = f"{t['route']}: {t['chunk']} chunks, {t['fact']} graph facts, {t['community']} community reports"
        return s + (f"  seeds={t['seeds'][:4]}" if t.get("seeds") else "")
    if n == "grade":
        return "context sufficient" if t["sufficient"] else f"[yellow]insufficient[/]: {t.get('missing', '')}"
    if n == "rewrite":
        return f"new query -> '{t['query']}' (route {t['route']})"
    if n == "generate":
        return "drafting answer" + (" (strict mode)" if t.get("strict") else "")
    if n == "verify":
        return "[green]grounded[/]" if t["grounded"] else f"[red]unsupported[/]: {t.get('unsupported', '')}"
    return n


def cmd_ingest(args):
    from .indexer import build_index
    stats = build_index(args.docs, log=lambda m: console.print(m))
    console.print(Panel(json.dumps(stats, indent=1), title="Index built"))


def cmd_ask(args):
    from .agent import run
    if args.json:
        res = run(args.question)
        print(json.dumps({"question": args.question, "answer": res.get("answer"), "route": res.get("route"),
                          "grounded": res.get("grounded"),
                          "sources": sorted({c["source"] for c in res.get("context", [])}),
                          "graph_path": res.get("graph_path", {}).get("edges", [])[:12],
                          "trace": res.get("trace")}, indent=1, ensure_ascii=False))
        return
    console.print(Panel(args.question, title="Question", border_style="cyan"))
    res = run(args.question, on_step=lambda t: console.print(f"  [cyan]{ICON.get(t['node'], t['node'])}[/] {fmt_step(t)}"))
    if res.get("graph_path", {}).get("edges"):
        tb = Table(title="Knowledge-graph path (GraphRAG local search)", show_lines=False)
        for col in ("source", "relation", "target"):
            tb.add_column(col)
        for e in res["graph_path"]["edges"][:8]:
            tb.add_row(*e)
        console.print(tb)
    console.print(Panel(res.get("answer", ""), title="Answer", border_style="green"))
    srcs = []
    for i, c in enumerate(res.get("context", []), 1):
        srcs.append(f"[{i}] {c['kind']:<9} {c['source']}")
    console.print("[dim]" + "\n".join(srcs[:12]) + "[/]")


def cmd_graph(args):
    g = store.load_graph()
    console.print(f"{g.number_of_nodes()} entities, {g.number_of_edges()} relationships")
    for c in store.load_communities():
        console.print(Panel(c["summary"], title=f"Community {c['id']}: {c['title']}",
                            subtitle=", ".join(c["members"][:8])))
    if args.png:
        from .viz import draw_graph
        console.print(f"wrote {draw_graph(args.png)}")


def cmd_serve(args):
    import uvicorn
    uvicorn.run("kgrag.server:app", host=args.host, port=args.port)


def main(argv=None):
    p = argparse.ArgumentParser(prog="kgrag", description="Agentic GraphRAG on Lemonade + LangGraph")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("--docs", default=str(store.ROOT / "data" / "docs"))
    a.set_defaults(fn=cmd_ingest)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--json", action="store_true", help="machine-readable output (used by the OpenClaw skill)")
    a.set_defaults(fn=cmd_ask)
    a = sub.add_parser("graph")
    a.add_argument("--png", help="render the knowledge graph to an image")
    a.set_defaults(fn=cmd_graph)
    a = sub.add_parser("serve")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8765)
    a.set_defaults(fn=cmd_serve)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
