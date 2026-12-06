"""Command line for the Lemonade + Neo4j GraphRAG assistant.

  python cli.py init                         create constraints & vector indexes
  python cli.py ingest data/sample           ingest files or folders
  python cli.py communities                  detect communities + write reports (for global search)
  python cli.py ask "Who worked with X?" [--mode auto|local|global|cypher]
  python cli.py chat                         interactive chat
  python cli.py stats | reset --yes | serve [--port 8080]
"""
import argparse
import logging
import sys
from pathlib import Path

from lngraph.assistant import Assistant
from lngraph.communities import build_communities
from lngraph.ingest import Ingestor
from lngraph.llm import Lemonade
from lngraph.store import GraphStore


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    ing = sub.add_parser("ingest")
    ing.add_argument("paths", nargs="+")
    ing.add_argument("--force", action="store_true", help="re-ingest even if unchanged")
    sub.add_parser("communities")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--mode", default="auto", choices=["auto", "local", "global", "cypher"])
    ask.add_argument("--show-context", action="store_true")
    chat = sub.add_parser("chat")
    chat.add_argument("--mode", default="auto", choices=["auto", "local", "global", "cypher"])
    sub.add_parser("stats")
    rs = sub.add_parser("reset")
    rs.add_argument("--yes", action="store_true")
    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "neo4j", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("app:app", host=args.host, port=args.port)
        return

    store, llm = GraphStore(), Lemonade()
    try:
        store.verify()
        if args.cmd == "init":
            print(f"Schema ready (embedding dim {Ingestor(store, llm).ensure_schema()}).")
        elif args.cmd == "ingest":
            ingestor = Ingestor(store, llm)
            ingestor.ensure_schema()
            for path in args.paths:
                for res in ingestor.ingest_path(Path(path), force=args.force):
                    print(res)
            print("Tip: run `python cli.py communities` to enable global search.")
        elif args.cmd == "communities":
            print(f"Built {build_communities(store, llm)} communities.")
        elif args.cmd == "ask":
            ask_once(Assistant(store, llm), args.question, args.mode, [], args.show_context)
        elif args.cmd == "chat":
            assistant, history = Assistant(store, llm), []
            print("Knowledge graph chat. Prefix with /local /global /cypher to force a mode. Ctrl+C to quit.")
            while True:
                try:
                    q = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q:
                    continue
                mode = args.mode
                if q.split()[0] in {"/local", "/global", "/cypher"}:
                    mode, q = q.split()[0][1:], q.partition(" ")[2]
                answer = ask_once(assistant, q, mode, history, False)
                history += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]
        elif args.cmd == "stats":
            s = store.stats()
            print({k: v for k, v in s.items() if not isinstance(v, list)})
            for d in s["documents_list"]:
                print("  doc:", d["name"])
        elif args.cmd == "reset":
            if not args.yes:
                sys.exit("This deletes EVERYTHING in the Neo4j database. Re-run with --yes to confirm.")
            store.reset()
            print("Database cleared.")
    finally:
        store.close()


def ask_once(assistant: Assistant, question: str, mode: str, history: list, show_context: bool) -> str:
    r, stream = assistant.answer_stream(question, mode, history)
    print(f"[mode: {r.mode}]" + (f"\n[cypher] {r.cypher}" if r.cypher else ""))
    if show_context:
        print("---- context ----\n" + r.context + "\n-----------------")
    out = []
    for tok in stream:
        out.append(tok)
        print(tok, end="", flush=True)
    print()
    for s in r.sources:
        print(f"  [{s['id']}] {s['doc']}: {s['text'][:90].replace(chr(10), ' ')}...")
    return "".join(out)


if __name__ == "__main__":
    main()
