"""Command-line interface for the Lemonade + ChromaDB technical PDF assistant.

  python cli.py models                 # check Lemonade is up, list models
  python cli.py ingest docs/ manual.pdf
  python cli.py ask "What is the max SPI clock?"
  python cli.py chat                   # interactive, with follow-up questions
  python cli.py sources | remove NAME | reset
"""
import argparse
import sys

from rag.config import settings


def cite_list(hits):
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        sec = f" - {m['section']}" if m.get("section") else ""
        print(f"  [{i}] {m['source']} p.{m['page']}{sec}  (score {h['score']:.3f})")


def stream(it):
    for tok in it:
        print(tok, end="", flush=True)
        yield tok
    print()


def main():
    p = argparse.ArgumentParser(description="Technical PDF assistant (Lemonade + ChromaDB)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models")
    pi = sub.add_parser("ingest"); pi.add_argument("paths", nargs="+")
    pa = sub.add_parser("ask"); pa.add_argument("question"); pa.add_argument("-k", type=int)
    pa.add_argument("--source", action="append", help="limit to a PDF file name (repeatable)")
    pa.add_argument("--lang", help='answer language, e.g. "Spanish" (default: language of the question)')
    pc = sub.add_parser("chat"); pc.add_argument("--source", action="append"); pc.add_argument("--lang")
    sub.add_parser("sources")
    pr = sub.add_parser("remove"); pr.add_argument("name")
    sub.add_parser("reset")
    args = p.parse_args()

    if args.cmd == "models":
        from rag import lemonade
        print(f"Lemonade at {settings.base_url}")
        for m in lemonade.list_models():
            tag = " <- chat" if m == settings.chat_model else " <- embed" if m == settings.embed_model else ""
            print(f"  {m}{tag}")
        return

    from rag.store import PDFStore
    store = PDFStore()

    if args.cmd == "ingest":
        n = store.ingest_many(args.paths)
        print(f"Done. {n} new chunks. Collection size: {store.col.count()}")
    elif args.cmd == "sources":
        for name, n in sorted(store.sources().items()):
            print(f"  {name}: {n} chunks")
    elif args.cmd == "remove":
        store.delete_source(args.name); print(f"Removed {args.name}")
    elif args.cmd == "reset":
        store.reset(); print("Collection deleted.")
    elif args.cmd == "ask":
        from rag.assistant import Assistant
        tokens, hits = Assistant(store).answer(args.question, sources=args.source, k=args.k, language=args.lang)
        list(stream(tokens))
        print("\nSources:"); cite_list(hits)
    elif args.cmd == "chat":
        from rag.assistant import Assistant
        bot, history = Assistant(store), []
        print("Ask about your PDFs. Commands: /sources, /clear, /quit")
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q == "/quit":
                break
            if q == "/clear":
                history.clear(); print("history cleared"); continue
            if q == "/sources":
                for name, n in sorted(store.sources().items()):
                    print(f"  {name}: {n} chunks")
                continue
            tokens, hits = bot.answer(q, history=history, sources=args.source, language=args.lang)
            reply = "".join(stream(tokens))
            if hits:
                print("Sources:"); cite_list(hits)
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        if "Connection" in type(e).__name__ or "connect" in str(e).lower():
            sys.exit(f"Cannot reach Lemonade at {settings.base_url}. Start the Lemonade app/server (check with `lemonade status`).\n{e}")
        raise
