"""Demo 2 - Answers: runs examples/demo_questions.json and reports mode, latency, citations and expected terms.

  python examples/demo_ask.py
  python examples/demo_ask.py --only 0          # just the Bohr/Rutherford question

Reference run (Bonsai-8B-gguf): retrieval ~0.1s, first token ~2.4s, full answer ~4s.
"""
import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lngraph.assistant import Assistant  # noqa: E402
from lngraph.llm import Lemonade  # noqa: E402
from lngraph.store import GraphStore  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, help="index of a single question to run")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    questions = json.loads((Path(__file__).parent / "demo_questions.json").read_text(encoding="utf-8"))
    if args.only is not None:
        questions = [questions[args.only]]

    store = GraphStore()
    store.verify()
    if not store.stats()["entities"]:
        sys.exit("The graph is empty - run `python examples/demo_ingest.py` first.")
    assistant = Assistant(store, Lemonade())

    summary = []
    for q in questions:
        print(f"\n{'=' * 80}\nQ: {q['question']}   (requested mode: {q['mode']})\n   {q['note']}")
        t0 = time.time()
        r, stream = assistant.answer_stream(q["question"], q["mode"])
        t_retrieval = time.time() - t0
        first, parts = None, []
        for tok in stream:
            first = first or time.time() - t0
            parts.append(tok)
        total = time.time() - t0
        answer = "".join(parts).strip()

        print(f"-- mode used: {r.mode}" + (f"\n-- cypher: {r.cypher}" if r.cypher else ""))
        if r.graph["nodes"]:
            print(f"-- subgraph shown in UI: {len(r.graph['nodes'])} nodes, {len(r.graph['edges'])} edges")
        print(answer)
        cites = sorted(set(re.findall(r"\[(S\d+|C\d+|Q)\]", answer)))
        hits = [e for e in q["expect"] if e.lower() in answer.lower()]
        print(f"-- citations: {', '.join(cites) or 'none'}   expected terms: {len(hits)}/{len(q['expect'])}")
        print(f"-- timing: retrieval {t_retrieval:.1f}s, first token {first or 0:.1f}s, total {total:.1f}s")
        summary.append((q["question"], r.mode, first or 0, total, len(hits) == len(q["expect"])))

    print(f"\n{'=' * 80}\n{'question':55} {'mode':7} {'first':>6} {'total':>6}  ok")
    for question, mode, first, total, ok in summary:
        print(f"{question[:55]:55} {mode:7} {first:5.1f}s {total:5.1f}s  {'yes' if ok else 'CHECK'}")
    store.close()


if __name__ == "__main__":
    main()
