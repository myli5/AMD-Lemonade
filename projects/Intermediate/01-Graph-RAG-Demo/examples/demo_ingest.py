"""Demo 1 - Ingestion: sample corpus -> entities, relations and community reports, with timings.

  python examples/demo_ingest.py            # ingest data/sample (skips unchanged docs)
  python examples/demo_ingest.py --reset    # wipe Neo4j first, for a clean, comparable run

Reference run (Bonsai-8B-gguf, 1-bit): 3 docs -> 48 entities, 50 relations, 7 communities in ~3 min.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lngraph.communities import build_communities  # noqa: E402
from lngraph.ingest import Ingestor  # noqa: E402
from lngraph.llm import Lemonade  # noqa: E402
from lngraph.store import GraphStore  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reset", action="store_true", help="delete everything in Neo4j before ingesting")
    p.add_argument("--path", default=str(ROOT / "data" / "sample"))
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    store, llm = GraphStore(), Lemonade()
    store.verify()
    if args.reset:
        store.reset()
        print("Neo4j cleared.")
    ingestor = Ingestor(store, llm)
    ingestor.ensure_schema()

    t0 = time.time()
    for res in ingestor.ingest_path(Path(args.path), progress=lambda m, f: print(f"  {m}")):
        print(" ->", res)
    t_ingest = time.time() - t0

    t1 = time.time()
    n = build_communities(store, llm, progress=lambda m, f: print(f"  {m}"))
    t_comm = time.time() - t1

    s = store.stats()
    print("\n=== Result ===")
    print(f"documents   {s['documents']}\nchunks      {s['chunks']}\nentities    {s['entities']}\n"
          f"relations   {s['relations']}\ncommunities {n}")
    print(f"time        ingest {t_ingest:.0f}s + communities {t_comm:.0f}s = {t_ingest + t_comm:.0f}s")
    print("\nCommunity titles:")
    for row in store.run("MATCH (c:Community) RETURN c.title AS title, c.size AS size ORDER BY c.rank DESC"):
        print(f"  - {row['title']}  ({row['size']} entities)")
    print("\nTop connected entities:")
    for row in store.run("MATCH (e:Entity)-[r:RELATED]-() RETURN e.name AS name, e.type AS type, count(r) AS degree "
                         "ORDER BY degree DESC LIMIT 8"):
        print(f"  - {row['name']} [{row['type']}]: {row['degree']} relations")
    store.close()


if __name__ == "__main__":
    main()
