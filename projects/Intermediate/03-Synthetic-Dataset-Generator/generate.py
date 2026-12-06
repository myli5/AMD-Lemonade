"""Generate a synthetic dataset with a local Lemonade Server.

Examples:
  python generate.py configs/topics_example.json
  python generate.py configs/documents_example.json --samples 2 --output output/docs_run
  python generate.py configs/topics_example.json --fresh        # ignore cached work
"""
import argparse
import json
import shutil
from pathlib import Path

from synthgen.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="path to a JSON config")
    ap.add_argument("--output", help="override output_dir")
    ap.add_argument("--generator", help="override generator model")
    ap.add_argument("--judge", help="override judge model")
    ap.add_argument("--samples", type=int, help="override samples per subtopic/chunk")
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="delete cached _work before running")
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.output: cfg["output_dir"] = a.output
    if a.generator: cfg.setdefault("models", {})["generator"] = a.generator
    if a.judge: cfg.setdefault("models", {})["judge"] = a.judge
    if a.samples: cfg["samples_per_subtopic"] = cfg["samples_per_chunk"] = a.samples
    if a.concurrency: cfg["concurrency"] = a.concurrency
    if a.no_judge: cfg.setdefault("quality", {})["enable_judge"] = False

    pipe = Pipeline(cfg, ROOT)
    if a.fresh and pipe.work.exists():
        shutil.rmtree(pipe.work)
        pipe.work.mkdir(parents=True)
    stats = pipe.run()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
