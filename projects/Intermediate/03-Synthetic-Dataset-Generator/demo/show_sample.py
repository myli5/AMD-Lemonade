"""Print a short, readable summary of a generated dataset (used in the demo video)."""
import json
import sys
import textwrap
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "output/documents")
stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
print(f"generated={stats['generated']}  passed_judge={stats['passed_quality']}  "
      f"duplicates_removed={stats['near_duplicates_removed']}  final={stats['final']}  "
      f"mean_score={stats['mean_judge_score']}")

rows = [json.loads(l) for l in (out / "raw_with_metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
best = max(rows, key=lambda r: (r.get("judge_score", 0), -len(r["response"])))
w = lambda s, n: textwrap.shorten(" ".join(s.split()), n, placeholder=" ...")
print()
print(f"[{best['task_type']} | {best['difficulty']} | persona: {best['persona']}]")
print("USER:      " + w(best["instruction"], 240))
print("ASSISTANT: " + w(best["response"], 320))
print(f"JUDGE:     {best['judge_score']}/10 - " + w(best.get("judge_reason", ""), 160))
