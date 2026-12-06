"""Ingest the demo PDF and ask the demo questions through the API (no recording)."""
import json
import sys
import time
from pathlib import Path

import requests

B = "http://127.0.0.1:8080"
HERE = Path(__file__).parent

for d in requests.get(B + "/documents").json():  # start clean
    requests.delete(f"{B}/documents/{d['doc_id']}")

t = time.time()
doc = requests.post(B + "/documents", files={"file": open(HERE / "assets/helios_annual_report_2026.pdf", "rb")}).json()
while (d := requests.get(f"{B}/documents/{doc['doc_id']}").json())["status"] not in ("ready", "error"):
    time.sleep(1)
print(f"INGEST {time.time() - t:.1f}s {d['status']}: {d['message']}")
if d["status"] != "ready":
    sys.exit(1)

for q in json.loads((HERE / "questions.json").read_text()):
    t = time.time()
    r = requests.post(B + "/chat", json={"question": q}, timeout=900).json()
    print(f"\nQ: {q} | {time.time() - t:.1f}s | mode {r.get('mode')} | tools {[s['tool'] for s in r.get('steps', [])]}")
    print("A:", r.get("answer", r))
    print("SRC:", [(s["id"], s["page"], s["kind"], s["score"]) for s in r.get("sources", [])][:8])
