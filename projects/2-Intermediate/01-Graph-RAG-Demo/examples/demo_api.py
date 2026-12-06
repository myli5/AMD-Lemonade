"""Demo 3 - Web API: background ingestion with progress, file-type rejection, streamed chat with its subgraph.

Start the server first:   python cli.py serve        (http://127.0.0.1:8080)
Then:                     python examples/demo_api.py [--base http://127.0.0.1:8080]

Uploads data/upload_demo/*.txt|.html|.pdf|.csv as one background job, shows the progress bar,
checks that unsupported_notes.rtf is rejected (HTTP 400), then streams a chat answer.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

UPLOADS = Path(__file__).resolve().parent.parent / "data" / "upload_demo"
MIME = {".txt": "text/plain", ".html": "text/html", ".pdf": "application/pdf", ".csv": "text/csv",
        ".rtf": "application/rtf"}


def bar(frac: float, width: int = 30) -> str:
    n = int(frac * width)
    return "[" + "#" * n + "-" * (width - n) + f"] {frac * 100:5.1f}%"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8080")
    p.add_argument("--question", default="How did Lise Meitner and Otto Hahn contribute to nuclear fission?")
    args = p.parse_args()
    c = httpx.Client(base_url=args.base, timeout=600)

    # 1. health
    try:
        h = c.get("/api/health").json()
    except httpx.ConnectError:
        sys.exit(f"Server not reachable at {args.base} - run `python cli.py serve` first.")
    print(f"Lemonade ok={h['lemonade'].get('ok')} ({h['lemonade']['chat_model']}), Neo4j ok={h['neo4j'].get('ok')}")

    # 2. unsupported file type is rejected
    rtf = UPLOADS / "unsupported_notes.rtf"
    r = c.post("/api/ingest", files=[("files", (rtf.name, rtf.read_bytes(), MIME[".rtf"]))])
    print(f"\nUpload {rtf.name}: HTTP {r.status_code} {r.json().get('detail')}")
    assert r.status_code == 400, "expected the .rtf upload to be rejected"

    # 3. supported files -> one background job with progress
    files = [f for f in sorted(UPLOADS.iterdir()) if f.suffix in {".txt", ".html", ".pdf", ".csv"}]
    payload = [("files", (f.name, f.read_bytes(), MIME[f.suffix])) for f in files]
    before = c.get("/api/stats").json()
    job_id = c.post("/api/ingest", files=payload).json()["job_id"]
    print(f"\nIngest job {job_id}: {', '.join(f.name for f in files)}")
    t0, last = time.time(), None
    while True:
        j = c.get(f"/api/jobs/{job_id}").json()
        line = f"  {bar(j['progress'])}  {j['message']}"
        if line != last:
            print(line)
            last = line
        if j["status"] in ("done", "error"):
            break
        time.sleep(1.5)
    print(f"  status={j['status']} in {time.time() - t0:.0f}s")
    for res in j.get("result") or []:
        print("   ", res)
    after = c.get("/api/stats").json()
    for k in ("documents", "entities", "relations"):
        print(f"  {k:10} {before[k]:>4} -> {after[k]:>4}")

    # 4. rebuild communities so global search covers the new documents
    job_id = c.post("/api/communities").json()["job_id"]
    while (j := c.get(f"/api/jobs/{job_id}").json())["status"] not in ("done", "error"):
        time.sleep(2)
    print(f"\nCommunities rebuilt: {j.get('result')}")

    # 5. streamed chat (NDJSON): context event (sources + subgraph), then tokens
    print(f"\nQ: {args.question}")
    t0, first = time.time(), None
    with c.stream("POST", "/api/chat", json={"message": args.question, "mode": "auto"}) as resp:
        for raw in resp.iter_lines():
            if not raw:
                continue
            ev = json.loads(raw)
            if ev["type"] == "context":
                g = ev["graph"]
                print(f"[context after {time.time() - t0:.1f}s] mode={ev['mode']}, {len(ev['sources'])} sources, "
                      f"subgraph {len(g['nodes'])} nodes / {len(g['edges'])} edges, "
                      f"seeds: {', '.join(e['name'] for e in ev['entities'][:5])}")
            elif ev["type"] == "token":
                first = first or time.time() - t0
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "error":
                print("\nERROR:", ev["message"])
    print(f"\n[first token {first or 0:.1f}s, total {time.time() - t0:.1f}s]")
    print(f"\nOpen {args.base} to see the same answer with its highlighted subgraph.")


if __name__ == "__main__":
    main()
