"""End-to-end check through the API: upload a file, wait for indexing, ask a question.

    python scripts/smoke_test.py path/to/report.pdf "What are the key findings?"
"""
import sys
import time

import requests

BACKEND = "http://127.0.0.1:8080"
path, question = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "Summarize this document."

print(requests.get(f"{BACKEND}/health", timeout=30).json())
with open(path, "rb") as f:
    doc = requests.post(f"{BACKEND}/documents", files={"file": f}, timeout=600).json()
print("uploaded", doc["doc_id"])

while True:
    doc = requests.get(f"{BACKEND}/documents/{doc['doc_id']}", timeout=30).json()
    print(f"  {doc['status']:<10} {doc.get('progress', 0):5.0%}  {doc.get('message', '')}")
    if doc["status"] in ("ready", "error"):
        break
    time.sleep(3)

if doc["status"] == "ready":
    res = requests.post(f"{BACKEND}/chat", json={"question": question, "doc_ids": [doc["doc_id"]]}, timeout=900).json()
    print("\nANSWER:\n", res["answer"])
    print("\nTOOLS:", [s["tool"] for s in res["steps"]], "| mode:", res["mode"])
    for s in res["sources"]:
        print(f"  [{s['id']}] {s['filename']} p{s['page']} {s['kind']} ({s['score']})")
