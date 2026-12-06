"""Queue an API-format ComfyUI workflow and wait for its images.

    python scripts/run_workflow.py workflows/lemonade_txt2img_api.json --set 1.idea="a castle in the clouds"

--set NODE.INPUT=VALUE overrides an input (VALUE is parsed as JSON when possible).
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid


def call(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workflow")
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    ap.add_argument("--set", action="append", default=[], metavar="NODE.INPUT=VALUE")
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()

    with open(a.workflow, encoding="utf-8-sig") as f:
        wf = json.load(f)
    for s in a.set:
        key, value = s.split("=", 1)
        node, inp = key.split(".", 1)
        try:
            value = json.loads(value)
        except ValueError:
            pass
        wf[node]["inputs"][inp] = value

    try:
        res = call(f"{a.comfy}/prompt", {"prompt": wf, "client_id": uuid.uuid4().hex})
    except urllib.error.HTTPError as e:
        sys.exit(f"ComfyUI rejected the workflow: {e.read().decode()}")
    pid = res["prompt_id"]
    print(f"queued {pid}")

    t0 = time.time()
    while time.time() - t0 < a.timeout:
        hist = call(f"{a.comfy}/history/{pid}")
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                for kind, msg in status.get("messages", []):
                    if kind == "execution_error":
                        sys.exit(f"error in node {msg.get('node_type')}: {msg.get('exception_message')}")
                sys.exit("execution failed")
            for node_id, out in entry.get("outputs", {}).items():
                for img in out.get("images", []):
                    print(f"node {node_id}: output/{img.get('subfolder', '')}{img['filename']}".replace("//", "/"))
                for text in out.get("text", []):
                    print(f"node {node_id}: {text}")
            print(f"done in {time.time() - t0:.1f}s")
            return
        time.sleep(1)
    sys.exit("timed out")


if __name__ == "__main__":
    main()
