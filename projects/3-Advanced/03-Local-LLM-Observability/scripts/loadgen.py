"""Generate chat traffic through the llmobs measuring proxy so the dashboard has data.

    .venv\\Scripts\\python scripts\\loadgen.py --requests 40 --concurrency 2
"""
import argparse
import json
import random
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Explain what a KV cache is in two sentences.",
    "Write a haiku about GPUs.",
    "List five prime numbers and explain why they are prime.",
    "Summarize the plot of a heist movie you invent, in one paragraph.",
    "What is the difference between latency and throughput?",
    "Write a Python function that reverses a string, with a docstring.",
]


def loaded_llm(base: str) -> str:
    with urllib.request.urlopen(base + "/api/v1/health", timeout=5) as r:
        h = json.loads(r.read())
    for m in h.get("all_models_loaded") or []:
        if m.get("type") == "llm":
            return m["model_name"]
    raise SystemExit("No LLM loaded in Lemonade - pass --model or run: lemonade load <model>")


def one(base: str, model: str, max_tokens: int, stream: bool) -> tuple[float, int]:
    body = json.dumps({"model": model, "stream": stream, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": random.choice(PROMPTS)}]}).encode()
    req = urllib.request.Request(base + "/api/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        r.read()
        return time.perf_counter() - t, r.status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="http://127.0.0.1:13306")
    ap.add_argument("--model", default="")
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--non-stream-ratio", type=float, default=0.2)
    a = ap.parse_args()
    model = a.model or loaded_llm(a.proxy)
    print(f"model={model} requests={a.requests} concurrency={a.concurrency} via {a.proxy}")
    lat = []
    with ThreadPoolExecutor(a.concurrency) as ex:
        futs = [ex.submit(one, a.proxy, model, a.max_tokens, random.random() >= a.non_stream_ratio)
                for _ in range(a.requests)]
        for i, f in enumerate(futs, 1):
            try:
                d, status = f.result()
                lat.append(d)
                print(f"[{i:>3}/{a.requests}] {status} {d:6.2f}s")
            except Exception as e:
                print(f"[{i:>3}/{a.requests}] error: {e}")
    if lat:
        print(f"done: p50={statistics.median(lat):.2f}s max={max(lat):.2f}s")


if __name__ == "__main__":
    main()
