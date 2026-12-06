"""Small CLI for poking the router, also used to record the demo video.

    python demo/ask.py "hi! how are you?"                 # route + answer
    python demo/ask.py --route "Debug this traceback"     # dry run: tier, score, reasons
    python demo/ask.py --stream "Say hello in French"     # streaming
    python demo/ask.py --model router/complex "hi"        # force a tier
    python demo/ask.py --tiers | --stats
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time

import httpx

BASE = os.environ.get("ROUTER_URL", "http://127.0.0.1:8080")

# A "line" is a list of (text, style) segments; styles map to colours in the terminal and the video.
Line = list[tuple[str, str]]
ANSI = {"dim": "90", "key": "36", "val": "37", "good": "32", "warn": "33", "err": "31",
        "tier": "35;1", "model": "33;1", "text": "0", "head": "1"}


def _clean(text: str) -> str:
    # Drop emoji/astral characters: monospace fonts in terminals and the video can't draw them.
    # Keep Latin text and general punctuation (dashes, quotes, ellipsis); drop symbols/emoji above that.
    return "".join(ch for ch in text if ord(ch) < 0x2190 or ch in "→←").replace("‍", "").replace("️", "")


def wrap(text: str, width: int = 100, max_lines: int = 8, style: str = "text", indent: str = "  ") -> list[Line]:
    out: list[Line] = []
    for para in _clean(text).strip().splitlines():
        for ln in textwrap.wrap(para, width - len(indent)) or [""]:
            out.append([(indent + ln, style)])
    if len(out) > max_lines:
        out = out[:max_lines] + [[(indent + "...", "dim")]]
    return out


def route_lines(base: str, prompt: str, meta: dict | None = None) -> list[Line]:
    r = httpx.post(f"{base}/v1/route", json={"messages": [{"role": "user", "content": prompt}]}, timeout=60).json()
    if meta is not None:
        meta.update(r)
    # For grader decisions the API's score is the chosen tier's midpoint; show the measured score instead.
    score = r["heuristic_score"] if r.get("heuristic_score") is not None else r["score"]
    lines: list[Line] = [
        [("tier   ", "key"), (r["tier"], "tier"), ("   score ", "key"), (f"{score:.2f}", "val"),
         ("   method ", "key"), (r["method"] if r["method"] != "llm" else "llm grader", "val")],
    ]
    for reason in r["reasons"]:
        lines.append([("  - ", "dim"), (reason, "dim")])
    lines.append([("  try: ", "key"), (" -> ".join(c["model"] for c in r["candidates"]), "model")])
    return lines


def chat_lines(base: str, prompt: str, model: str = "auto", tier: str | None = None,
               max_tokens: int = 160, meta: dict | None = None) -> list[Line]:
    headers = {"X-Router-Tier": tier} if tier else {}
    t0 = time.perf_counter()
    r = httpx.post(f"{base}/v1/chat/completions", headers=headers, timeout=600,
                   json={"model": model, "max_tokens": max_tokens,
                         "messages": [{"role": "user", "content": prompt}]})
    dt = time.perf_counter() - t0
    if meta is not None:
        meta.update(status=r.status_code, seconds=dt, tier=r.headers.get("x-router-tier"),
                    model=r.headers.get("x-router-model"), attempts=r.headers.get("x-router-attempts"),
                    method=r.headers.get("x-router-method"))
    if r.status_code != 200:
        detail = r.json().get("detail", r.text)
        msg = detail.get("error") if isinstance(detail, dict) else str(detail)
        lines: list[Line] = [[(f"HTTP {r.status_code}  ", "err"), (msg, "err")]]
        if isinstance(detail, dict):
            for a in detail.get("attempts", []):
                lines.append([("  attempt ", "dim"), (a["model"], "model"), (": " + a["error"][:80], "dim")])
        return lines
    d = r.json()
    h = r.headers
    how = ([("   graded by ", "key"), ("llm", "val")] if h["x-router-method"] == "llm" else
           [("   score ", "key"), (h["x-router-score"][:4], "val"), ("  method ", "key"), (h["x-router-method"], "val")])
    lines = [[("tier ", "key"), (h["x-router-tier"], "tier"), ("  -> ", "dim"), (h["x-router-model"], "model"),
              *how,
              ("  attempts ", "key"), (h["x-router-attempts"], "good" if h["x-router-attempts"] == "1" else "warn"),
              (f"   {dt:.1f}s", "dim")]]
    lines += wrap(d["choices"][0]["message"].get("content") or "(empty)")
    return lines


def stream_chat(base: str, prompt: str, max_tokens: int = 80,
                meta: dict | None = None) -> tuple[Line, list[tuple[float, str]]]:
    """Returns the header line and (seconds_since_request, text) deltas as they arrived."""
    t0 = time.perf_counter()
    deltas: list[tuple[float, str]] = []
    with httpx.stream("POST", f"{base}/v1/chat/completions", timeout=600,
                      json={"model": "auto", "stream": True, "max_tokens": max_tokens,
                            "messages": [{"role": "user", "content": prompt}]}) as r:
        if meta is not None:
            meta.update(tier=r.headers["x-router-tier"], model=r.headers["x-router-model"])
        head: Line = [("tier ", "key"), (r.headers["x-router-tier"], "tier"), ("  -> ", "dim"),
                      (r.headers["x-router-model"], "model"), ("   streaming", "good")]
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                piece = json.loads(line[6:])["choices"][0].get("delta", {}).get("content") or ""
                if piece:
                    deltas.append((time.perf_counter() - t0, _clean(piece)))
    return head, deltas


def stream_footer(deltas: list[tuple[float, str]]) -> list[Line]:
    if not deltas:
        return [[("  (no tokens)", "warn")]]
    return [[(f"  (first token {deltas[0][0]:.2f}s, done {deltas[-1][0]:.2f}s, {len(deltas)} chunks)", "dim")]]


def tiers_lines(base: str) -> list[Line]:
    lines: list[Line] = []
    for name, t in httpx.get(f"{base}/v1/tiers", timeout=30).json().items():
        lines.append([(f"{name:<8}", "tier"), (f"score <= {t['max_score']:.2f}   ", "dim"), (t["description"], "text")])
        for m in t["models"]:
            ok = m["available"]
            lines.append([("          ", "text"), ("installed  " if ok else "missing    ", "good" if ok else "dim"),
                          (m["id"], "model" if ok else "dim")])
    return lines


def stats_lines(base: str) -> list[Line]:
    s = httpx.get(f"{base}/stats", timeout=30).json()
    lines: list[Line] = [[("requests ", "key"), (str(s["requests"]), "val"), ("   errors ", "key"), (str(s["errors"]), "val"),
                          ("   fallbacks ", "key"), (str(s["fallbacks"]), "val")],
                         [("by tier  ", "key"), ("  ".join(f"{k}={v}" for k, v in s["by_tier"].items()), "val")],
                         [("method   ", "key"), ("  ".join(f"{k}={v}" for k, v in s["by_classifier_method"].items()), "val")]]
    for m, v in s["by_model"].items():
        lines.append([("  ", "text"), (f"{m:<18}", "model"), (f"{v['requests']:>3} requests   avg {v['avg_latency_ms'] / 1000:.1f}s", "val")])
    return lines


def _print(lines: list[Line]) -> None:
    color = sys.stdout.isatty() or os.environ.get("FORCE_COLOR")
    for ln in lines:
        print("".join(f"\x1b[{ANSI[s]}m{t}\x1b[0m" if color else t for t, s in ln))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--base", default=BASE)
    p.add_argument("--route", action="store_true", help="dry run: show routing decision only")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--model", default="auto")
    p.add_argument("--tier", help="force a tier via the X-Router-Tier header")
    p.add_argument("--tiers", action="store_true")
    p.add_argument("--stats", action="store_true")
    a = p.parse_args()

    if a.tiers:
        return _print(tiers_lines(a.base))
    if a.stats:
        return _print(stats_lines(a.base))
    if not a.prompt:
        p.error("a prompt is required")
    if a.route:
        return _print(route_lines(a.base, a.prompt))
    if a.stream:
        head, deltas = stream_chat(a.base, a.prompt)
        _print([head] + wrap("".join(t for _, t in deltas), max_lines=12) + stream_footer(deltas))
        return
    _print(chat_lines(a.base, a.prompt, a.model, a.tier))


if __name__ == "__main__":
    main()
