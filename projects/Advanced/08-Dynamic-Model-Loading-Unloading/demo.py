"""Narrated, live demo of dynamic model loading/unloading on Lemonade Server.

Runs a real workload against Lemonade, narrates every step aloud using Lemonade's own
Kokoro TTS, and renders the whole run into a narrated MP4.

    python demo.py                 # live narration + video
    python demo.py --silent        # don't play audio while running (video still narrated)
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from pathlib import Path

from lemonade_dmm.client import LemonadeClient, LemonadeError
from lemonade_dmm.manager import DynamicModelManager, Event
from lemonade_dmm.narrator import Narrator
from lemonade_dmm import video

NARRATOR = "kokoro-v1"
EMBED = "nomic-embed-text-v1-GGUF"
RERANK = "jina-reranker-v1-tiny-en-GGUF"
SMALL_LLM = "Qwen3-0.6B-GGUF"
BIG_LLM = "Qwen3-4B-GGUF"
IMAGE = "SD-Turbo-GGUF"
MODELS = [NARRATOR, EMBED, RERANK, SMALL_LLM, BIG_LLM, IMAGE]

QUERY = "How does the server free memory when a model is no longer needed?"
DOCS = [
    "Idle models are unloaded after a timeout so their memory returns to the system.",
    "Lemonade exposes OpenAI-compatible endpoints for chat, embeddings and images.",
    "Quantized GGUF weights shrink a model's memory footprint at a small cost in quality.",
    "When a new model needs room, the least valuable resident model is evicted first.",
    "The Ryzen AI Max shares one pool of unified memory between the CPU and the GPU.",
]

COLORS = {"load": "\033[92m", "unload": "\033[91m", "pressure": "\033[91m", "idle": "\033[33m",
          "prefetch": "\033[94m", "policy": "\033[93m", "result": "\033[97m", "plan": "\033[90m",
          "warn": "\033[33m", "external": "\033[95m"}


def clean_answer(text: str, limit: int = 170) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "..."


class Recorder:
    """Captures a manager snapshot at every event so the video can replay the run."""

    def __init__(self, mgr: DynamicModelManager):
        self.mgr, self.scenes, self.current = mgr, [], None
        self.log = []

    def on_event(self, ev: Event) -> None:
        stamp = time.strftime("%H:%M:%S", time.localtime(ev.t))
        print(f"  {COLORS.get(ev.kind, '')}[{stamp}] {ev.kind.upper():<8}\033[0m {ev.message}")
        self.log.append({"t": ev.t, "kind": ev.kind, "model": ev.model, "message": ev.message})
        if self.current is not None:
            self.current["steps"].append({"snap": self.mgr.snapshot(MODELS), "kind": ev.kind,
                                          "message": ev.message, "image": ev.extra.get("image")})

    def begin(self, title: str, narration: str) -> None:
        self.current = {"title": title, "narration": narration, "before": self.mgr.snapshot(MODELS), "steps": []}

    def end(self) -> None:
        self.current["after"] = self.mgr.snapshot(MODELS)
        self.scenes.append(self.current)
        self.current = None


def wait_until(cond, timeout: float, poll: float = 0.5) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(poll)
    return cond()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=None, help="Lemonade API base, default http://localhost:13305/api/v1")
    ap.add_argument("--budget", type=float, default=5.0, help="managed memory budget in GB for the demo")
    ap.add_argument("--pressure-budget", type=float, default=1.5, help="budget used to simulate memory pressure")
    ap.add_argument("--reserve", type=float, default=4.0, help="GB of system RAM always kept free")
    ap.add_argument("--voice", default="af_heart", help="Kokoro voice")
    ap.add_argument("--silent", action="store_true", help="do not play narration while running")
    ap.add_argument("--no-video", action="store_true", help="skip rendering the MP4")
    ap.add_argument("--no-restore", action="store_true", help="leave models as the demo ends instead of "
                                                              "reloading the ones that were loaded before")
    ap.add_argument("--out", default="output", help="output folder")
    args = ap.parse_args()

    client = LemonadeClient(args.base_url) if args.base_url else LemonadeClient()
    try:
        health = client.health()
    except Exception as exc:
        print(f"Cannot reach Lemonade Server at {client.base}: {exc}\nStart it with: lemonade-server serve")
        return 1
    available = {m["id"] for m in client.models()}
    missing = [m for m in MODELS if m not in available]
    if missing:
        print("Missing models, pull them first:\n" + "\n".join(f"  lemonade pull {m}" for m in missing))
        return 1
    print(f"Lemonade {health.get('version')} at {client.base}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if NARRATOR not in client.loaded_models():
        client.load(NARRATOR)

    mgr = DynamicModelManager(client, budget_gb=64.0, reserve_gb=args.reserve, idle_ttl_s=None,
                              half_life_s=120.0)
    initially_loaded = list(mgr.loaded)
    rec = Recorder(mgr)
    mgr.listeners.append(rec.on_event)
    mgr.pin(NARRATOR)
    narrator = Narrator(client, out / "clips", voice=args.voice, play=not args.silent)
    mgr.start()

    def scene(title: str, narration: str, action=None) -> None:
        idx = len(rec.scenes)
        print(f"\n\033[93m=== Scene {idx + 1}: {title} ===\033[0m\n  \033[3m{narration}\033[0m")
        rec.begin(title, narration)
        clip, dur = narrator.say(narration, f"{idx:02d}")
        rec.current.update(clip=str(clip), duration=dur)
        if action:
            action()
        time.sleep(0.3)
        rec.end()

    # ------------------------------------------------------------------ scenes
    def clean_slate():
        for name in list(mgr.loaded):
            if name not in mgr.pinned:
                mgr.unload(name, "demo starts from a clean slate")

    def set_policy():
        mgr.set_budget(args.budget, "deliberately tight for the demo")

    def cold_vs_warm():
        _, dt1, cold = mgr.embed(EMBED, [QUERY])
        mgr.emit("result", EMBED, f"Embedding request 1: {dt1:.2f}s ({'cold start' if cold else 'warm'})")
        _, dt2, cold = mgr.embed(EMBED, DOCS)
        mgr.emit("result", EMBED, f"Embedding request 2 ({len(DOCS)} passages): {dt2:.2f}s "
                                  f"({'cold start' if cold else 'warm'})")

    def rerank_pattern():
        res, dt, cold = mgr.rerank(RERANK, QUERY, DOCS)
        best = max(res, key=lambda r: r["relevance_score"])["index"]
        mgr.emit("result", RERANK, f"Rerank {dt:.2f}s ({'cold' if cold else 'warm'}). Top passage: "
                                   f"\"{DOCS[best][:60]}...\"")
        for _ in range(2):
            mgr.embed(EMBED, [QUERY])
            mgr.rerank(RERANK, QUERY, DOCS)
        c = mgr.transitions[EMBED][RERANK]
        total = sum(mgr.transitions[EMBED].values())
        mgr.emit("result", None, f"Workload pattern learned: embedding -> rerank in {c}/{total} transitions")

    def prefetch():
        mgr.unload(RERANK, "demo: simulate the reranker being evicted")
        _, dt, _ = mgr.embed(EMBED, [QUERY])
        mgr.emit("result", EMBED, f"Embedding {dt:.2f}s, reranker loading in parallel")
        _, dt, cold = mgr.rerank(RERANK, QUERY, DOCS)
        mgr.emit("result", RERANK, f"Rerank {dt:.2f}s: " + ("cold start" if cold else "already warm thanks to prefetch"))

    def small_chat():
        text, dt, cold = mgr.chat(SMALL_LLM, "In one short sentence: why unload idle AI models? /no_think",
                                  max_tokens=120)
        mgr.emit("result", SMALL_LLM, f"Qwen3-0.6B ({dt:.1f}s): {clean_answer(text)}")

    def big_chat():
        text, dt, cold = mgr.chat(BIG_LLM, "In one short sentence: what is a KV cache? /no_think", max_tokens=120)
        mgr.emit("result", BIG_LLM, f"Qwen3-4B ({dt:.1f}s): {clean_answer(text)}")

    def image_request():
        b64, dt, cold = mgr.image(IMAGE, "a glass of fresh lemonade with ice on a sunny wooden table, photo")
        path = (out / "lemonade.png").resolve()
        path.write_bytes(base64.b64decode(b64))
        mgr.emit("result", IMAGE, f"SD-Turbo drew a 512x512 image in {dt:.1f}s (load included)",
                 {"image": str(path)})

    def workload_shift():
        prompts = ["In one short sentence: what is quantization? /no_think",
                   "In one short sentence: what is unified memory? /no_think",
                   "In one short sentence: why does model size matter? /no_think"]
        for i, p in enumerate(prompts, 1):
            text, dt, cold = mgr.chat(BIG_LLM, p, max_tokens=120)
            mgr.emit("result", BIG_LLM, f"Chat {i} ({dt:.1f}s{', cold' if cold else ''}): {clean_answer(text, 110)}")

    def memory_pressure():
        mgr.set_budget(args.pressure_budget, "simulating another app taking memory")
        wait_until(lambda: mgr.used_gb() <= mgr.budget_gb, 20)

    def idle_timeout():
        mgr.set_idle_ttl(10)
        wait_until(lambda: set(mgr.loaded) <= mgr.pinned, 45)

    try:
        scene("Introduction",
              "Welcome. This demo shows dynamic model loading and unloading on Lemonade Server, running "
              "locally on an AMD Ryzen AI Max machine. A small Python manager sits in front of Lemonade. "
              "It loads models only when a request needs them, and unloads them when they go idle or when "
              "memory runs short. Even this voice is Kokoro, served by the same Lemonade server, so the "
              "manager pins it and never evicts it. First, we unload every other model to start from a "
              "clean slate.", clean_slate)
        scene("Memory policy",
              "Next, the policy. This machine has sixty four gigabytes, but we give the manager a "
              "deliberately tight budget of five gigabytes so you can watch it make decisions. It estimates "
              "each model's footprint from its download size, plus overhead for runtime buffers. Before "
              "every load, it checks both that budget and the free memory the operating system reports.",
              set_policy)
        scene("Load on demand",
              "A retrieval workload arrives. The first request needs the nomic embedding model, which is "
              "not loaded, so the manager loads it on demand. That first call pays the cold start cost. "
              "The second call finds the model already warm and returns much faster.", cold_vs_warm)
        scene("Learning the workload",
              "The pipeline then reranks the passages with a tiny Jina reranker, which also loads on "
              "demand. We repeat the embed then rerank pattern a few times. Every time a request switches "
              "from one model to another, the manager records the transition.", rerank_pattern)
        scene("Workload-aware prefetch",
              "The manager has now seen that embedding requests are always followed by a rerank. To show "
              "what it does with that, we unload the reranker. When the next embedding request arrives, "
              "the manager prefetches the reranker in the background, in parallel with the embedding call, "
              "so the rerank that follows is already warm.", prefetch)
        scene("Chat on demand",
              "Now a user opens a chat. The small Qwen three, zero point six billion parameter model, is "
              "loaded on demand and answers the question.", small_chat)
        scene("Slot limits",
              "The user switches to the larger Qwen three, four billion parameter model, for a harder "
              "question. Lemonade serves one chat model at a time, so the manager explicitly unloads the "
              "small model to make way, then loads the four billion model.", big_chat)
        scene("Eviction by value per gigabyte",
              "Then an image request arrives for SD Turbo, which needs about two and a half gigabytes. That "
              "does not fit in the budget. The manager ranks loaded models by recent demand per gigabyte. "
              "The embedding and reranking models are small and busy, so they stay. The large chat model "
              "has served only one request, so evicting it frees the most memory for the least lost value. "
              "SD Turbo loads and draws the picture.", image_request)
        scene("Workload shift",
              "The workload shifts back to chat, with three questions in a row for the four billion "
              "model. The manager needs room again. This time SD Turbo is the large, low demand model, "
              "so it is evicted and the chat model comes back.", workload_shift)
        scene("Memory pressure",
              "Now imagine another application grabs a big chunk of memory. We simulate that by shrinking "
              "the budget from five gigabytes to one and a half. The background monitor notices that usage "
              "is over budget and sheds models, lowest value per gigabyte first, until everything fits. "
              "The pinned narrator, and any model another app loaded, are never touched.", memory_pressure)
        scene("Idle timeout",
              "Finally, idle timeout. In production you might unload a model after fifteen minutes "
              "without traffic. For the demo we set the timeout to ten seconds. Once the remaining models "
              "sit unused that long, the monitor unloads them and returns their memory to the system.",
              idle_timeout)
        scene("Summary",
              "That is the full loop. Models load on demand. Models that are usually used together get "
              "prefetched. When a new model needs room, the least valuable memory is reclaimed first. The "
              "monitor sheds models under memory pressure and unloads idle ones automatically. Everything "
              "runs through Lemonade's load and unload endpoints. Thanks for watching.")
    except (LemonadeError, KeyboardInterrupt) as exc:
        print(f"\nDemo stopped: {exc}")
    finally:
        mgr.stop()

    (out / "events.json").write_text(json.dumps(rec.log, indent=2), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"models": MODELS, "scale_gb": max(args.budget * 1.15, 4.0),
                                              "scenes": rec.scenes}, indent=1), encoding="utf-8")
    transcript = "\n\n".join(f"## {i + 1}. {s['title']}\n\n{s['narration']}" for i, s in enumerate(rec.scenes))
    (out / "transcript.md").write_text("# Narration transcript\n\n" + transcript + "\n", encoding="utf-8")

    if not args.no_video and rec.scenes:
        print("\nRendering narrated video...")
        try:
            path = video.build_video(rec.scenes, out, MODELS, scale_gb=max(args.budget * 1.15, 4.0))
        except Exception as exc:  # still restore models below
            print(f"Video rendering failed: {exc}  (re-render later with: python render.py)")
            path = None
    if not args.no_video and rec.scenes and path:
        print(f"Video: {path.resolve()}")

    if not args.no_restore:
        now_loaded = client.loaded_models()
        todo = [m for m in initially_loaded if m not in now_loaded]
        if todo:
            print("\nRestoring models that were loaded before the demo: " + ", ".join(todo))
            for m in todo:
                try:
                    client.load(m)
                except LemonadeError as exc:
                    print(f"  could not reload {m}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
