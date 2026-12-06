"""Live capture + the demo's scene script.

capture() runs every command shown in the video against the real router and Lemonade.
build_scenes() turns the results into scenes; numbers in the narration come from the capture, and
expect() stops the build if a result doesn't match what the narration says.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo" / "output"
sys.path.insert(0, str(ROOT / "demo"))
import ask  # noqa: E402

PY = sys.executable
MAIN, FALLBACK, DOWN = 8080, 8081, 8082
PROMPTS = {
    "lookup": "What is the capital of France?",
    "sql": "Write a SQL query that returns the top 5 customers by revenue.",
    "proof": "Prove that the square root of 2 is irrational, step by step.",
    "hi": "hi! how are you?",
    "locking": "Analyze the trade-offs between optimistic and pessimistic locking, explain why deadlocks "
               "happen, and give a step by step plan to debug one in Postgres.",
    "stream": "Tell me a fun fact about octopuses.",
}


# ------------------------------------------------------------------ router processes

def _stop_pidfile() -> None:
    pidfile = ROOT / "router.pid"
    if pidfile.exists():
        pid = pidfile.read_text(encoding="utf-8-sig").strip()
        subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True)
        pidfile.unlink()


def _start(port: int, env: dict, log: str) -> subprocess.Popen:
    fh = open(OUT / log, "w", encoding="utf-8")
    p = subprocess.Popen([PY, "main.py"], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                         env={**os.environ, "ROUTER_PORT": str(port), "PYTHONUNBUFFERED": "1", **env})
    for _ in range(150):
        try:
            httpx.get(f"http://127.0.0.1:{port}/stats", timeout=1)
            return p
        except httpx.HTTPError:
            time.sleep(0.2)
    p.kill()
    raise RuntimeError(f"router on port {port} did not start; see {OUT / log}")


def start_detached_main() -> int:
    """Leave the main router running for the user after the demo, as before."""
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    p = subprocess.Popen([PY, "main.py"], cwd=ROOT, creationflags=flags,
                         stdout=open(ROOT / "router.log", "w"), stderr=subprocess.STDOUT)
    (ROOT / "router.pid").write_text(str(p.pid))
    return p.pid


# ------------------------------------------------------------------ capture

def _log_lines(path: Path) -> list:
    lines = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("INFO:") and "HTTP/1.1" not in ln:
            lines.append([["INFO:", "good"], [ln[5:], "text"]])
    return lines


def capture() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    _stop_pidfile()
    time.sleep(1)
    base = f"http://127.0.0.1:{MAIN}"
    procs = []
    cap: dict = {"meta": {}}
    M = cap["meta"]
    try:
        procs.append(_start(MAIN, {}, "router-main.log"))
        procs.append(_start(FALLBACK, {"ROUTER_CONFIG": str(ROOT / "demo" / "fallback.yaml")}, "router-fallback.log"))
        procs.append(_start(DOWN, {"LEMONADE_BASE_URL": "http://127.0.0.1:59999/api/v1",
                                   "ROUTER_CLASSIFIER_MODE": "heuristic"}, "router-down.log"))
        time.sleep(0.5)
        cap["router_log"] = _log_lines(OUT / "router-main.log")

        lem = subprocess.run(["lemonade", "list", "--downloaded"], capture_output=True, text=True, encoding="utf-8")
        rows = []
        for ln in lem.stdout.splitlines():
            if not ln.strip():
                continue
            if ln.startswith("Model Name"):
                rows.append([[ln.rstrip(), "head"]])
            elif set(ln.strip()) == {"-"}:
                rows.append([[ln.rstrip()[:96], "dim"]])
            else:
                name, rest = ln[:40], ln[40:]
                rows.append([[name, "model"], [rest.rstrip(), "text"]])
        cap["lemonade_list"] = rows
        M["installed"] = sorted(m["id"] for m in httpx.get(f"{base}/v1/models").json()["data"])

        cap["tiers"] = ask.tiers_lines(base)
        M["tiers"] = httpx.get(f"{base}/v1/tiers").json()

        for k in ("lookup", "sql", "proof", "locking"):
            M[f"route_{k}"] = {}
            cap[f"route_{k}"] = ask.route_lines(base, PROMPTS[k], meta=M[f"route_{k}"])

        for k in ("hi", "sql", "locking"):
            M[f"chat_{k}"] = {}
            cap[f"chat_{k}"] = ask.chat_lines(base, PROMPTS[k], meta=M[f"chat_{k}"])

        M["stream"] = {}
        head, deltas = ask.stream_chat(base, PROMPTS["stream"], meta=M["stream"])
        cap["stream"] = {"head": head, "deltas": deltas, "footer": ask.stream_footer(deltas)}
        M["stream"]["first"] = deltas[0][0] if deltas else None

        M["force"] = {}
        cap["force"] = ask.chat_lines(base, PROMPTS["hi"], model="router/complex", meta=M["force"])
        M["passthrough"] = {}
        cap["passthrough"] = ask.chat_lines(base, PROMPTS["lookup"], model="Qwen3-4B-GGUF", meta=M["passthrough"])

        sel = subprocess.run(["powershell", "-NoProfile", "-Command", r"Select-String 'Not-A-Real' demo\fallback.yaml"],
                             cwd=ROOT, capture_output=True, text=True)
        cap["fallback_grep"] = [[[ln.rstrip(), "text"]] for ln in sel.stdout.splitlines() if ln.strip()]
        M["fallback"] = {}
        cap["fallback"] = ask.chat_lines(f"http://127.0.0.1:{FALLBACK}", PROMPTS["sql"], meta=M["fallback"])
        M["down"] = {}
        cap["down"] = ask.chat_lines(f"http://127.0.0.1:{DOWN}", "hi", meta=M["down"])

        sdk_src = (ROOT / "demo" / "openai_client.py").read_text(encoding="utf-8").splitlines()
        cap["sdk_src"] = [[[ln, "val"]] for ln in sdk_src]
        sdk = subprocess.run([PY, "demo/openai_client.py"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if sdk.returncode:
            raise RuntimeError("openai_client.py failed:\n" + sdk.stderr)
        cap["sdk_out"] = []
        for ln in sdk.stdout.splitlines():
            left, _, right = ln.partition("->")
            cap["sdk_out"].append([[left, "text"], ["-> ", "dim"], [right.strip(), "model"]])
        M["sdk"] = sdk.stdout

        cap["stats"] = ask.stats_lines(base)
        M["stats"] = httpx.get(f"{base}/stats").json()
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)
    return cap


# ------------------------------------------------------------------ scenes

def expect(cond: bool, what: str) -> None:
    if not cond:
        raise SystemExit(f"narration check failed: {what}. Re-run with fresh capture or adjust the script.")


def s(x: float) -> str:
    return f"{x:.1f}"


def build_scenes(cap: dict) -> list[dict]:
    M = cap["meta"]
    t_simple = M["tiers"]["simple"]["models"]
    expect(any(m["id"] == "Qwen3-8B-GGUF" and not m["available"] for m in M["tiers"]["complex"]["models"]),
           "Qwen3-8B is expected to be missing")
    expect(t_simple[0]["available"], "Qwen3-0.6B should be installed")

    rl, rs, rp = M["route_lookup"], M["route_sql"], M["route_proof"]
    expect(rl["tier"] == "simple" and rl["score"] == 0, f"lookup route {rl['tier']} {rl['score']}")
    expect(rs["tier"] == "medium", f"sql route {rs['tier']}")
    expect(rp["tier"] == "complex" and rp["method"] == "llm", f"proof route {rp['tier']} {rp['method']}")
    expect(M["route_locking"]["method"] == "heuristic" and M["route_locking"]["tier"] == "complex",
           f"locking route {M['route_locking']}")

    ch, cs, cl = M["chat_hi"], M["chat_sql"], M["chat_locking"]
    expect(ch["model"] == "Qwen3-0.6B-GGUF", f"hi served by {ch['model']}")
    expect(cs["model"] == "Qwen3-4B-GGUF", f"sql served by {cs['model']}")
    expect(cl["model"] == "Bonsai-8B-gguf", f"locking served by {cl['model']}")
    expect(M["force"]["model"] == "Bonsai-8B-gguf", "force -> Bonsai")
    expect(M["passthrough"]["model"] == "Qwen3-4B-GGUF" and M["passthrough"]["method"] == "passthrough", "passthrough")
    expect(M["fallback"]["attempts"] == "2" and M["fallback"]["model"] == "Qwen3-4B-GGUF", f"fallback {M['fallback']}")
    expect(M["down"]["status"] == 502, f"down status {M['down']['status']}")
    sdk = M["sdk"].splitlines()
    expect("Qwen3-0.6B" in sdk[0] and "Bonsai" in sdk[1], f"sdk output {sdk}")
    expect(M["stream"]["first"] is not None, "stream produced tokens")

    cmd = lambda text, sync=None: {"cmd": text, **({"sync": sync} if sync is not None else {})}
    out = lambda lines, sync=None: {"out": lines, **({"sync": sync} if sync is not None else {})}
    ask_cmd = lambda args: f'python demo\\ask.py {args}'

    return [
        {"kind": "title", "title": "Intelligent Model Router", "say": [
            "This is the Intelligent Model Router: a small FastAPI service that sends every chat request "
            "to the local model best suited to it.",
            "Everything you'll see runs live on this PC, with Lemonade serving the models.",
        ]},
        {"kind": "diagram", "title": "How it works", "say": [
            "Your app talks to the router exactly the way it talks to OpenAI.",
            "The router scores each request for complexity, from zero to one, and picks a tier.",
            "Simple requests go to Qwen3 0.6B, everyday tasks to Qwen3 4B, and hard reasoning to Bonsai 8B, "
            "all served by Lemonade.",
            "If a model fails, the router falls back to another one, so your app still gets an answer.",
        ]},
        {"kind": "terminal", "title": "Lemonade's models", "say": [
            "Lemonade is already running. These are the models it has downloaded.",
            "The router uses the three chat models. The embedding, reranking and speech models are left alone, "
            "and that speech model is the voice narrating this video.",
        ], "blocks": [cmd("lemonade list --downloaded", 0), out(cap["lemonade_list"])]},
        {"kind": "terminal", "title": "Start the router", "say": [
            "Start the router with python main.py. It listens on port 8080.",
            "In a second terminal, ask for the tiers: each one has a score range and a list of models to try.",
            "Models that aren't installed, like Qwen3 8B, are skipped automatically.",
        ], "blocks": [cmd("python main.py", 0), out(cap["router_log"]), {"clear": True, "sync": 1},
                      cmd(ask_cmd("--tiers")), out(cap["tiers"])]},
        {"kind": "terminal", "title": "Dry run: how requests are scored", "say": [
            "The route endpoint is a dry run. It shows the decision and the reasons, without generating anything.",
            "A capital-city lookup matches the simple pattern and scores zero.",
            f"A SQL query is a writing task with code, so it scores {rs['score']:.2f}: medium.",
            f"A step-by-step proof scores {rp['heuristic_score']:.2f}, right next to a tier boundary, "
            "so Qwen3 4B is asked to settle it, and it picks complex.",
        ], "blocks": [cmd(ask_cmd(f'--route "{PROMPTS["lookup"]}"'), 1), out(cap["route_lookup"]),
                      cmd(ask_cmd(f'--route "{PROMPTS["sql"]}"'), 2), out(cap["route_sql"]),
                      cmd(ask_cmd(f'--route "{PROMPTS["proof"]}"'), 3), out(cap["route_proof"])]},
        {"kind": "terminal", "title": "A simple request", "say": [
            "Now some real requests. A greeting goes to the simple tier.",
            f"Qwen3 0.6B answers in {s(ch['seconds'])} seconds.",
            "Lemonade here keeps one chat model in memory at a time, so switching tiers also means loading a model.",
        ], "blocks": [cmd(ask_cmd(f'"{PROMPTS["hi"]}"'), 0), out(cap["chat_hi"], 1)]},
        {"kind": "terminal", "title": "An everyday task", "say": [
            "The SQL request goes to the medium tier.",
            f"Qwen3 4B writes the query in {s(cs['seconds'])} seconds.",
        ], "blocks": [cmd(ask_cmd(f'"{PROMPTS["sql"]}"'), 0), out(cap["chat_sql"], 1)]},
        {"kind": "terminal", "title": "A hard one", "say": [
            "This one asks for trade-offs, an explanation and a debugging plan. "
            f"It scores {M['route_locking']['heuristic_score']:.2f}, well into the complex tier.",
            f"It goes to Bonsai 8B, the strongest model installed, and the answer arrives in {s(cl['seconds'])} seconds.",
        ], "blocks": [cmd(ask_cmd(f'"{PROMPTS["locking"]}"'), 0), out(cap["chat_locking"], 1)]},
        {"kind": "terminal", "title": "Streaming", "say": [
            "Streaming works too. The router passes tokens through as Lemonade generates them.",
            f"The first token arrived after {s(M['stream']['first'])} seconds.",
        ], "blocks": [cmd(ask_cmd(f'--stream "{PROMPTS["stream"]}"'), 0), {"stream": cap["stream"]}]},
        {"kind": "terminal", "title": "Overrides", "say": [
            "You can always override the router.",
            "Setting the model to router/complex forces a tier, even for a greeting.",
            "And naming a real model skips routing completely.",
        ], "blocks": [cmd(ask_cmd(f'--model router/complex "{PROMPTS["hi"]}"'), 1), out(cap["force"]),
                      cmd(ask_cmd(f'--model Qwen3-4B-GGUF "{PROMPTS["lookup"]}"'), 2), out(cap["passthrough"])]},
        {"kind": "terminal", "title": "Fallbacks", "say": [
            "What if a model fails? This test config puts a model that doesn't exist first in the medium tier.",
            "A second router running it on port 8081 tries that model, gets a 404 from Lemonade, and retries with "
            "Qwen3 4B. Two attempts, and the client still gets its answer.",
            "And when Lemonade itself is unreachable, the router stops after one attempt and says so plainly.",
        ], "blocks": [cmd(r"Select-String 'Not-A-Real' demo\fallback.yaml", 0), out(cap["fallback_grep"]),
                      cmd(ask_cmd(f'--base http://127.0.0.1:{FALLBACK} "{PROMPTS["sql"]}"'), 1), out(cap["fallback"]),
                      cmd(ask_cmd(f'--base http://127.0.0.1:{DOWN} "hi"'), 2), out(cap["down"])]},
        {"kind": "terminal", "title": "Works with the OpenAI SDK", "say": [
            "Existing apps need no changes. This is the official OpenAI Python SDK, with its base URL pointed at the router.",
            "The thank-you goes to the small model, and the proof goes to Bonsai.",
        ], "blocks": [cmd(r"Get-Content demo\openai_client.py", 0), out(cap["sdk_src"]),
                      cmd(r"python demo\openai_client.py", 1), out(cap["sdk_out"])]},
        {"kind": "terminal", "title": "Stats", "say": [
            "Finally, the stats endpoint shows how traffic was split across tiers and models, "
            "with fallbacks, errors and average latency.",
        ], "blocks": [cmd(ask_cmd("--stats"), 0), out(cap["stats"])]},
        {"kind": "outro", "title": "Recap", "say": [
            "To recap: easy requests get fast answers from a small model, hard ones get your strongest model, "
            "and failures fall back automatically.",
            "It's OpenAI compatible, configured in one YAML file, and runs entirely on your own machine.",
            "Start Lemonade, run python main.py, and point your app at port 8080.",
        ]},
    ]
