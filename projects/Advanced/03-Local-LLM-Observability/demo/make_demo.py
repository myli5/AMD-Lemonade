"""Build a narrated demo video of the Local LLM Observability stack.

    .venv\\Scripts\\python demo\\make_demo.py            # full run (restarts the stack, records, renders)
    .venv\\Scripts\\python demo\\make_demo.py --no-restart

Pipeline:
  1. Capture real terminal output (stop/start, listening ports, proxy request).
  2. Narrate every sentence with Kokoro TTS served by the same Lemonade server.
  3. Drive Microsoft Edge with Playwright through slides, every port and the Grafana
     dashboard while a load generator runs; frames come from the CDP screencast.
  4. Mux frames + narration (placed at the exact moment each caption appeared) with ffmpeg.
Output: demo/out/local-llm-observability-demo.mp4
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
BUILD = DEMO / "build"
OUT = DEMO / "out"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LEMONADE = "http://127.0.0.1:13305"
W, H = 1920, 1080
FPS = 30
VOICE = "af_heart"

# ---------------------------------------------------------------------------
# 1. Real terminal captures
# ---------------------------------------------------------------------------


def ps(command: str, out: Path) -> str:
    """Run PowerShell, sending output to a file (child processes may keep pipes open)."""
    with open(out, "w", encoding="utf-8") as f:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                       cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=False)
    return out.read_text(encoding="utf-8", errors="replace").rstrip()


def capture_terminal(restart: bool) -> dict[str, list[str]]:
    cap = BUILD / "captures"
    cap.mkdir(parents=True, exist_ok=True)
    caps = {}
    if restart:
        stop = ps(r".\scripts\stop.ps1", cap / "stop.txt")
        start = ps(r".\scripts\start.ps1", cap / "start.txt")
        caps["start"] = ["PS> .\\scripts\\stop.ps1", *stop.splitlines(), "", "PS> .\\scripts\\start.ps1", *start.splitlines()]
    elif (cap / "start.txt").exists():
        caps["start"] = ["PS> .\\scripts\\start.ps1", *(cap / "start.txt").read_text(encoding="utf-8").splitlines()]
    else:
        caps["start"] = ["PS> .\\scripts\\start.ps1", "(stack already running)"]

    ports = ps(
        "Get-NetTCPConnection -State Listen | Where-Object LocalPort -in 13305,13306,9877,9090,3000 | "
        "Sort-Object LocalPort -Unique | Select-Object LocalAddress, LocalPort, OwningProcess, "
        "@{n='Process';e={(Get-Process -Id $_.OwningProcess).ProcessName}} | Format-Table -AutoSize | Out-String -Width 120",
        cap / "ports.txt")
    caps["ports"] = ["PS> Get-NetTCPConnection -State Listen | ? LocalPort -in 13305,13306,9877,9090,3000"] + \
        [l for l in ports.splitlines() if l.strip()]

    lg = ps(r".venv\Scripts\python scripts\loadgen.py --requests 4 --max-tokens 120 --non-stream-ratio 0", cap / "proxy1.txt")
    grep = "curl.exe -s http://127.0.0.1:9877/metrics | Select-String '^llmobs_(last_|requests_total).*proxy'"
    mt = ps(f"{grep} | ForEach-Object {{ $_.Line }}", cap / "proxy2.txt")
    caps["proxy"] = (["PS> python scripts\\loadgen.py --requests 4      # sends chat requests to :13306"]
                     + lg.splitlines()
                     + ["", f"PS> {grep}"]
                     + [l for l in mt.splitlines() if l.strip()][:8])
    return caps


# ---------------------------------------------------------------------------
# 2. Narration (Kokoro via Lemonade)
# ---------------------------------------------------------------------------

SAY = [  # caption text -> what the TTS should pronounce
    (r"\b13305\b", "one three three oh five"), (r"\b13306\b", "one three three oh six"),
    (r"\b9877\b", "ninety-eight seventy-seven"), (r"\b9090\b", "ninety ninety"),
    (r"\b3000\b", "three thousand"), (r"llama\.cpp", "llama C P P"), (r"\bp50\b", "P fifty"),
    (r"\bp95\b", "P ninety-five"), (r"\bp99\b", "P ninety-nine"), (r"start\.ps1", "start dot P S one"),
    (r"stop\.ps1", "stop dot P S one"), (r"\bllmobs\b", "L L M obs"), (r"\bTTS\b", "T T S"),
    (r"\bLLM\b", "L L M"), (r"\bRAM\b", "ram"), (r"\bOpenAI\b", "Open A I"),
]


def tts_text(caption: str) -> str:
    s = caption
    for pat, rep in SAY:
        s = re.sub(pat, rep, s)
    return s


def synth(text: str) -> tuple[Path, float]:
    d = BUILD / "audio"
    d.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{VOICE}|{text}".encode()).hexdigest()[:16]
    wav = d / f"{key}.wav"
    if not wav.exists():
        body = json.dumps({"model": "kokoro-v1", "input": text, "voice": VOICE, "response_format": "wav"}).encode()
        req = urllib.request.Request(LEMONADE + "/api/v1/audio/speech", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            wav.write_bytes(r.read())
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)],
                               capture_output=True, text=True, check=True).stdout.strip())
    return wav, dur


# ---------------------------------------------------------------------------
# 3. Slides
# ---------------------------------------------------------------------------

CSS = """
*{box-sizing:border-box} html,body{margin:0;height:100%;background:#0b0c10;color:#e6e6e6;
font-family:'Segoe UI',Inter,system-ui,sans-serif} .wrap{padding:90px 120px;height:100%}
h1{font-size:76px;margin:0 0 18px;font-weight:650;letter-spacing:-1px} h2{font-size:46px;margin:0 0 36px;font-weight:600}
.sub{font-size:30px;color:#9c9c9c} .accent{color:#338ced}
.chips{display:flex;gap:18px;margin-top:60px} .chip{border:1px solid #303030;border-radius:999px;padding:12px 26px;font-size:24px;color:#cfcfcf}
.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:22px;margin-top:20px}
.card{background:#16171d;border:1px solid #2a2b33;border-radius:16px;padding:28px 24px;opacity:0;transform:translateY(16px);animation:in .6s forwards}
.card .port{font-family:'Cascadia Mono',Consolas,monospace;font-size:44px;color:#338ced;font-weight:600}
.card .name{font-size:27px;margin:10px 0 8px;font-weight:600} .card .what{font-size:20px;color:#9c9c9c;line-height:1.4}
.flow{margin-top:56px;font-family:'Cascadia Mono',Consolas,monospace;font-size:25px;color:#cfcfcf;line-height:1.9;
background:#111217;border:1px solid #2a2b33;border-radius:14px;padding:26px 34px;opacity:0;animation:in .8s 2.5s forwards}
@keyframes in{to{opacity:1;transform:none}}
.term{background:#0c0c0c;border:1px solid #333;border-radius:12px;height:calc(100% - 110px);overflow:hidden;
font-family:'Cascadia Mono',Consolas,monospace;font-size:24px;line-height:1.5;padding:26px 32px;white-space:pre}
.bar{height:44px;background:#1f1f1f;border-radius:12px 12px 0 0;margin-bottom:-1px;display:flex;align-items:center;padding-left:18px;gap:9px;color:#9c9c9c;font-size:18px}
.dot{width:13px;height:13px;border-radius:50%;background:#444} .l{opacity:0} .cmd{color:#f2c94c} .ok{color:#53c556} .url{color:#6aabf1}
"""


def page_html(body: str, script: str = "") -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}<script>{script}</script></body></html>"


def slide_title() -> str:
    return page_html("""<div class='wrap' style='display:flex;flex-direction:column;justify-content:center'>
      <div class='sub'>Demo</div><h1>Local LLM <span class='accent'>Observability</span></h1>
      <div class='sub'>Tokens/sec &middot; latency &middot; memory &middot; GPU utilization</div>
      <div class='chips'><div class='chip'>Lemonade</div><div class='chip'>Prometheus</div><div class='chip'>Grafana</div>
      <div class='chip'>Windows &middot; Radeon 8060S</div></div></div>""")


PORTS = [("13305", "Lemonade", "Serves the models. Built-in /metrics"),
         ("13306", "llmobs proxy", "Times every request: TTFT, latency, tok/s"),
         ("9877", "llmobs exporter", "Histograms + GPU, memory per model"),
         ("9090", "Prometheus", "Scrapes every 5 s. Rules & alerts"),
         ("3000", "Grafana", "The dashboard")]


def slide_ports() -> str:
    cards = "".join(
        f"<div class='card' style='animation-delay:{0.3 + i * 0.35:.2f}s'><div class='port'>:{p}</div>"
        f"<div class='name'>{n}</div><div class='what'>{w}</div></div>" for i, (p, n, w) in enumerate(PORTS))
    flow = ("your app &#8594; <span class='accent'>:13306</span> proxy &#8594; <span class='accent'>:13305</span> Lemonade &#8594; llama-server<br>"
            "Prometheus <span class='accent'>:9090</span> &#8592; scrapes :13305/metrics + :9877/metrics &#8592; Windows GPU counters<br>"
            "Grafana <span class='accent'>:3000</span> &#8592; queries Prometheus")
    return page_html(f"<div class='wrap'><h2>Architecture &amp; ports</h2><div class='grid'>{cards}</div><div class='flow'>{flow}</div></div>")


def slide_terminal(title: str, lines: list[str]) -> str:
    def fmt(l: str) -> str:
        e = html.escape(l)
        if l.startswith("PS>"):
            return f"<span class='cmd'>{e}</span>"
        e = re.sub(r"(https?://[^\s<]+)", r"<span class='url'>\1</span>", e)
        return re.sub(r"\b(ready|200|UP)\b", r"<span class='ok'>\1</span>", e)
    body = "".join(f"<div class='l'>{fmt(l) or '&nbsp;'}</div>" for l in lines)  # no \n: .term is white-space:pre
    js = """const ls=[...document.querySelectorAll('.l')];let i=0;
      (function next(){if(i>=ls.length)return;const el=ls[i++];el.style.opacity=1;
      setTimeout(next, el.textContent.startsWith('PS>')?650:110)})();"""
    return page_html(f"<div class='wrap' style='padding-top:60px'><h2>{html.escape(title)}</h2>"
                     f"<div class='bar'><span class='dot'></span><span class='dot'></span><span class='dot'></span>&nbsp; PowerShell &mdash; ln-local-LLM-Observability</div>"
                     f"<div class='term'>{body}</div></div>", js)


def slide_end() -> str:
    return page_html("""<div class='wrap' style='display:flex;flex-direction:column;justify-content:center'>
      <h1>Start &#8594; point &#8594; watch</h1>
      <div class='flow' style='animation-delay:.3s;font-size:30px'>
      <span class='cmd' style='color:#f2c94c'>PS&gt; .\\scripts\\start.ps1</span><br>
      base_url = <span class='accent'>http://127.0.0.1:13306/api/v1</span><br>
      dashboard &#8594; <span class='accent'>http://127.0.0.1:3000/d/local-llm-observability</span><br>
      <span style='color:#f2c94c'>PS&gt; .\\scripts\\stop.ps1</span></div></div>""")


# ---------------------------------------------------------------------------
# Overlay (caption + port badge), injected into every page
# ---------------------------------------------------------------------------

OVERLAY_JS = """
if (location.port === '9090') { try { localStorage.setItem('mantine-color-scheme-value', 'dark'); } catch(e) {} }
window.__demo = function(caption, badge){
  let c = document.getElementById('__cap'), b = document.getElementById('__badge');
  if(!c){
    const st = document.createElement('style');
    st.textContent = `#__cap{position:fixed;left:50%;bottom:34px;transform:translateX(-50%);max-width:1500px;
      background:rgba(8,8,12,.86);color:#fff;font:500 30px/1.35 'Segoe UI',system-ui,sans-serif;padding:14px 28px;
      border-radius:12px;z-index:2147483647;text-align:center;box-shadow:0 6px 30px rgba(0,0,0,.5);transition:opacity .2s}
      #__badge{position:fixed;right:28px;top:22px;z-index:2147483647;background:#338ced;color:#fff;
      font:600 22px/1 'Cascadia Mono',Consolas,monospace;padding:11px 18px;border-radius:999px;box-shadow:0 4px 20px rgba(0,0,0,.45)}`;
    document.documentElement.appendChild(st);
    c = document.createElement('div'); c.id='__cap'; document.documentElement.appendChild(c);
    b = document.createElement('div'); b.id='__badge'; document.documentElement.appendChild(b);
  }
  c.textContent = caption || ''; c.style.opacity = caption ? 1 : 0;
  b.textContent = badge || ''; b.style.display = badge ? 'block' : 'none';
};
"""

HIGHLIGHT_JS = """(pats) => {
  const pre = document.querySelector('pre'); if(!pre) return;
  document.body.style.background='#0b0c10'; pre.style.cssText='color:#cfcfcf;font:17px/1.55 Cascadia Mono,Consolas,monospace;padding:70px 40px 160px;white-space:pre-wrap';
  const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;');
  let h = esc(pre.textContent).replace(/^(# (HELP|TYPE).*)$/gm,'<span style="color:#666">$1</span>');
  for(const p of pats) h = h.replace(new RegExp('^(' + p + '.*)$','gm'), '<mark style="background:#1b3f6e;color:#fff">$1</mark>');
  pre.innerHTML = h;
}"""


# ---------------------------------------------------------------------------
# Recorder: CDP screencast -> JPEG frames with timestamps
# ---------------------------------------------------------------------------


class Recorder:
    def __init__(self, page: Page, frames_dir: Path) -> None:
        self.page, self.dir = page, frames_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cdp = page.context.new_cdp_session(page)
        self.frames: list[tuple[float, Path]] = []
        self.last = 0.0
        self.cdp.on("Page.screencastFrame", self._on_frame)

    def _on_frame(self, ev) -> None:
        now = time.time()
        if now - self.last >= 1 / FPS - 0.004:
            p = self.dir / f"f{len(self.frames):06d}.jpg"
            import base64
            p.write_bytes(base64.b64decode(ev["data"]))
            self.frames.append((now, p))
            self.last = now
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception:
            pass

    def start(self) -> None:
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": W, "maxHeight": H})

    def stop(self) -> None:
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass

    def restart(self) -> None:
        self.stop()
        self.start()

    def nudge(self) -> None:
        """Force a fresh frame (screencast only emits on change)."""
        self.page.evaluate("document.documentElement.style.outline = document.documentElement.style.outline ? '' : '0px solid transparent'")


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------


@dataclass
class Scene:
    name: str
    badge: str
    sentences: list[str]
    setup: Callable[[Page], None]
    actions: dict[int, Callable[[Page], None]] = field(default_factory=dict)


def goto(url: str, wait: str = "load", settle: int = 600):
    def f(page: Page):
        page.goto(url, wait_until=wait)
        page.wait_for_timeout(settle)
    return f


def show_html(name: str, content: str):
    path = BUILD / "slides" / f"{name}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return goto(path.as_uri(), settle=300)


def metrics_page(url: str, pats: list[str]):
    def f(page: Page):
        page.goto(url)
        page.evaluate(HIGHLIGHT_JS, pats)
        page.wait_for_timeout(300)
    return f


def scroll_to_mark(prefix: str, offset: int = 140):
    """Smooth-scroll to the first highlighted metric line starting with prefix."""
    def f(page: Page):
        y = page.evaluate("""([p,o]) => {const m=[...document.querySelectorAll('mark')].find(e => e.textContent.startsWith(p));
            return m ? m.getBoundingClientRect().top + scrollY - o : null}""", [prefix, offset])
        if y is not None:
            smooth_scroll_to(page, y)
    return f


def smooth_scroll_to(page: Page, y: float, ms: int = 1400) -> None:
    page.evaluate("""([y,ms]) => new Promise(res => {
      const el = document.scrollingElement, s = el.scrollTop, d = y - s, t0 = performance.now();
      (function step(t){const k=Math.min(1,(t-t0)/ms), e=k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2;
        el.scrollTop = s + d*e; k<1 ? requestAnimationFrame(step) : res();})(t0);})""", [y, ms])


def grafana_scroll(title: str, top: int = 60):
    """Wheel-scroll the dashboard until the row with this title sits near the top."""
    def f(page: Page):
        loc = page.get_by_text(title, exact=True).first
        page.mouse.move(W / 2, H / 2)
        deadline = time.time() + 8
        while time.time() < deadline:
            try:  # Grafana re-renders on refresh; never block on a detached element
                box = loc.bounding_box(timeout=1000)
            except Exception:
                box = None
            if not box:
                page.mouse.wheel(0, 300)
                page.wait_for_timeout(60)
                continue
            delta = box["y"] - top
            if abs(delta) < 12:
                break
            step = max(-110, min(110, delta * 0.25 if abs(delta) > 40 else delta))
            page.mouse.wheel(0, step)
            page.wait_for_timeout(22)
        page.wait_for_timeout(900)  # let lazily loaded panels render
    return f


def grafana_ready(url: str):
    def f(page: Page):
        page.goto(url, wait_until="domcontentloaded")
        page.get_by_text("Loaded LLM", exact=True).first.wait_for(timeout=30000)
        # data actually flowing (Lemonade stat shows UP), not just the layout
        page.get_by_text("UP", exact=True).first.wait_for(timeout=60000)
        page.wait_for_timeout(2500)
    return f


def hover_panel(title: str, steps: int = 40):
    def f(page: Page):
        loc = page.get_by_text(title, exact=True).first
        try:
            box = loc.bounding_box(timeout=1000)
        except Exception:
            box = None
        if not box:
            return
        y = box["y"] + 130
        x0 = box["x"] + 60
        for i in range(steps):
            page.mouse.move(x0 + i * 13, y)
            page.wait_for_timeout(35)
    return f


def build_scenes(caps: dict[str, list[str]]) -> list[Scene]:
    dash = "http://127.0.0.1:3000/d/local-llm-observability?orgId=1&kiosk&from=now-15m&to=now&refresh=5s"
    prom_q = ("http://127.0.0.1:9090/query?g0.expr=" + urllib.request.quote("lemonade:decode_tokens_per_second:avg1m")
              + "&g0.tab=graph&g0.range_input=15m&g0.show_tree=0")
    return [
        Scene("title", "", [
            "Local LLM observability.",
            "In this demo, we monitor a local Lemonade server: tokens per second, latency, memory, and GPU utilization, using Prometheus and Grafana, running natively on Windows.",
            "Even this narration is generated by the Kokoro TTS model, served by the same Lemonade server we're monitoring.",
        ], show_html("title", slide_title())),
        Scene("ports", "", [
            "Here is the architecture, built around five ports.",
            "Lemonade serves the models on port 13305, and publishes its own Prometheus metrics.",
            "Our companion, llmobs, runs a measuring proxy on port 13306, and an exporter on port 9877.",
            "Prometheus scrapes everything on port 9090, and Grafana draws the dashboard on port 3000.",
        ], show_html("ports", slide_ports())),
        Scene("start", "", [
            "Let's start from a clean slate.",
            "The start.ps1 script launches the exporter, Prometheus, and Grafana in the background.",
            "It waits until each one reports healthy, then prints the URLs.",
        ], show_html("start", slide_terminal("1 · Start the stack", caps["start"]))),
        Scene("listen", "", [
            "A quick check confirms all five ports are listening, each owned by its process.",
            "Lemonade Server, Python for llmobs, Prometheus, and Grafana.",
        ], show_html("listen", slide_terminal("2 · Every port is listening", caps["ports"]))),
        Scene("lemonade", "localhost:13305/metrics", [
            "Port 13305 is Lemonade itself.",
            "Its built-in metrics endpoint already reports tokens per second and time to first token for each model,",
            "plus token counters, llama.cpp backend counters, and system CPU, memory, and GPU usage.",
            "But it only keeps the latest value, so there are no percentiles.",
        ], metrics_page(LEMONADE + "/metrics", ["lemonade_model_tokens_per_second", "lemonade_model_time_to_first_token",
                                                "lemonade_(cpu|memory|gpu|vram)_"]),
            {1: scroll_to_mark("lemonade_model_time_to_first_token", 260), 2: scroll_to_mark("lemonade_cpu", 420)}),
        Scene("proxy", "localhost:13306", [
            "That's why traffic goes through the measuring proxy on port 13306.",
            "It forwards every request unchanged, streaming included, and times each one.",
            "Here, four chat requests went through it, and the exporter already shows their decode speed and time to first token.",
            "Any OpenAI compatible client just points its base URL at this port.",
        ], show_html("proxy", slide_terminal("3 · The measuring proxy on :13306", caps["proxy"]))),
        Scene("llmobs", "localhost:9877/metrics", [
            "Port 9877 is the llmobs exporter.",
            "These are the latency histograms the proxy builds for every request.",
            "And from Windows GPU counters: utilization per engine and per model process, plus GPU and system memory for each model.",
        ], metrics_page("http://127.0.0.1:9877/metrics", ["llmobs_time_to_first_token_seconds_bucket", "llmobs_gpu_",
                                                          "llmobs_process_gpu_", "llmobs_process_memory"]),
            {1: scroll_to_mark("llmobs_time_to_first_token_seconds_bucket"),
             2: scroll_to_mark("llmobs_gpu_engine", 200)}),
        Scene("targets", "localhost:9090/targets", [
            "Prometheus on port 9090 scrapes all three targets every five seconds.",
            "Lemonade, llmobs, and Prometheus itself are all up.",
        ], goto("http://127.0.0.1:9090/targets", settle=1500)),
        Scene("promql", "localhost:9090/query", [
            "Recording rules precompute the numbers we care about,",
            "like decode tokens per second for each model, computed from llama.cpp's own counters.",
        ], goto(prom_q, settle=2500)),
        Scene("alerts", "localhost:9090/alerts", [
            "Alert rules watch for trouble:",
            "Lemonade going down, slow first tokens, low throughput, errors, memory pressure, and GPU saturation.",
        ], goto("http://127.0.0.1:9090/alerts", settle=1500)),
        Scene("overview", "localhost:3000  Grafana", [
            "And finally, Grafana on port 3000.",
            "A load generator is sending real chat requests through the proxy right now.",
            "The top row is the headline: Lemonade is up, which model is loaded, its decode speed,",
            "the p95 time to first token, GPU utilization, and host memory.",
        ], grafana_ready(dash)),
        Scene("throughput", "localhost:3000  Grafana", [
            "Throughput.",
            "Decode tokens per second from llama.cpp's own counters, next to the per-request median measured by the proxy.",
            "Then the aggregate token rate, requests per second, prompt processing speed, and requests in flight.",
        ], grafana_scroll("Throughput: tokens/sec")),
        Scene("latency", "localhost:3000  Grafana", [
            "Latency.",
            "Time to first token, and end-to-end latency, at p50, p95, and p99.",
            "A heatmap shows the full distribution, and inter-token latency tracks the gap between tokens.",
        ], grafana_scroll("Latency"), {1: hover_panel("Time to first token")}),
        Scene("gpu", "localhost:3000  Grafana", [
            "GPU.",
            "Utilization per engine on the Radeon adapter, and per model process, so you can see exactly which model is busy.",
            "Below that, GPU memory. On this integrated GPU, most of the model lives in shared memory.",
        ], grafana_scroll("GPU")),
        Scene("memory", "localhost:3000  Grafana", [
            "Memory and CPU: host RAM, the private memory of each model process, and CPU load.",
        ], grafana_scroll("Memory & CPU")),
        Scene("models", "localhost:3000  Grafana", [
            "The models table pulls it together:",
            "what's loaded, its latest speed and first token time, request counts, and RAM and GPU memory per model.",
            "Any firing alerts appear right below.",
        ], grafana_scroll("Models & alerts")),
        Scene("end", "", [
            "That's the whole stack.",
            "Start it with one script, point your apps at port 13306, and watch the dashboard.",
            "Stop it any time with stop.ps1.",
        ], show_html("end", slide_end())),
    ]


# ---------------------------------------------------------------------------
# 4. Record + render
# ---------------------------------------------------------------------------


def record(scenes: list[Scene]) -> tuple[list[tuple[float, Path]], list[tuple[float, Path]], float, float]:
    frames_dir = BUILD / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    clips: list[tuple[float, Path]] = []  # (wall time, wav)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=["--hide-scrollbars"])
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1)
        ctx.add_init_script(OVERLAY_JS)
        page = ctx.new_page()
        rec = Recorder(page, frames_dir)
        page.goto((BUILD / "slides" / "title.html").as_uri())
        rec.start()
        t0 = time.time()
        page.wait_for_timeout(500)
        for sc in scenes:
            print(f"  scene {sc.name:<11} at {time.time() - t0:6.1f}s", flush=True)
            page.evaluate("window.__demo && window.__demo('', '')")
            sc.setup(page)
            rec.restart()
            page.evaluate("([b]) => window.__demo('', b)", [sc.badge])
            page.wait_for_timeout(250)
            for i, sentence in enumerate(sc.sentences):
                wav, dur = synth(tts_text(sentence))
                page.evaluate("([c,b]) => window.__demo(c, b)", [sentence, sc.badge])
                start = time.time()
                clips.append((start, wav))
                if i in sc.actions:
                    sc.actions[i](page)
                remaining = dur + 0.35 - (time.time() - start)
                # keep frames flowing on static pages, so timing stays exact
                while remaining > 0:
                    step = min(remaining, 0.5)
                    page.wait_for_timeout(int(step * 1000))
                    rec.nudge()
                    remaining = dur + 0.35 - (time.time() - start)
            page.wait_for_timeout(450)
        page.evaluate("window.__demo('', '')")
        page.wait_for_timeout(1200)
        t_end = time.time()
        rec.stop()
        browser.close()
    return rec.frames, clips, t0, t_end


def render(frames, clips, t0: float, t_end: float, out: Path) -> None:
    frames = [(t, p) for t, p in frames if t >= t0 - 0.05]
    lst = BUILD / "frames.txt"
    with open(lst, "w", encoding="utf-8") as f:
        first = True
        for i, (t, p) in enumerate(frames):
            nxt = frames[i + 1][0] if i + 1 < len(frames) else t_end
            start = t0 if first else t
            first = False
            f.write(f"file '{p.as_posix()}'\nduration {max(nxt - start, 0.001):.4f}\n")
        f.write(f"file '{frames[-1][1].as_posix()}'\n")

    inputs, filters = [], []
    for i, (t, wav) in enumerate(clips):
        inputs += ["-i", str(wav)]
        ms = max(0, int((t - t0) * 1000))
        filters.append(f"[{i + 1}:a]aresample=48000,adelay={ms}|{ms}[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(len(clips)))
    filters.append(f"{mix}amix=inputs={len(clips)}:normalize=0:dropout_transition=0,"
                   f"apad,atrim=0:{t_end - t0:.3f},loudnorm=I=-16:TP=-1.5[aout]")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-f", "concat", "-safe", "0", "-i", str(lst), *inputs,
           "-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[aout]",
           "-vf", f"fps={FPS},scale={W}:{H}:flags=lanczos,format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-c:a", "aac", "-b:a", "160k",
           "-ac", "2", "-movflags", "+faststart", "-shortest", str(out)]
    subprocess.run(cmd, check=True)


def write_srt(scenes_clips: list[tuple[str, float, float]], out: Path) -> None:
    def ts(s: float) -> str:
        ms = int(round(s * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    out.write_text("".join(f"{i}\n{ts(a)} --> {ts(b)}\n{t}\n\n" for i, (t, a, b) in enumerate(scenes_clips, 1)),
                   encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-restart", action="store_true", help="don't stop/start the stack for the terminal scene")
    ap.add_argument("--load-requests", type=int, default=400)
    ap.add_argument("--only", default="", help="comma-separated scene names (test run, implies --no-restart)")
    ap.add_argument("--out", default=str(OUT / "local-llm-observability-demo.mp4"))
    a = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)

    print("1/4 capturing terminal output ...")
    caps = capture_terminal(restart=not (a.no_restart or a.only))

    scenes = build_scenes(caps)
    if a.only:
        want = set(a.only.split(","))
        scenes = [s for s in scenes if s.name in want]
    print("2/4 narrating with Kokoro ...")
    total = 0.0
    for sc in scenes:
        for s in sc.sentences:
            total += synth(tts_text(s))[1] + 0.35
    print(f"    narration: {total:.0f}s across {sum(len(s.sentences) for s in scenes)} sentences")

    print("3/4 recording (load generator running) ...")
    load = subprocess.Popen([str(PY), "scripts/loadgen.py", "--requests", str(a.load_requests), "--max-tokens", "160"],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(8)
        frames, clips, t0, t_end = record(scenes)
    finally:
        load.terminate()
    print(f"    {len(frames)} frames, {t_end - t0:.0f}s")

    print("4/4 rendering mp4 ...")
    out = Path(a.out)
    try:  # the previous video may be open in a player
        if out.exists():
            open(out, "ab").close()
    except PermissionError:
        out = out.with_name(out.stem + time.strftime("-%H%M%S") + out.suffix)
        print(f"    {a.out} is locked (open in a player?) - writing {out.name}")
    render(frames, clips, t0, t_end, out)
    sentences = [s for sc in scenes for s in sc.sentences]
    durs = [synth(tts_text(s))[1] for s in sentences]
    write_srt([(s, c[0] - t0, c[0] - t0 + d) for s, c, d in zip(sentences, clips, durs)], out.with_suffix(".srt"))
    print(f"done: {out}")


if __name__ == "__main__":
    sys.exit(main())
