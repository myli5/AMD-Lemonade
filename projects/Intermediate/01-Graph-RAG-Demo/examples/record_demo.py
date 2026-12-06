"""Records a voice-narrated demo video of the GraphRAG web UI using the demo samples.

Narration: Kokoro TTS served by Lemonade (model kokoro-v1, OpenAI-style /audio/speech).
Video:     Playwright drives the real web UI in Microsoft Edge. Edge renders a 1920x1080 page at 2x device
           pixels, and frames come straight from its screencast, giving true 3840x2160 (4K UHD) output at 30 fps.
Output:    demo_video/lemonade_graphrag_demo.mp4 (+ .srt subtitles, also embedded as a track)

  python examples/record_demo.py                 # full run: rebuild demo graph, narrate, record, mix (4K)
  python examples/record_demo.py --skip-prepare  # reuse the current graph (must hold only data/sample)
  python examples/record_demo.py --scale 1       # 1920x1080 instead of 4K
  python examples/record_demo.py --voice am_michael

Requires: Lemonade (chat + embeddings + kokoro-v1), Neo4j, ffmpeg on PATH, `pip install playwright`.
WARNING: without --skip-prepare this RESETS the Neo4j database and re-ingests data/sample.
Long silent waits (extraction) are cut from the video and marked on screen with a "skipped" badge.
"""
from __future__ import annotations

import argparse
import array
import base64
import hashlib
import re
import shutil
import socket
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lngraph.communities import build_communities  # noqa: E402
from lngraph.config import settings  # noqa: E402
from lngraph.ingest import Ingestor  # noqa: E402
from lngraph.llm import Lemonade  # noqa: E402
from lngraph.store import GraphStore  # noqa: E402

OUT = ROOT / "demo_video"
BUILD = OUT / "build"
WEB = "http://127.0.0.1:8080"
W, H = 1920, 1080  # CSS layout size; the video is (W*scale) x (H*scale), 3840x2160 at the default scale 2
FPS = 30
RATE = 24000  # Kokoro output sample rate

# Spoken form for words TTS tends to mispronounce; subtitles keep the written form.
SAY = {"Neo4j": "Neo four J", "GraphRAG": "graph rag", "1-bit": "one bit", "RTF": "R T F",
       "Cypher": "Cypher", "reranker": "re-ranker", "reranks": "re-ranks"}

NARRATION = {
    "intro": "This is Lemonade GraphRAG, a knowledge graph assistant that runs entirely on this PC. "
             "Lemonade Server provides the local language model, the embeddings and the reranker, "
             "and Neo4j stores the knowledge graph.",
    "overview": "We start from the three sample documents in the demo kit: short histories of radioactivity, "
                "covering the Curies, Rutherford and Bohr. During ingestion, the local model read each passage, "
                "extracted people, organizations, awards and the relationships between them, and merged "
                "everything into one graph in Neo4j. Related entities were then grouped into communities, "
                "each with a short written report.",
    "graph": "The Graph tab shows the strongest connections, coloured by entity type.",
    "focus": "Let's focus on Marie Curie, two hops out. Clicking a node shows its description, "
             "the source passages that mention it, and the communities it belongs to.",
    "local": "Now a question in the chat: how did Niels Bohr build on Rutherford's work? This is a local search. "
             "The assistant finds matching entities with vector and full-text search, walks their neighbourhood "
             "in the graph, reranks the source passages, and streams an answer with citations.",
    "local_sources": "The graph now shows exactly the part of the knowledge graph used for this answer, "
                     "and the sources can be expanded to check each citation.",
    "global": "A broad question, like the main themes of the collection, is routed to global search. "
              "It answers from the community reports instead of individual passages.",
    "cypher": "Cypher mode turns the question into a database query. Here the model writes Cypher to find everyone "
              "who received a Nobel Prize. The query is shown with the answer, and it runs in a read-only "
              "transaction, so it can never change the graph.",
    # used instead of "cypher" when the small model's query finds nothing and the assistant falls back
    "cypher_fallback": "Cypher mode asks the model to turn the question into a database query, which runs in a "
                       "read-only transaction, so it can never change the graph. This time the small model's query "
                       "found nothing, so the assistant fell back to graph search, and the answer is still grounded "
                       "in the sources.",
    "reject": "New documents are added on the Ingest tab. Unsupported files, like this RTF file, are rejected straight away.",
    "ingest": "A plain text file about the physicist Lise Meitner is accepted and processed as a background job, "
              "with a progress bar. With this small 1-bit model, extraction takes around half a minute, "
              "so we'll skip ahead.",
    "new_question": "The new document is now part of the graph, so we can ask about it straight away: "
                    "which element is named after Lise Meitner, and where did she work?",
    "outro": "And here are the new entities, already linked into the graph. Everything you saw ran locally, "
             "on Lemonade and Neo4j. To try it yourself, double-click Start-GraphRAG, and switch to a larger "
             "Lemonade model for more accurate extraction.",
}

CURSOR_JS = r"""
(() => {
  if (window.__demoInit) return; window.__demoInit = true;
  const init = () => {
    const c = document.createElement('div');
    c.id = '__cursor';
    c.innerHTML = '<svg width="30" height="30" viewBox="0 0 24 24"><path d="M4 2l16 9-7 2-3 7z" fill="#1d2321" stroke="#fff" stroke-width="1.5"/></svg>';
    Object.assign(c.style, {position:'fixed', left:(innerWidth * .8) + 'px', top:(innerHeight * .85) + 'px', zIndex:2147483647, pointerEvents:'none',
      transition:'left .6s ease, top .6s ease', filter:'drop-shadow(0 1px 2px rgba(0,0,0,.35))'});
    document.body.appendChild(c);
    const s = document.createElement('style');
    s.textContent = `@keyframes __ripple { from { transform:translate(-50%,-50%) scale(.3); opacity:.7 } to { transform:translate(-50%,-50%) scale(1.6); opacity:0 } }
      .__ripple { position:fixed; width:34px; height:34px; border-radius:50%; background:#d4a514; pointer-events:none; z-index:2147483646; animation:__ripple .5s ease-out forwards; }
      #__card { position:fixed; inset:0; z-index:2147483640; display:flex; align-items:center; justify-content:center;
        background:rgba(246,247,244,.96); transition:opacity .8s; font-family:system-ui,'Segoe UI',sans-serif; }
      #__card h1 { font-size:46px; margin:0 0 10px; color:#1d2321; letter-spacing:-.02em }
      #__card p { font-size:20px; color:#6b7570; margin:4px 0 }
      #__badge { position:fixed; top:64px; left:50%; transform:translateX(-50%); z-index:2147483645; background:#1d2321; color:#fff;
        padding:8px 16px; border-radius:99px; font:600 15px system-ui,'Segoe UI',sans-serif; transition:opacity .4s; }`;
    document.head.appendChild(s);
  };
  if (document.body) init(); else document.addEventListener('DOMContentLoaded', init);
})();
"""


@dataclass
class Clip:
    path: Path
    duration: float


@dataclass
class Recorder:
    page: object
    t0: float
    clips: dict[str, Clip]
    timeline: list[dict] = field(default_factory=list)
    cuts: list[tuple[float, float]] = field(default_factory=list)
    frames: list[tuple[float, Path]] = field(default_factory=list)  # (seconds since t0, jpeg)
    cx: float = W * 0.8
    cy: float = H * 0.85

    def now(self) -> float:
        return time.monotonic() - self.t0

    # ---------- scenes ----------
    def scene(self, name: str, actions=None, tail: float = 0.8, variants: tuple[str, ...] = ()) -> None:
        """Runs one narrated scene. With variants, actions return which narration matches what happened
        on screen; audio is mixed afterwards, so the choice can be made once the outcome is known."""
        names = (name, *variants)
        longest = max(self.clips[n].duration for n in names)
        start = self.now()
        print(f"  [{start:6.1f}s] {name} ({self.clips[name].duration:.1f}s narration)")
        chosen = name
        if actions:
            try:
                chosen = actions(start + longest) if variants else (actions(start + longest), name)[1]
            except Exception as e:  # keep recording; a missed click is better than a lost take
                print(f"           WARNING: scene '{name}' action failed: {str(e).splitlines()[0]}")
        chosen = chosen if chosen in names else name
        if chosen != name:
            print(f"           narration variant: {chosen}")
        clip = self.clips[chosen]
        self.timeline.append({"name": chosen, "start": start, "duration": clip.duration, "text": NARRATION[chosen]})
        while self.now() < start + clip.duration + tail:
            self.page.wait_for_timeout(100)

    # ---------- cursor & input ----------
    def move(self, x: float, y: float) -> None:
        self.page.evaluate(f"(() => {{ const c = document.getElementById('__cursor'); if (c) {{ c.style.left='{x}px'; c.style.top='{y}px'; }} }})()")
        self.cx, self.cy = x, y
        self.page.wait_for_timeout(700)

    def ripple(self, x: float, y: float) -> None:
        self.page.evaluate(f"(() => {{ const r = document.createElement('div'); r.className='__ripple'; r.style.left='{x}px'; r.style.top='{y}px'; document.body.appendChild(r); setTimeout(() => r.remove(), 600); }})()")

    def point_at(self, selector: str) -> tuple[float, float]:
        loc = self.page.locator(selector).first
        loc.scroll_into_view_if_needed()
        box = loc.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.move(x, y)
        return x, y

    def click(self, selector: str, pause: int = 300) -> None:
        x, y = self.point_at(selector)
        self.ripple(x, y)
        self.page.locator(selector).first.click()
        self.page.wait_for_timeout(pause)

    def click_xy(self, x: float, y: float) -> None:
        self.move(x, y)
        self.ripple(x, y)
        self.page.mouse.click(x, y)
        self.page.wait_for_timeout(300)

    def type(self, selector: str, text: str) -> None:
        self.click(selector, pause=150)
        self.page.locator(selector).first.fill("")
        self.page.locator(selector).first.press_sequentially(text, delay=35)

    def select(self, selector: str, value: str) -> None:
        x, y = self.point_at(selector)
        self.ripple(x, y)
        self.page.select_option(selector, value)
        self.page.wait_for_timeout(400)

    # ---------- overlays ----------
    def card(self, title: str, lines: list[str]) -> None:
        body = "".join(f"<p>{line}</p>" for line in lines)
        self.page.evaluate(f"""(() => {{ const d = document.createElement('div'); d.id='__card';
            d.innerHTML = `<div style="text-align:center"><div style="font-size:64px">🍋</div><h1>{title}</h1>{body}</div>`;
            document.body.appendChild(d); }})()""")

    def hide_card(self) -> None:
        self.page.evaluate("(() => { const d = document.getElementById('__card'); if (d) { d.style.opacity = 0; setTimeout(() => d.remove(), 900); } })()")

    def badge(self, text: str, ms: int = 2600) -> None:
        self.page.evaluate(f"""(() => {{ const b = document.createElement('div'); b.id='__badge'; b.textContent = {text!r};
            document.body.appendChild(b); setTimeout(() => {{ b.style.opacity = 0; setTimeout(() => b.remove(), 500); }}, {ms}); }})()""")

    # ---------- waits ----------
    def ask(self, question: str, mode: str | None = None) -> None:
        if mode:
            self.select("#mode", mode)
        self.type("#q", question)
        self.click("#send", pause=200)
        self.page.wait_for_function("document.querySelector('#send').disabled === false", timeout=300_000)
        self.page.evaluate("document.querySelector('#messages').scrollTop = 1e9")

    def wait_cuttable(self, predicate_js: str, narration_end: float, timeout_s: int = 900) -> None:
        """Waits for a slow background step; the silent part after the narration is cut from the video."""
        start = self.now()
        self.page.wait_for_function(predicate_js, timeout=timeout_s * 1000, polling=500)
        end = self.now()
        cut_from, cut_to = max(start, narration_end) + 1.0, end - 0.4
        if cut_to - cut_from > 3:
            self.cuts.append((cut_from, cut_to))
            self.badge(f"⏩ {cut_to - cut_from:.0f} s of processing skipped")
            print(f"           cut {cut_from:.1f}-{cut_to:.1f}s ({cut_to - cut_from:.0f}s)")

    def node_xy(self, key: str) -> tuple[float, float] | None:
        return self.page.evaluate("""(key) => {
            if (typeof network === 'undefined' || !network) return null;
            const p = network.getPositions([key])[key]; if (!p) return null;
            const d = network.canvasToDOM(p); const r = document.getElementById('network').getBoundingClientRect();
            return [r.left + d.x, r.top + d.y]; }""", key)


# ================================================================== steps
def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def spoken(text: str) -> str:
    for k, v in SAY.items():
        text = text.replace(k, v)
    return text


def synthesize(voice: str) -> dict[str, Clip]:
    """Kokoro TTS via Lemonade -> 24 kHz mono 16-bit WAV per scene (cached by text+voice)."""
    BUILD.mkdir(parents=True, exist_ok=True)
    clips = {}
    with httpx.Client(timeout=300) as http:
        for name, text in NARRATION.items():
            say = spoken(text)
            path = BUILD / f"voice_{name}_{hashlib.sha1((voice + say).encode()).hexdigest()[:10]}.wav"
            if not path.exists():
                r = http.post(f"{settings.lemonade_base_url}/audio/speech",
                              json={"model": "kokoro-v1", "input": say, "voice": voice, "response_format": "wav"})
                r.raise_for_status()
                raw = BUILD / "tmp_tts.wav"
                raw.write_bytes(r.content)
                ffmpeg("-i", raw, "-ar", RATE, "-ac", 1, "-sample_fmt", "s16", path)
            with wave.open(str(path)) as w:
                clips[name] = Clip(path, w.getnframes() / w.getframerate())
            print(f"  voice {name:14} {clips[name].duration:5.1f}s")
    return clips


def prepare_graph() -> None:
    store, llm = GraphStore(), Lemonade()
    store.verify()
    store.reset()
    ingestor = Ingestor(store, llm)
    ingestor.ensure_schema()
    for res in ingestor.ingest_path(ROOT / "data" / "sample", progress=lambda m, f: None):
        print("  ", res)
    print(f"   communities: {build_communities(store, llm, progress=lambda m, f: None)}")
    store.close()


def record(clips: dict[str, Clip], scale: int) -> Recorder:
    from playwright.sync_api import sync_playwright

    frame_dir = BUILD / "frames"
    shutil.rmtree(frame_dir, ignore_errors=True)
    frame_dir.mkdir(parents=True)

    with sync_playwright() as p:
        # A real device scale factor (not Playwright's emulation) makes Edge render, and screencast, at W*scale.
        browser = p.chromium.launch(channel="msedge", args=[f"--force-device-scale-factor={scale}",
                                                            f"--window-size={W + 40},{H + 100}"])
        ctx = browser.new_context(no_viewport=True)
        ctx.add_init_script(CURSOR_JS)
        page = ctx.new_page()
        cdp = ctx.new_cdp_session(page)
        fit_window(page, cdp)

        wall0 = time.time()
        rec = Recorder(page, time.monotonic(), clips)

        def on_frame(ev: dict) -> None:
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
            path = frame_dir / f"{len(rec.frames):06d}.jpg"
            path.write_bytes(base64.b64decode(ev["data"]))
            rec.frames.append((ev["metadata"]["timestamp"] - wall0, path))

        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92,
                                          "maxWidth": W * scale, "maxHeight": H * scale})
        page.goto(WEB)
        page.wait_for_function("document.querySelector('#stNeo').classList.contains('ok')", timeout=60_000)
        page.wait_for_timeout(2500)  # let the initial graph settle

        def intro(_):
            rec.card("Lemonade GraphRAG", ["A local knowledge graph assistant",
                                           "Lemonade Server · Neo4j · GraphRAG"])
            page.wait_for_timeout(int(clips["intro"].duration * 1000) - 900)
            rec.hide_card()

        rec.scene("intro", intro)
        rec.scene("overview", lambda _: (rec.click('[data-tab="statsTab"]'), rec.point_at("#statsGrid"),
                                         page.wait_for_timeout(6000), rec.point_at("#types"),
                                         page.wait_for_timeout(6000), rec.point_at("#docs")))
        rec.scene("graph", lambda _: (rec.click('[data-tab="graphTab"]'), rec.click("#fullGraph"),
                                      page.wait_for_timeout(1500), rec.point_at("#network")))

        def focus(_):
            rec.type("#focus", "Marie Curie")
            rec.select("#hops", "2")
            rec.click("#loadGraph")
            page.wait_for_timeout(3500)  # physics settles
            xy = rec.node_xy("marie curie")
            if xy:
                rec.click_xy(*xy)
                page.wait_for_function("document.querySelector('#nodeInfo').innerText.length > 0", timeout=10_000)
                rec.point_at("#nodeInfo")

        rec.scene("focus", focus)
        rec.scene("local", lambda _: rec.ask("How did Niels Bohr build on Rutherford's work?", "auto"))

        def local_sources(_):
            rec.point_at("#network")
            page.wait_for_timeout(2500)
            rec.click(".msg.bot >> nth=-1 >> details summary")
            page.evaluate("document.querySelector('#messages').scrollTop = 1e9")

        rec.scene("local_sources", local_sources)
        rec.scene("global", lambda _: rec.ask("What are the main themes in this collection?"))
        def cypher(_):
            rec.ask("Which people received a Nobel Prize?", "cypher")
            meta = page.locator(".msg.bot >> nth=-1 >> .meta").inner_text()
            return "cypher" if "mode: cypher" in meta else "cypher_fallback"

        rec.scene("cypher", cypher, variants=("cypher_fallback",))

        def reject(_):
            rec.click('[data-tab="ingestTab"]')
            rec.point_at("#drop")
            page.set_input_files("#files", str(ROOT / "data" / "upload_demo" / "unsupported_notes.rtf"))
            page.wait_for_timeout(800)
            rec.click("#ingestBtn")
            page.wait_for_function("document.querySelector('#jobMsg').innerText.includes('unsupported')", timeout=10_000)
            rec.point_at("#jobMsg")

        rec.scene("reject", reject)

        def ingest(narration_end):
            rec.point_at("#drop")
            page.set_input_files("#files", str(ROOT / "data" / "upload_demo" / "lise_meitner_fission.txt"))
            page.wait_for_timeout(800)
            rec.click("#ingestBtn")
            rec.point_at("#jobBar")
            rec.wait_cuttable("document.querySelector('#jobMsg').innerText.includes(': done')", narration_end)
            page.wait_for_timeout(1500)

        rec.scene("ingest", ingest)
        rec.scene("new_question", lambda _: rec.ask("Which element is named after Lise Meitner, and where did she work?", "auto"))

        def outro(_):
            rec.click('[data-tab="graphTab"]')
            rec.type("#focus", "Lise Meitner")
            rec.select("#hops", "1")
            rec.click("#loadGraph")
            page.wait_for_timeout(3000)
            xy = rec.node_xy("lise meitner")
            if xy:  # refresh the info panel so it shows the new entity, not the earlier one
                rec.click_xy(*xy)
                page.wait_for_function("document.querySelector('#nodeInfo').innerText.includes('Meitner')", timeout=10_000)
            rec.point_at("#network")

        rec.scene("outro", outro, tail=1.5)
        rec.card("Lemonade GraphRAG", ["Runs locally on Lemonade + Neo4j", "Start-GraphRAG.cmd"])
        page.wait_for_timeout(3000)
        rec.timeline.append({"name": "end", "start": rec.now(), "duration": 0, "text": ""})
        cdp.send("Page.stopScreencast")
        ctx.close()
        browser.close()
    print(f"           {len(rec.frames)} frames captured ({len(rec.frames) / rec.timeline[-1]['start']:.1f} fps average)")
    return rec


def fit_window(page, cdp) -> None:
    """Resizes the (headless) window so the page area is exactly W x H CSS pixels."""
    bcdp = page.context.browser.new_browser_cdp_session()
    target = cdp.send("Target.getTargetInfo")["targetInfo"]["targetId"]
    window = bcdp.send("Browser.getWindowForTarget", {"targetId": target})["windowId"]
    for _ in range(4):
        iw, ih = page.evaluate("[innerWidth, innerHeight]")
        if (iw, ih) == (W, H):
            return
        b = bcdp.send("Browser.getWindowBounds", {"windowId": window})["bounds"]
        bcdp.send("Browser.setWindowBounds", {"windowId": window, "bounds": {
            "width": b["width"] + W - iw, "height": b["height"] + H - ih}})
        page.wait_for_timeout(300)
    print(f"           WARNING: page area is {page.evaluate('[innerWidth, innerHeight]')}, expected {[W, H]}")


# ================================================================== post-production
def ffmpeg(*args) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *map(str, args)]
    subprocess.run(cmd, check=True)


def adjusted(t: float, cuts: list[tuple[float, float]]) -> float:
    return t - sum(min(max(t - a, 0.0), b - a) for a, b in cuts)


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def write_srt(rec: Recorder, path: Path) -> None:
    entries = []
    for item in rec.timeline:
        if not item["text"]:
            continue
        sentences = [s for s in re.split(r"(?<=[.?!:])\s+", item["text"]) if s]
        total = sum(len(s) for s in sentences)
        t = adjusted(item["start"], rec.cuts)
        for s in sentences:
            d = item["duration"] * len(s) / total
            entries.append((t, t + d, s))
            t += d
    path.write_text("\n".join(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{s}\n" for i, (a, b, s) in enumerate(entries, 1)),
                    encoding="utf-8")


def mix_audio(rec: Recorder, length: float, path: Path) -> None:
    buf = array.array("h", bytes(int(length * RATE) * 2))
    for item in rec.timeline:
        if item["name"] not in rec.clips:
            continue
        with wave.open(str(rec.clips[item["name"]].path)) as w:
            samples = array.array("h", w.readframes(w.getnframes()))
        at = int(adjusted(item["start"], rec.cuts) * RATE)
        n = min(len(samples), len(buf) - at)
        buf[at:at + n] = samples[:n]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(buf.tobytes())


def assemble_video(rec: Recorder, scale: int, path: Path) -> None:
    """Screencast frames arrive only when the screen changes; each is held until the next one.
    Frames inside cuts are dropped and later frames shifted, then encoded as constant-rate H.264."""
    items = sorted((adjusted(t, rec.cuts), p) for t, p in rec.frames
                   if t >= 0 and not any(a < t < b for a, b in rec.cuts))
    end = adjusted(rec.timeline[-1]["start"], rec.cuts)
    lines = ["ffconcat version 1.0"]
    for i, (t, p) in enumerate(items):
        start = 0.0 if i == 0 else t
        nxt = items[i + 1][0] if i + 1 < len(items) else end
        lines += [f"file '{p.as_posix()}'", f"duration {max(nxt - start, 0.001):.4f}"]
    lines.append(f"file '{items[-1][1].as_posix()}'")
    listing = BUILD / "frames.ffconcat"
    listing.write_text("\n".join(lines), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", 0, "-i", listing,
           "-vf", f"scale={W * scale}:{H * scale}:flags=lanczos,setsar=1,fps={FPS},format=yuv420p",
           "-c:v", "libx264", "-preset", "medium", "-crf", 18, "-profile:v", "high", "-an", path)


def produce(rec: Recorder, scale: int) -> Path:
    cut_video = BUILD / "video_cut.mp4"
    assemble_video(rec, scale, cut_video)
    length = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                   str(cut_video)], capture_output=True, text=True, check=True).stdout.strip())
    audio = BUILD / "narration.wav"
    mix_audio(rec, length, audio)
    srt = OUT / "lemonade_graphrag_demo.srt"
    write_srt(rec, srt)
    final = OUT / "lemonade_graphrag_demo.mp4"
    ffmpeg("-i", cut_video, "-i", audio, "-i", srt, "-map", "0:v", "-map", "1:a", "-map", "2:s",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
           "-movflags", "+faststart", "-shortest", final)
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-prepare", action="store_true", help="do not reset/re-ingest the demo graph")
    ap.add_argument("--voice", default="af_heart", help="Kokoro voice, e.g. af_heart, am_michael, bf_emma")
    ap.add_argument("--scale", type=int, default=2, choices=[1, 2],
                    help="device pixel ratio: 2 = 3840x2160 (4K, default), 1 = 1920x1080")
    ap.add_argument("--port", type=int, default=8080, help="web UI port (default 8080)")
    ap.add_argument("--keep-frames", action="store_true", help="keep the captured JPEG frames in demo_video/build")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")

    print("1/5 Narration (Kokoro TTS via Lemonade)")
    clips = synthesize(args.voice)
    if not args.skip_prepare:
        print("2/5 Rebuilding demo graph from data/sample (resets Neo4j)")
        prepare_graph()
    else:
        print("2/5 Reusing current graph")

    global WEB
    WEB = f"http://127.0.0.1:{args.port}"
    server = None
    if not port_open(args.port):
        print("3/5 Starting web server")
        server = subprocess.Popen([sys.executable, "cli.py", "serve", "--port", str(args.port)], cwd=ROOT,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            if port_open(args.port):
                break
            time.sleep(1)
    else:
        try:
            httpx.get(f"{WEB}/api/health", timeout=20).raise_for_status()
        except httpx.HTTPError:
            sys.exit(f"Port {args.port} is used by another program; pick a free one with --port")
        print("3/5 Web server already running")
    try:
        print("4/5 Recording the web UI")
        rec = record(clips, args.scale)
    finally:
        if server:
            server.terminate()
    print(f"5/5 Encoding {W * args.scale}x{H * args.scale} @ {FPS} fps, mixing narration, adding subtitles")
    final = produce(rec, args.scale)
    if not args.keep_frames:
        shutil.rmtree(BUILD / "frames", ignore_errors=True)
    print(f"\nDone: {final}\n      {final.with_suffix('.srt')}")


if __name__ == "__main__":
    main()
