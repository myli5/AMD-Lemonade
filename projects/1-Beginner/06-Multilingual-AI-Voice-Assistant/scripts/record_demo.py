"""Record a narrated walkthrough video of the running demo UI with Playwright.

Prerequisites
  * backend on :8080 and Streamlit on :8501. For real voices in the replies start the backend with
    TTS_ENGINE=piper (e.g. DEMO_MODE=true TTS_ENGINE=piper), otherwise replies are the mock melody
  * pip install playwright piper-tts pyopenjtalk-plus   (narration uses a local Piper voice)
  * Microsoft Edge or Chrome installed (no Playwright browser download needed), ffmpeg on PATH

    python scripts/record_demo.py                 # -> demo_output/demo_video.mp4 (3840x2160, 4K UHD)
    python scripts/record_demo.py --scale 1       # 1920x1080
    python scripts/record_demo.py --channel chrome --narrator en_US-lessac-high

Frames are captured with Chrome's screencast at full device resolution (viewport x --scale) and encoded with
ffmpeg, rather than with Playwright's built-in recorder, which is limited to a low-bitrate VP8 stream.
"""

from __future__ import annotations

import argparse
import base64
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio import wav_duration  # noqa: E402
from app.services.tts import PiperTTS  # noqa: E402

W, H = 1920, 1080  # CSS viewport; the video is (W * scale) x (H * scale)
FPS = 30
BRAND = "#0070c0"  # AMD blue

OVERLAY_JS = """
([kind, text, x, y, brand]) => {
  if (kind === 'caption') {
    let c = document.getElementById('demo-caption');
    if (!c) {
      c = document.createElement('div');
      c.id = 'demo-caption';
      c.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);z-index:999999;' +
        'background:rgba(6,20,43,.9);color:#fff;font:600 24px/1.35 Segoe UI,Arial,sans-serif;' +
        `padding:12px 26px;border-radius:12px;border-left:6px solid ${brand};max-width:80%;` +
        'box-shadow:0 8px 30px rgba(0,0,0,.35);transition:opacity .3s;pointer-events:none';
      document.body.appendChild(c);
    }
    c.textContent = text;
    c.style.opacity = text ? '1' : '0';
  } else {
    const r = document.createElement('div');
    r.style.cssText = `position:fixed;left:${x - 22}px;top:${y - 22}px;width:44px;height:44px;border-radius:50%;` +
      `border:4px solid ${brand};background:rgba(0,112,192,.2);z-index:999998;pointer-events:none;` +
      'transition:transform .6s ease-out,opacity .6s ease-out';
    document.body.appendChild(r);
    requestAnimationFrame(() => { r.style.transform = 'scale(1.8)'; r.style.opacity = '0'; });
    setTimeout(() => r.remove(), 700);
  }
}
"""


class Director:
    """Drives the page and keeps a timeline of audio clips to mix into the video afterwards."""

    def __init__(self, page: Page, narrator: PiperTTS, voice: str, clip_dir: Path):
        self.page = page
        self.narrator = narrator
        self.voice = voice
        self.clip_dir = clip_dir
        self.t0 = time.monotonic()  # the video starts recording when the page is created
        self.clips: list[tuple[float, Path]] = []

    def _add_clip(self, wav: bytes) -> float:
        path = self.clip_dir / f"clip_{len(self.clips):02d}.wav"
        path.write_bytes(wav)
        offset, seconds = time.monotonic() - self.t0, wav_duration(wav) or 0.0
        self.clips.append((offset, path))
        print(f"  {offset:6.1f}s  +{seconds:4.1f}s  {path.name}", flush=True)
        return seconds

    def caption(self, text: str):
        self.page.evaluate(OVERLAY_JS, ["caption", text, 0, 0, BRAND])

    def say(self, narration: str, caption: str | None = None, extra_ms: int = 350):
        """Show a caption and speak the narration; returns once the narrator has finished."""
        wav = self.narrator.synthesize(narration, "en", voice=self.voice).wav  # synthesize before showing
        if caption is not None:
            self.caption(caption)
        seconds = self._add_clip(wav)
        self.page.wait_for_timeout(int(seconds * 1000) + extra_ms)

    def play_latest_reply(self, extra_ms: int = 900):
        """Fetch the newest reply's audio from the UI and put it on the timeline while it autoplays."""
        audio = self.page.locator("audio").first
        src = audio.get_attribute("src")
        if not src:
            return
        wav = self.page.request.get(urljoin(self.page.url, src)).body()
        seconds = self._add_clip(wav)
        self.page.wait_for_timeout(int(seconds * 1000) + extra_ms)

    def click(self, locator, pause_ms: int = 450):
        locator.scroll_into_view_if_needed()
        box = locator.bounding_box()
        if box:
            cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            self.page.evaluate(OVERLAY_JS, ["ring", "", cx, cy, BRAND])
        self.page.wait_for_timeout(pause_ms)
        locator.click()

    def messages(self) -> int:
        return self.page.locator('[data-testid="stChatMessage"]').count()

    def wait_for_reply(self, before: int):
        self.page.wait_for_function(
            f'document.querySelectorAll(\'[data-testid="stChatMessage"]\').length >= {before + 2}', timeout=120000
        )
        self.page.wait_for_timeout(600)

    def scroll_to(self, locator, pause_ms: int = 800):
        locator.scroll_into_view_if_needed()
        self.page.wait_for_timeout(pause_ms)

    def scroll_top(self, pause_ms: int = 600):
        self.page.evaluate(
            "() => document.querySelectorAll('[data-testid=\"stMain\"], [data-testid=\"stAppViewContainer\"], section')"
            ".forEach(e => e.scrollTo({top: 0, behavior: 'smooth'}))"
        )
        self.page.wait_for_timeout(pause_ms)


def script(d: Director, url: str, api: str):
    page = d.page

    # 1. Intro
    page.goto(url)
    page.get_by_text("Backend online").wait_for(timeout=30000)
    page.wait_for_timeout(800)
    d.say(
        "Meet the AMD Multilingual Voice Intelligence Assistant. It listens with Whisper, thinks with a local "
        "language model on Lemonade Server, and answers out loud. Everything runs on your own machine.",
        "AMD Multilingual Voice Intelligence Assistant: Whisper → Lemonade LLM → local TTS, 100% on-device",
    )
    d.say(
        "The sidebar shows the engines in use. This recording runs in demo mode: the answers are placeholders, "
        "but every voice you hear is generated locally.",
        "Demo mode: placeholder answers, real local voices (Piper TTS)",
    )

    # 2. One-click multilingual questions
    d.say(
        "Ask in any language. The assistant detects it, and replies in the same language.",
        "Ask in any language: it detects the language and answers in it",
    )
    d.click(page.get_by_role("tab", name="🧪 Demo phrases"))
    page.wait_for_timeout(700)
    for label, name in [("🇬🇧 English", "English"), ("🇯🇵 日本語", "Japanese"), ("🇪🇸 Español", "Spanish"), ("🇮🇳 हिन्दी", "Hindi")]:
        d.say(f"Now in {name}.", f"Asking in {name}…", extra_ms=150)
        before = d.messages()
        d.click(page.get_by_role("button", name=label))
        d.wait_for_reply(before)
        d.caption(f"{name} detected → spoken reply in {name}")
        d.scroll_to(page.locator('[data-testid="stChatMessage"]').first, 300)
        d.play_latest_reply()
        d.scroll_top()

    # 3. Typed question
    d.say("You can also type a question, for example in German.", "Or type a question in any language")
    d.click(page.get_by_role("tab", name="⌨️ Type"))
    page.wait_for_timeout(500)
    box = page.get_by_label("Ask anything, in any language")
    d.click(box, 250)
    box.press_sequentially("Wie funktioniert eigentlich ein Sprachmodell?", delay=45)
    page.wait_for_timeout(400)
    before = d.messages()
    d.click(page.get_by_role("button", name="Ask"))
    d.wait_for_reply(before)
    d.caption("German detected → spoken reply in German")
    d.scroll_to(page.locator('[data-testid="stChatMessage"]').first, 300)
    d.play_latest_reply()

    # 4. Latency chart
    d.scroll_to(page.get_by_text("⏱️ Latency breakdown", exact=True), 300)
    page.mouse.wheel(0, 500)
    d.say(
        "Every turn is timed: speech recognition, language model, and speech synthesis. "
        "The same numbers go to Prometheus and Grafana.",
        "Latency per turn: ASR · LLM · TTS, also exported to Prometheus/Grafana",
        extra_ms=800,
    )

    # 5. API + metrics
    d.caption("")
    page.goto(f"{api}/docs")
    page.get_by_text("/v1/voice").first.wait_for(timeout=15000)
    page.wait_for_timeout(300)
    d.say(
        "Behind the UI is a FastAPI service with endpoints for voice, chat, transcription and speech synthesis.",
        "FastAPI backend: /v1/voice · /v1/chat · /v1/transcribe · /v1/synthesize · /metrics",
    )
    page.goto(f"{api}/metrics")
    page.wait_for_timeout(300)
    d.say(
        "It also exposes Prometheus metrics: latency per stage, languages, tokens per second, and GPU memory.",
        "Prometheus metrics: stage latency, languages, tokens/s, TTS real-time factor, GPU memory",
    )
    d.say(
        "To run it for real, start Lemonade Server, and launch the ROCm stack with docker compose up.",
        "Run it for real: Lemonade Server + ROCm PyTorch → docker compose up",
        extra_ms=1200,
    )


class FrameRecorder:
    """Saves Chrome screencast frames at device resolution, with their capture times."""

    def __init__(self, page: Page, frame_dir: Path, width: int, height: int):
        self.dir = frame_dir
        self.frames: list[tuple[float, Path]] = []  # (wall-clock timestamp, file)
        self.cdp = page.context.new_cdp_session(page)
        self.cdp.on("Page.screencastFrame", self._on_frame)
        self.cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 92, "maxWidth": width, "maxHeight": height, "everyNthFrame": 1},
        )

    def _on_frame(self, ev: dict):
        path = self.dir / f"f{len(self.frames):06d}.jpg"
        path.write_bytes(base64.b64decode(ev["data"]))
        self.frames.append((ev["metadata"].get("timestamp") or time.time(), path))
        self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

    def stop(self):
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass

    def write_concat(self, t0_wall: float, end_wall: float, out: Path):
        """ffconcat list aligned to t0_wall: the first frame is held from t=0, each frame lasts until the next."""
        frames = sorted(self.frames)
        lines = ["ffconcat version 1.0"]
        for i, (ts, path) in enumerate(frames):
            start = 0.0 if i == 0 else max(ts - t0_wall, 0.0)
            nxt = frames[i + 1][0] - t0_wall if i + 1 < len(frames) else end_wall - t0_wall
            lines += [f"file '{path.as_posix()}'", f"duration {max(nxt - start, 0.001):.4f}"]
        lines.append(f"file '{frames[-1][1].as_posix()}'")  # concat demuxer ignores the last duration otherwise
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def mux(concat: Path, clips: list[tuple[float, Path]], out: Path, width: int, height: int):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat)]
    filters, labels = [], []
    for i, (offset, path) in enumerate(clips, 1):
        cmd += ["-i", str(path)]
        ms = max(int(offset * 1000), 0)
        filters.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}:all=1[a{i}]")
        labels.append(f"[a{i}]")
    filters.append(
        f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:dropout_transition=0,alimiter=limit=0.95[aout]"
    )
    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "0:v", "-map", "[aout]",
        "-vf", f"fps={FPS},scale={width}:{height}:flags=lanczos,setsar=1",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-tune", "stillimage", "-pix_fmt", "yuv420p",
        "-profile:v", "high", "-level", "5.1",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
        str(out),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--channel", default="msedge", help="msedge | chrome | chromium")
    ap.add_argument("--narrator", default="en_US-ryan-high", help="Piper voice for the narration")
    ap.add_argument("--voices-dir", default=str(ROOT / "models" / "piper"))
    ap.add_argument("--scale", type=float, default=2.0, help="device pixel ratio: 2 -> 3840x2160 (4K), 1 -> 1080p")
    ap.add_argument("--out", default=str(ROOT / "demo_output"))
    args = ap.parse_args()

    vw, vh = int(W * args.scale), int(H * args.scale)
    out = Path(args.out)
    work = out / "_video_tmp"
    shutil.rmtree(work, ignore_errors=True)
    (work / "clips").mkdir(parents=True)
    (work / "frames").mkdir()

    narrator = PiperTTS(args.voices_dir)
    narrator.synthesize("warm up", "en", voice=args.narrator)  # download/load the voice before recording

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=args.channel, headless=True, args=["--autoplay-policy=no-user-gesture-required"]
        )
        ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=args.scale)
        page = ctx.new_page()
        recorder = FrameRecorder(page, work / "frames", vw, vh)
        t0_wall = time.time()
        director = Director(page, narrator, args.narrator, work / "clips")
        script(director, args.url, args.api)
        end_wall = time.time()
        recorder.stop()
        ctx.close()
        browser.close()

    if not recorder.frames:
        sys.exit("no frames captured")
    concat = work / "frames.ffconcat"
    recorder.write_concat(t0_wall, end_wall, concat)
    print(f"encoding {len(recorder.frames)} frames at {vw}x{vh}...", flush=True)
    mp4 = out / "demo_video.mp4"
    mux(concat, director.clips, mp4, vw, vh)
    shutil.rmtree(work, ignore_errors=True)
    print(f"{mp4}  ({vw}x{vh}, {len(director.clips)} audio clips)")


if __name__ == "__main__":
    main()
