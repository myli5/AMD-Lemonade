"""Build the narrated demo video.

    python demo/make_demo.py            # live capture -> narration (Kokoro via Lemonade) -> render -> mp4
    python demo/make_demo.py --reuse    # reuse demo/output/capture.json (no new requests)

Output: demo/output/router-demo.mp4 (+ .srt captions, narration.wav)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import textwrap
import wave
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

import scenes as S

OUT = S.OUT
LEMONADE = os.environ.get("LEMONADE_BASE_URL", "http://localhost:13305/api/v1")
VOICE = os.environ.get("DEMO_VOICE", "af_heart")
W, H, FPS, SR = 1920, 1080, 30, 24000
LEAD, GAP, TAIL = 0.7, 0.45, 1.0

# ------------------------------------------------------------------ narration

SPOKEN = [  # caption text -> what the TTS should say
    (r"Qwen3 0\.6B", "Kwen three, zero point six B"), (r"Qwen3 4B", "Kwen three, four B"),
    (r"Qwen3 8B", "Kwen three, eight B"), (r"Bonsai 8B", "Bonsai eight B"), (r"FastAPI", "Fast A P I"),
    (r"OpenAI", "Open A I"), (r"\bAPI\b", "A P I"), (r"\bSDK\b", "S D K"), (r"\bURL\b", "U R L"),
    (r"\bYAML\b", "yammel"), (r"main\.py", "main dot pie"), (r"\bSQL\b", "sequel"),
    (r"router/complex", "router slash complex"), (r"\b8080\b", "eighty eighty"), (r"\b8081\b", "eighty eighty-one"),
    (r"\b404\b", "four oh four"), (r"\bPC\b", "P C"),
]


def spoken(text: str) -> str:
    for pat, rep in SPOKEN:
        text = re.sub(pat, rep, text)
    return text


def tts(text: str) -> Path:
    """Synthesise one sentence with Kokoro through Lemonade; cached, normalised to 24 kHz mono s16."""
    say = spoken(text)
    key = hashlib.sha1(f"{VOICE}|{say}".encode()).hexdigest()[:16]
    out = OUT / "tts" / f"{key}.wav"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    r = httpx.post(f"{LEMONADE}/audio/speech", timeout=120,
                   json={"model": "kokoro-v1", "input": say, "voice": VOICE, "response_format": "wav"})
    r.raise_for_status()
    raw = out.with_suffix(".raw.wav")
    raw.write_bytes(r.content)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-ar", str(SR), "-ac", "1",
                    "-sample_fmt", "s16", str(out)], check=True)
    raw.unlink()
    return out


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        return w.readframes(w.getnframes())


# ------------------------------------------------------------------ timeline

CPS, LINE_STEP = 42, 0.03


def timeline(sc: dict, starts: list[float]) -> tuple[list[dict], float]:
    t, evs = 0.5, []
    for b in sc.get("blocks", []):
        if "sync" in b:
            t = max(t, starts[b["sync"]])
        if "clear" in b:
            evs.append({"type": "clear", "t0": t}); t += 0.2
        elif "cmd" in b:
            d = max(0.5, len(b["cmd"]) / CPS)
            evs.append({"type": "cmd", "t0": t, "t1": t + d, "text": b["cmd"]}); t += d + 0.35
        elif "out" in b:
            evs.append({"type": "out", "t0": t, "lines": b["out"]}); t += len(b["out"]) * LINE_STEP + 0.3
        elif "stream" in b:
            st = b["stream"]; ds = st["deltas"]
            first, last = ds[0][0], ds[-1][0]
            scale = min(1.0, 4.0 / (last - first)) if last > first else 1.0
            shown_first = min(first, 1.5)  # don't make viewers sit through a model load
            deltas = [(shown_first + (d - first) * scale, txt) for d, txt in ds]
            evs.append({"type": "stream", "t0": t, "head": st["head"], "deltas": deltas, "footer": st["footer"]})
            t += deltas[-1][0] + 0.5
    return evs, t


# ------------------------------------------------------------------ drawing

def font(names: list[str], size: int):
    for n in names:
        for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu"):
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size)


MONO = font(["consola.ttf", "DejaVuSansMono.ttf"], 24)
UI = lambda size: font(["segoeui.ttf", "DejaVuSans.ttf"], size)
UIB = lambda size: font(["segoeuib.ttf", "DejaVuSans-Bold.ttf"], size)
CHAR_W = MONO.getlength("M")

BG, PANEL, CHROME, EDGE = (11, 15, 22), (17, 22, 30), (30, 36, 46), (48, 56, 70)
ACCENT = (255, 196, 61)  # lemon
COL = {"dim": (139, 148, 158), "key": (121, 192, 255), "val": (230, 237, 243), "good": (63, 185, 80),
       "warn": (210, 153, 34), "err": (248, 81, 73), "tier": (210, 168, 255), "model": (255, 166, 87),
       "text": (201, 209, 217), "head": (255, 255, 255), "prompt": (63, 185, 80), "cmd": (240, 246, 252)}
TIER_COL = {"simple": (63, 185, 80), "medium": (121, 192, 255), "complex": (210, 168, 255)}

TX0, TY0, TX1, TY1 = 80, 110, 1840, 900
CX, CY, LH = TX0 + 28, TY0 + 64, 32
ROWS = (TY1 - CY - 14) // LH
COLS = int((TX1 - TX0 - 56) // CHAR_W)


def header(d: ImageDraw.ImageDraw, i: int, n: int, title: str) -> None:
    d.rectangle([0, 0, W, 5], fill=ACCENT)
    d.text((80, 38), "Intelligent Model Router", font=UIB(28), fill=COL["head"], anchor="lm")
    d.text((1840, 38), f"{title}    {i}/{n}", font=UI(28), fill=COL["dim"], anchor="rm")


def caption(d: ImageDraw.ImageDraw, text: str | None) -> None:
    if not text:
        return
    f = UI(34)
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        trial = f"{cur} {w_}".strip()
        if f.getlength(trial) > 1640 and cur:
            lines.append(cur); cur = w_
        else:
            cur = trial
    lines.append(cur)
    lines = lines[-2:]
    top = 1000 - 26 * len(lines)
    width = max(f.getlength(l) for l in lines)
    d.rounded_rectangle([W / 2 - width / 2 - 28, top - 14, W / 2 + width / 2 + 28, top + 52 * len(lines) + 4],
                        radius=14, fill=(0, 0, 0))
    for k, l in enumerate(lines):
        d.text((W / 2, top + 22 + 52 * k), l, font=f, fill=(255, 255, 255), anchor="mm")


def base_frame(i: int, n: int, title: str, terminal: bool) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    header(d, i, n, title)
    if terminal:
        d.rounded_rectangle([TX0, TY0, TX1, TY1], radius=14, fill=PANEL, outline=EDGE, width=2)
        d.rounded_rectangle([TX0, TY0, TX1, TY0 + 44], radius=14, fill=CHROME)
        d.rectangle([TX0, TY0 + 30, TX1, TY0 + 44], fill=CHROME)
        for k, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            d.ellipse([TX0 + 20 + 26 * k, TY0 + 15, TX0 + 34 + 26 * k, TY0 + 29], fill=c)
        d.text(((TX0 + TX1) / 2, TY0 + 22), "PowerShell  -  ln-intelligent-model-router", font=UI(20),
               fill=COL["dim"], anchor="mm")
    return img


def terminal_state(evs: list[dict], tau: float) -> tuple[list, bool]:
    lines: list = []
    last, typing = None, False
    for ev in evs:
        if ev["t0"] > tau:
            break
        last = ev
        k = ev["type"]
        if k == "clear":
            lines = []
        elif k == "cmd":
            frac = min(1.0, (tau - ev["t0"]) / (ev["t1"] - ev["t0"]))
            typing = frac < 1
            lines.append([("PS> ", "prompt"), (ev["text"][: int(len(ev["text"]) * frac)], "cmd")])
        elif k == "out":
            lines += ev["lines"][: int((tau - ev["t0"]) / LINE_STEP) + 1]
        elif k == "stream":
            lines.append(ev["head"])
            text = "".join(txt for dt, txt in ev["deltas"] if ev["t0"] + dt <= tau)
            if text:
                lines += S.ask.wrap(text, max_lines=12)
            if tau >= ev["t0"] + ev["deltas"][-1][0]:
                lines += ev["footer"]
    done = last is None or {
        "clear": True, "cmd": False,
        "out": last["type"] == "out" and tau >= last["t0"] + len(last.get("lines", [])) * LINE_STEP,
        "stream": last["type"] == "stream" and tau >= last["t0"] + last.get("deltas", [[0]])[-1][0],
    }[last["type"]]
    blink = int(tau * 2) % 2 == 0
    if done:
        lines.append([("PS> ", "prompt")])
    elif last["type"] == "cmd" and not typing:
        lines[-1] = lines[-1] + [("  " + "|/-\\"[int(tau * 8) % 4], "dim")]  # running
    return soft_wrap(lines)[-ROWS:], typing or (done and blink)


def soft_wrap(lines: list) -> list:
    """Break rows longer than the terminal width onto continuation rows, like a real terminal."""
    out = []
    for segs in lines:
        row, col = [], 0
        for text, style in segs:
            while col + len(text) > COLS:
                take = COLS - col
                row.append((text[:take], style))
                out.append(row)
                row, col, text = [], 0, text[take:]
            if text:
                row.append((text, style)); col += len(text)
        out.append(row)
    return out


def draw_terminal(img: Image.Image, lines: list, cursor: bool) -> None:
    d = ImageDraw.Draw(img)
    for r, segs in enumerate(lines):
        col, y = 0, CY + r * LH
        for text, style in segs:
            if col >= COLS:
                break
            text = text[: COLS - col]
            d.text((CX + col * CHAR_W, y), text, font=MONO, fill=COL.get(style, COL["text"]))
            col += len(text)
        if cursor and r == len(lines) - 1:
            d.rectangle([CX + col * CHAR_W, y + 2, CX + (col + 1) * CHAR_W - 2, y + 27], fill=(200, 205, 212))


def box(d, xy, title, lines, color, title_size=30):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, radius=16, fill=PANEL, outline=color, width=3)
    d.text(((x0 + x1) / 2, y0 + 36), title, font=UIB(title_size), fill=color, anchor="mm")
    for k, l in enumerate(lines):
        d.text(((x0 + x1) / 2, y0 + 82 + 36 * k), l, font=UI(24), fill=COL["text"], anchor="mm")


def arrow(d, a, b, color=(110, 118, 129)):
    d.line([a, b], fill=color, width=4)
    (x0, y0), (x1, y1) = a, b
    import math
    ang = math.atan2(y1 - y0, x1 - x0)
    pts = [(x1, y1), (x1 - 18 * math.cos(ang - 0.45), y1 - 18 * math.sin(ang - 0.45)),
           (x1 - 18 * math.cos(ang + 0.45), y1 - 18 * math.sin(ang + 0.45))]
    d.polygon(pts, fill=color)


def draw_diagram(img: Image.Image, groups: int) -> None:
    d = ImageDraw.Draw(img)
    if groups >= 1:
        box(d, (110, 400, 420, 620), "Your app", ["OpenAI SDK, curl,", "any OpenAI client"], COL["key"])
        box(d, (540, 340, 940, 680), "Router :8080", ["1. score complexity 0-1", "2. pick a tier",
                                                    "3. fall back on failure", "FastAPI"], ACCENT)
        arrow(d, (420, 510), (536, 510))
    if groups >= 2:
        tiers = [("simple", "score <= 0.30", "Qwen3-0.6B", 170), ("medium", "score <= 0.60", "Qwen3-4B", 410),
                 ("complex", "score <= 1.00", "Bonsai-8B", 650)]
        for name, rng, model, y in tiers:
            box(d, (1060, y, 1440, y + 200), name, [rng, model], TIER_COL[name])
            arrow(d, (940, 510), (1056, y + 100), TIER_COL[name])
    if groups >= 3:
        box(d, (1540, 170, 1820, 850), "Lemonade", ["local models", ":13305", "", "GPU / CPU", "on this PC"], ACCENT)
        for y in (270, 510, 750):
            arrow(d, (1440, y), (1536, y))
    if groups >= 4:
        d.text((W / 2, 880), "model fails?  ->  next model in the tier  ->  higher tiers  ->  lower tiers",
               font=UI(28), fill=COL["warn"], anchor="mm")


def draw_title(img: Image.Image) -> None:
    d = ImageDraw.Draw(img)
    d.text((W / 2, 380), "Intelligent Model Router", font=UIB(96), fill=COL["head"], anchor="mm")
    d.text((W / 2, 490), "Route each request to the right local model, based on task complexity",
           font=UI(40), fill=COL["text"], anchor="mm")
    for k, (t, c) in enumerate([("Lemonade", ACCENT), ("FastAPI", COL["good"]), ("OpenAI-compatible", COL["key"])]):
        x = W / 2 + (k - 1) * 330
        d.rounded_rectangle([x - 140, 580, x + 140, 640], radius=30, outline=c, width=3)
        d.text((x, 610), t, font=UIB(28), fill=c, anchor="mm")


def draw_outro(img: Image.Image, shown: int) -> None:
    d = ImageDraw.Draw(img)
    bullets = ["Easy requests: fast answers from a small model",
               "Hard requests: your strongest model.  Failures: automatic fallback",
               "OpenAI-compatible  |  one YAML config  |  runs entirely locally"]
    for k in range(min(shown, 3)):
        d.ellipse([230, 240 + 110 * k, 254, 264 + 110 * k], fill=ACCENT)
        d.text((290, 252 + 110 * k), bullets[k], font=UI(44), fill=COL["head"], anchor="lm")
    if shown >= 3:
        d.rounded_rectangle([230, 600, 1690, 860], radius=16, fill=PANEL, outline=EDGE, width=2)
        for k, l in enumerate(["lemonade status", "python main.py",
                               'client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")']):
            d.text((280, 650 + 64 * k), "PS> " if k < 2 else "    ", font=MONO, fill=COL["prompt"])
            d.text((280 + 4 * CHAR_W, 650 + 64 * k), l, font=MONO, fill=COL["cmd"])


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reuse demo/output/capture.json")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cap_path = OUT / "capture.json"

    if a.reuse and cap_path.exists():
        cap = json.loads(cap_path.read_text(encoding="utf-8"))
    else:
        print("capturing live output ...")
        try:
            cap = S.capture()
        finally:
            print("router restarted for you, pid", S.start_detached_main())
        cap_path.write_text(json.dumps(cap, indent=1), encoding="utf-8")
    scenes = S.build_scenes(json.loads(json.dumps(cap)))

    print("narrating ...")
    audio, srt, t_abs = bytearray(), [], 0.0
    for sc in scenes:
        wavs = [tts(x) for x in sc["say"]]
        pcm = [read_pcm(w) for w in wavs]
        starts, t = [], LEAD
        for p in pcm:
            starts.append(t); t += len(p) / (2 * SR) + GAP
        sc["starts"], sc["ends"] = starts, [st + len(p) / (2 * SR) for st, p in zip(starts, pcm)]
        sc["events"], anim_end = timeline(sc, starts)
        sc["dur"] = round(max(t - GAP + TAIL, anim_end + 1.5) * FPS) / FPS
        track = bytearray(int(sc["dur"] * SR) * 2)
        for st, p in zip(starts, pcm):
            o = int(st * SR) * 2
            track[o:o + len(p)] = p
        audio += track
        for x, st, en in zip(sc["say"], starts, sc["ends"]):
            srt.append((t_abs + st, t_abs + en + 0.3, x))
        t_abs += sc["dur"]

    with wave.open(str(OUT / "narration.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(bytes(audio))
    ts = lambda x: f"{int(x // 3600):02}:{int(x % 3600 // 60):02}:{int(x % 60):02},{int(x * 1000 % 1000):03}"
    (OUT / "router-demo.srt").write_text(
        "\n".join(f"{k + 1}\n{ts(a_)} --> {ts(b_)}\n{x}\n" for k, (a_, b_, x) in enumerate(srt)), encoding="utf-8")

    print(f"rendering {t_abs:.0f}s of video ...")
    mp4 = OUT / "router-demo.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", str(OUT / "narration.wav"), "-c:v", "libx264",
                           "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                           "-ar", "48000", "-c:a", "aac", "-b:a", "160k",
                           "-shortest", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    n = len(scenes)
    for i, sc in enumerate(scenes, 1):
        base = base_frame(i, n, sc["title"], sc["kind"] == "terminal")
        last_key, last_bytes = None, b""
        for f in range(int(round(sc["dur"] * FPS))):
            tau = f / FPS
            cap_i = next((k for k in range(len(sc["starts"]) - 1, -1, -1) if sc["starts"][k] <= tau), None)
            cap_txt = sc["say"][cap_i] if cap_i is not None and tau <= sc["ends"][cap_i] + GAP else None
            if sc["kind"] == "terminal":
                lines, cur = terminal_state(sc["events"], tau)
                key = (repr(lines), cur, cap_txt)
            else:
                shown = sum(1 for st in sc["starts"] if st <= tau)
                key = (shown, cap_txt)
            if key != last_key:
                img = base.copy()
                if sc["kind"] == "terminal":
                    draw_terminal(img, lines, cur)
                elif sc["kind"] == "diagram":
                    draw_diagram(img, shown)
                elif sc["kind"] == "title":
                    draw_title(img)
                else:
                    draw_outro(img, shown)
                caption(ImageDraw.Draw(img), cap_txt)
                last_key, last_bytes = key, img.tobytes()
            ff.stdin.write(last_bytes)
        print(f"  scene {i}/{n} {sc['title']!r}: {sc['dur']:.1f}s")
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print("done:", mp4)


if __name__ == "__main__":
    main()
