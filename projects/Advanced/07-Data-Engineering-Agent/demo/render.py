"""Render demo/transcript.json + demo/narration.json into a narrated MP4.

Narration: Kokoro TTS served by Lemonade (/api/v1/audio/speech). Video: Pillow frames piped to ffmpeg.
    python demo/render.py   -> demo/out/data_engineering_agent_demo.mp4
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import textwrap
import urllib.request
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
AUDIO = OUT / "audio"
W, H, FPS = 1920, 1080, 30
LEMONADE = "http://localhost:13305/api/v1"
VOICE = "am_michael"

FONTS = Path("C:/Windows/Fonts")
MONO = str(FONTS / "CascadiaMono.ttf") if (FONTS / "CascadiaMono.ttf").exists() else str(FONTS / "consola.ttf")
MONO_B = str(FONTS / "consolab.ttf")
SANS = str(FONTS / "segoeui.ttf")
SANS_B = str(FONTS / "segoeuib.ttf")

BG = (11, 14, 20)
TERM_BG = (18, 22, 30)
BORDER = (44, 52, 66)
ACCENT = (255, 196, 61)  # lemonade yellow
COLORS = {
    "cmd": (126, 231, 135), "prompt": (121, 192, 255), "tool": (255, 196, 61), "sql": (210, 168, 255),
    "result": (201, 209, 217), "err": (255, 123, 114), "warn": (255, 166, 87), "answer": (240, 246, 252),
    "meta": (125, 133, 144), "code": (210, 168, 255),
}

FEATURES = [
    ("connect", "Connect to DuckDB or PostgreSQL"),
    ("nl2sql", "Generate SQL from natural language"),
    ("metadata", "Inspect schemas and metadata"),
    ("etl", "Build ETL workflows"),
    ("quality", "Validate data quality"),
    ("mcp", "Expose tools over MCP"),
]


def font(path, size):
    return ImageFont.truetype(path, size)


F_TERM = font(MONO, 21)
F_TERM_B = font(MONO_B, 21)
CHAR_W = F_TERM.getlength("M")
LINE_H = 29
F_TITLE = font(SANS_B, 40)
F_SMALL = font(SANS, 24)
F_SUB = font(SANS, 30)
F_FEAT = font(SANS, 23)
F_FEAT_B = font(SANS_B, 23)

TERM_X, TERM_Y, TERM_W = 40, 150, 1330
TERM_H = H - TERM_Y - 150
SIDE_X = TERM_X + TERM_W + 30
COLS = int((TERM_W - 50) / CHAR_W)
VISIBLE = int((TERM_H - 70) / LINE_H)


# ---------------------------------------------------------------- narration
def tts(text: str, path: Path) -> float:
    if not path.exists():
        body = json.dumps({"model": "kokoro-v1", "input": text, "voice": VOICE, "response_format": "wav"}).encode()
        req = urllib.request.Request(f"{LEMONADE}/audio/speech", data=body,
                                     headers={"Content-Type": "application/json"})
        raw = path.with_suffix(".float.wav")
        with urllib.request.urlopen(req, timeout=300) as r:
            raw.write_bytes(r.read())
        # Kokoro returns 32-bit float WAV; convert to 16-bit PCM 48 kHz
        subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw),
                        "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(path)], check=True)
        raw.unlink()
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


# ---------------------------------------------------------------- transcript -> styled lines
def clean_answer(lines: list[dict]) -> list[dict]:
    out, in_code = [], False
    for ln in lines:
        if ln["kind"] != "answer":
            out.append(ln)
            continue
        t = ln["text"]
        if t.strip().startswith("```"):
            in_code = not in_code
            continue
        t = t.replace("**", "").replace("`", "")
        t = re.sub(r"^#+\s*", "", t)
        out.append({"kind": "code" if in_code else "answer", "text": ("    " + t) if in_code else t})
    # drop consecutive blank lines
    res = []
    for ln in out:
        if not ln["text"].strip() and res and not res[-1]["text"].strip():
            continue
        res.append(ln)
    return res


def align_tables(lines: list[dict]) -> list[dict]:
    """Turn runs of markdown table rows into aligned columns with a rule under the header."""
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln["kind"] in {"result", "err", "answer"} and ln["text"].strip().startswith("|"):
            j = i
            while j < len(lines) and lines[j]["kind"] == ln["kind"] and lines[j]["text"].strip().startswith("|"):
                j += 1
            indent = ln["text"][: len(ln["text"]) - len(ln["text"].lstrip())]
            rows = [[c.strip() for c in l["text"].strip().strip("|").split(" | ")] for l in lines[i:j]]
            rows = [r for r in rows if not all(set(c) <= set("-:|") for c in r)]
            widths = [max(len(r[k]) if k < len(r) else 0 for r in rows) for k in range(max(map(len, rows)))]
            for n, r in enumerate(rows):
                cells = [(r[k] if k < len(r) else "").ljust(widths[k]) for k in range(len(widths))]
                out.append({"kind": ln["kind"], "text": indent + "  ".join(cells).rstrip()})
                if n == 0:
                    out.append({"kind": "meta", "text": indent + "  ".join("─" * w for w in widths)})
            i = j
        else:
            out.append(ln)
            i += 1
    return out


def wrap(lines: list[dict]) -> list[dict]:
    out = []
    for ln in lines:
        # glyphs the terminal font lacks: draw ASCII stand-ins, drop emoji
        t = ln["text"].replace("⚠", "[!]").replace("✅", "[ok]").replace("❌", "[x]").rstrip()
        t = "".join(ch for ch in t if ord(ch) < 0x2600 or ch in "─▌")
        if ln["kind"] in {"result", "err", "meta"} and "  " in t.strip() and len(t) > COLS and ln["kind"] != "answer":
            out.append({**ln, "text": t[:COLS - 1] + ("…" if len(t) > COLS else "")})
            continue
        indent = len(t) - len(t.lstrip())
        parts = textwrap.wrap(t, COLS, subsequent_indent=" " * (indent + 2), break_long_words=True) or [""]
        out += [{**ln, "text": p} for p in parts]
    return out


def schedule(lines: list[dict], start: float) -> tuple[list[float], list[int], float]:
    """Time each line appears; for prompt/cmd lines also how fast they type."""
    times, t = [], start
    for i, ln in enumerate(lines):
        k = ln["kind"]
        if k in {"prompt", "cmd"}:
            t += 0.5
            times.append(t)
            t += min(2.2, len(ln["text"]) / 38) + 0.4
            if k == "prompt" and not ln["text"].startswith("de> /"):
                t += 1.2  # model thinking
        elif k == "tool":
            t += 0.55
            times.append(t)
        elif k in {"answer", "code"}:
            if i and lines[i - 1]["kind"] not in {"answer", "code"}:
                t += 0.6
            t += 0.11
            times.append(t)
        else:
            t += 0.045
            times.append(t)
    return times, [], t


# ---------------------------------------------------------------- drawing
def base_frame(title: str, active: str | None, subtitle: str, done: set[str]) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # header
    d.rectangle([0, 0, W, 6], fill=ACCENT)
    d.text((40, 38), "Demo · Data Engineering Agent", font=F_SMALL, fill=(139, 148, 158))
    d.text((40, 72), title, font=F_TITLE, fill=(240, 246, 252))
    stack = "Lemonade · Python · SQL · DuckDB · PostgreSQL · MCP"
    d.text((W - 40 - d.textlength(stack, font=F_SMALL), 38), stack, font=F_SMALL, fill=ACCENT)
    # terminal frame
    d.rounded_rectangle([TERM_X, TERM_Y, TERM_X + TERM_W, TERM_Y + TERM_H], 14, fill=TERM_BG, outline=BORDER, width=2)
    for j, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([TERM_X + 20 + j * 26, TERM_Y + 16, TERM_X + 34 + j * 26, TERM_Y + 30], fill=c)
    d.text((TERM_X + 110, TERM_Y + 11), "de-agent  —  local LLM via Lemonade (Qwen3-4B)", font=F_FEAT, fill=(139, 148, 158))
    d.line([TERM_X, TERM_Y + 46, TERM_X + TERM_W, TERM_Y + 46], fill=BORDER, width=2)
    # side panel: feature checklist
    d.rounded_rectangle([SIDE_X, TERM_Y, W - 40, TERM_Y + TERM_H], 14, fill=(15, 19, 26), outline=BORDER, width=2)
    d.text((SIDE_X + 26, TERM_Y + 22), "WHAT IT DOES", font=F_FEAT_B, fill=(139, 148, 158))
    y = TERM_Y + 70
    for key, label in FEATURES:
        on = key == active
        if on:
            d.rounded_rectangle([SIDE_X + 12, y - 8, W - 52, y + 62], 10, fill=(40, 34, 14), outline=ACCENT, width=2)
        mark = "✔" if key in done else ("▶" if on else "○")
        mc = (126, 231, 135) if key in done else (ACCENT if on else (90, 98, 110))
        d.text((SIDE_X + 28, y + 12), mark, font=font(str(FONTS / "seguisym.ttf"), 24), fill=mc)
        for k, part in enumerate(textwrap.wrap(label, 26)):
            d.text((SIDE_X + 66, y + 2 + k * 28), part, font=F_FEAT_B if on else F_FEAT,
                   fill=(240, 246, 252) if on else (170, 178, 188))
        y += 92
    d.text((SIDE_X + 26, TERM_Y + TERM_H - 92), "Everything runs locally:", font=F_FEAT, fill=(139, 148, 158))
    d.text((SIDE_X + 26, TERM_Y + TERM_H - 60), "no data leaves the machine", font=F_FEAT_B, fill=(126, 231, 135))
    # subtitle
    if subtitle:
        for k, part in enumerate(textwrap.wrap(subtitle, 100)[:2]):
            tw = d.textlength(part, font=F_SUB)
            d.text(((W - tw) / 2, H - 128 + k * 42), part, font=F_SUB, fill=(230, 237, 243))
    return img


def draw_term(img: Image.Image, lines: list[dict], times: list[float], t: float):
    d = ImageDraw.Draw(img)
    shown = []
    for ln, at in zip(lines, times):
        if t < at:
            break
        text = ln["text"]
        if ln["kind"] in {"prompt", "cmd"}:
            n = int((t - at) * 38)
            if n < len(text):
                text = text[:n] + "▌"
        shown.append((ln["kind"], text))
    if not shown and not lines:
        return
    # thinking indicator after a prompt line finished typing with nothing after it yet
    thinking = False
    if shown and shown[-1][0] == "prompt" and not shown[-1][1].endswith("▌") and len(shown) < len(lines):
        thinking = not shown[-1][1].startswith("de> /")
    view = shown[-VISIBLE + (1 if thinking else 0):] if len(shown) >= VISIBLE else shown
    y = TERM_Y + 62
    for kind, text in view:
        x = TERM_X + 24
        if kind == "prompt" and text.startswith("de>"):
            d.text((x, y), "de>", font=F_TERM_B, fill=ACCENT)
            d.text((x + CHAR_W * 4, y), text[4:], font=F_TERM_B, fill=COLORS["prompt"])
        elif kind == "cmd" and text.startswith("PS>"):
            d.text((x, y), "PS>", font=F_TERM_B, fill=COLORS["cmd"])
            body, _, comment = text[4:].partition("   #")
            d.text((x + CHAR_W * 4, y), body, font=F_TERM, fill=(230, 237, 243))
            if comment:
                d.text((x + CHAR_W * (4 + len(body) + 3), y), "#" + comment, font=F_TERM, fill=COLORS["meta"])
        else:
            if kind == "cmd":
                color = (230, 237, 243)
            elif kind == "result" and re.search(r"\bPASS\b", text):
                color = (126, 231, 135)
            elif kind == "result" and re.search(r"\b(FAIL|ERROR)\b", text):
                color = COLORS["err"]
            else:
                color = COLORS.get(kind, (201, 209, 217))
            d.text((x, y), text, font=F_TERM, fill=color)
        y += LINE_H
    if thinking:
        dots = "." * (1 + int(t * 3) % 3)
        d.text((TERM_X + 24, y), f"  Lemonade · thinking{dots}", font=F_TERM, fill=COLORS["meta"])


def title_card(t: float, dur: float, kind: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 6], fill=ACCENT)
    a = min(1.0, t / 0.8)
    def fade(c):
        return tuple(int(BG[i] + (c[i] - BG[i]) * a) for i in range(3))
    big = font(SANS_B, 92)
    if kind == "intro":
        lines = [("Demo", font(SANS, 44), ACCENT), ("Data Engineering Agent", big, (240, 246, 252))]
        bullets = [l for _, l in FEATURES]
    else:
        lines = [("Data Engineering Agent", big, (240, 246, 252)), ("local · private · open tools", font(SANS, 44), ACCENT)]
        bullets = ["pip install -e .   ·   python -m de_agent", "python -m de_agent.mcp_server  (MCP over stdio)",
                   "Lemonade on localhost:13305  ·  Qwen3-4B  ·  Kokoro TTS narration"]
    y = 230
    for text, f, c in lines:
        tw = d.textlength(text, font=f)
        d.text(((W - tw) / 2, y), text, font=f, fill=fade(c))
        y += f.size + 30
    y += 30
    for i, b in enumerate(bullets):
        bt = max(0.0, min(1.0, (t - 1.0 - i * 0.35) / 0.4))
        if bt <= 0:
            continue
        f = F_SUB if kind == "intro" else font(MONO, 30)
        tw = d.textlength(b, font=f)
        col = tuple(int(BG[k] + ((201, 209, 217)[k] - BG[k]) * bt) for k in range(3))
        d.text(((W - tw) / 2, y), b, font=f, fill=col)
        y += 54
    stack = ["Lemonade", "Python", "SQL", "DuckDB", "PostgreSQL", "MCP"]
    fb = font(SANS_B, 30)
    widths = [d.textlength(s, font=fb) + 56 for s in stack]
    x = (W - sum(widths) - 20 * (len(stack) - 1)) / 2
    for s, wdt in zip(stack, widths):
        d.rounded_rectangle([x, H - 190, x + wdt, H - 128], 31, outline=fade(ACCENT), width=3)
        d.text((x + 28, H - 182), s, font=fb, fill=fade((240, 246, 252)))
        x += wdt + 20
    return img


# ---------------------------------------------------------------- main
def main():
    transcript = json.loads((ROOT / "transcript.json").read_text(encoding="utf-8"))
    plan = json.loads((ROOT / "narration.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    AUDIO.mkdir(exist_ok=True)

    segments = []  # (scene, audio_path, duration)
    for i, sc in enumerate(plan):
        wav = AUDIO / f"{i:02d}_{sc['id']}.wav"
        if wav.exists() and sc.get("_text_hash") != hash(sc["text"]):
            pass
        adur = tts(sc["text"], wav)
        print(f"narration {sc['id']}: {adur:.1f}s")
        segments.append((sc, wav, adur))

    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    video_tmp = OUT / "video_only.mp4"
    proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                             "-crf", "18", "-pix_fmt", "yuv420p", str(video_tmp)], stdin=subprocess.PIPE)
    audio_parts, done, total = [], set(), 0.0
    for sc, wav, adur in segments:
        lead = 0.4
        if sc["id"] in {"intro", "outro"}:
            dur = adur + lead + 1.2
            n = int(dur * FPS)
            for f in range(n):
                proc.stdin.write(title_card(f / FPS, dur, sc["id"]).tobytes())
        else:
            lines = []
            for key in sc.get("scenes", [sc["id"]]):
                lines += wrap(align_tables(clean_answer(transcript[key])))
            times, _, end = schedule(lines, 0.6)
            # stretch line timing to fit the narration when the narration is longer
            target = max(adur + lead, 3.0)
            if end < target - 1.5:
                k = (target - 1.5) / end
                times = [x * k for x in times]
                end = target - 1.5
            dur = max(end + 1.8, adur + lead + 0.8)
            subs = sc.get("subtitles") or re.split(r"(?<=[.!?])\s+", sc["text"])
            n = int(dur * FPS)
            base_cache = {}
            for f in range(n):
                t = f / FPS
                # pick subtitle sentence proportional to narration progress
                prog = max(0.0, min(0.999, (t - lead) / adur))
                weights = [len(s) for s in subs]
                acc, idx = 0, 0
                for j, wgt in enumerate(weights):
                    acc += wgt
                    if prog * sum(weights) < acc:
                        idx = j
                        break
                sub = subs[idx] if t < lead + adur + 0.3 else ""
                key = (sub,)
                if key not in base_cache:
                    base_cache.clear()
                    base_cache[key] = base_frame(sc["title"], sc.get("feature"), sub, set(done))
                img = base_cache[key].copy()
                draw_term(img, lines, times, t)
                proc.stdin.write(img.tobytes())
            if sc.get("feature"):
                done.add(sc["feature"])
        audio_parts.append((wav, lead, dur))
        total += dur
        print(f"rendered {sc['id']}: {dur:.1f}s (total {total:.1f}s)")
    proc.stdin.close()
    proc.wait()

    # audio track: each narration clip delayed to its scene start
    inputs, filters, start = [], [], 0.0
    for i, (wav, lead, dur) in enumerate(audio_parts):
        inputs += ["-i", str(wav)]
        ms = int((start + lead) * 1000)
        filters.append(f"[{i + 1}:a]aresample=48000,adelay={ms}|{ms}[a{i}]")
        start += dur
    mix = "".join(f"[a{i}]" for i in range(len(audio_parts)))
    filters.append(f"{mix}amix=inputs={len(audio_parts)}:normalize=0,apad[aout]")
    final = OUT / "data_engineering_agent_demo.mp4"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(video_tmp), *inputs,
                    "-filter_complex", ";".join(filters), "-map", "0:v", "-map", "[aout]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(final)], check=True)
    print(f"wrote {final}  ({total:.1f}s)")


if __name__ == "__main__":
    sys.exit(main())
