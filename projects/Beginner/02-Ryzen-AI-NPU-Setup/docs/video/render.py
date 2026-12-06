"""Render the narrated setup video from storyboard.json + real captures.

  python docs/video/render.py [--tts-url URL] [--voice af_heart] [--out docs/video/out]

* Every terminal scene shows a command and its REAL output, read from
  docs/video/capture/<id>.json (written by capture.py). No output is typed by hand.
* Narration: local Kokoro TTS served by Lemonade (/api/v1/audio/speech).
* Output: <out>/ryzen-ai-npu-setup.mp4 with soft subtitles and chapters, plus a
  sidecar .srt and a Markdown transcript.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import textwrap
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / "capture"
W, H = 1920, 1080
BG = (18, 18, 20)
PANEL = (12, 12, 14)
INK = (236, 236, 236)
MUTED = (150, 150, 155)
ACCENT = (237, 28, 36)      # title bar rule
PROMPT = (51, 140, 237)
GOOD = (10, 172, 35)
FONTS = Path("C:/Windows/Fonts")


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (name, "segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(str(FONTS / candidate), size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE = font("segoeuib.ttf", 64)
F_SUB = font("segoeui.ttf", 34)
F_BAR = font("segoeuisb.ttf", 30)
F_MONO = font("consola.ttf", 24)
F_SMALL = font("segoeui.ttf", 24)
F_SYM = font("seguisym.ttf", 24)
FALLBACK_CHARS = {"✓": GOOD, "✕": (220, 60, 61), "✗": (220, 60, 61), "▶": (51, 140, 237)}


def draw_mono(d: ImageDraw.ImageDraw, x: float, y: float, text: str, fill) -> None:
    """Draw on a fixed monospace grid; glyphs Consolas lacks come from Segoe UI Symbol."""
    cell = d.textlength("M", font=F_MONO)
    run_start, run = x, ""
    for i, ch in enumerate(text):
        if ch in FALLBACK_CHARS:
            if run:
                d.text((run_start, y), run, font=F_MONO, fill=fill)
            d.text((x + i * cell, y + 1), ch, font=F_SYM, fill=FALLBACK_CHARS[ch])
            run, run_start = "", x + (i + 1) * cell
        else:
            run += ch
    if run:
        d.text((run_start, y), run, font=F_MONO, fill=fill)


# ----------------------------------------------------------------------------- frames

def header(d: ImageDraw.ImageDraw, chapter: str, title: str) -> None:
    d.rectangle([0, 0, W, 96], fill=(28, 28, 32))
    d.rectangle([0, 96, W, 100], fill=ACCENT)
    d.text((48, 26), chapter, font=F_BAR, fill=MUTED)
    cw = d.textlength(chapter, font=F_BAR)
    d.text((48 + cw + 24, 26), title, font=F_BAR, fill=INK)


def footer(d: ImageDraw.ImageDraw, text: str) -> None:
    d.text((48, H - 44), text, font=F_SMALL, fill=MUTED)


def title_frame(title: str, subtitle: str, lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([120, 360, 128, 640], fill=ACCENT)
    d.text((168, 360), title, font=F_TITLE, fill=INK)
    d.text((168, 450), subtitle, font=F_SUB, fill=MUTED)
    y = 530
    for line in lines:
        # "col1   col2": a run of 3+ spaces separates two columns; align col2 at a fixed x
        cols = re.split(r"\s{3,}", line.strip())
        d.text((168, y), cols[0], font=F_SMALL, fill=MUTED)
        if len(cols) > 1:
            d.text((700, y), cols[1], font=F_SMALL, fill=MUTED)
        y += 38
    return img


def wrap_lines(text: str, width: int) -> list[str]:
    out = []
    for raw in text.replace("\t", "    ").splitlines():
        raw = raw.rstrip()
        if not raw:
            out.append("")
            continue
        out += textwrap.wrap(raw, width, replace_whitespace=False, drop_whitespace=False,
                             break_long_words=True) or [""]
    return out


def terminal_frame(chapter: str, title: str, command: str, output: str | None,
                   ok: bool | None, foot: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    header(d, chapter, title)
    x0, y0, x1, y1 = 48, 122, W - 48, H - 62
    d.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=PANEL, outline=(48, 48, 54), width=2)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([x0 + 20 + i * 26, y0 + 16, x0 + 36 + i * 26, y0 + 32], fill=c)
    d.text((x0 + 110, y0 + 10), "PowerShell", font=F_SMALL, fill=MUTED)
    cols = int((x1 - x0 - 48) / d.textlength("M", font=F_MONO))
    line_h = 28
    max_lines = int((y1 - y0 - 70) / line_h)
    cmd_lines = []
    for i, l in enumerate(wrap_lines(command, cols - 4)):
        cmd_lines.append(("PS> " if i == 0 else "    ") + l)
    out_lines = wrap_lines(output, cols) if output is not None else []
    # Keep the command; if the output is too long show its head and tail.
    room = max_lines - len(cmd_lines) - 1
    if len(out_lines) > room:
        head = room // 2
        tail = room - head - 1
        skipped = len(out_lines) - head - tail
        out_lines = out_lines[:head] + [f"   ... ({skipped} lines omitted) ..."] + out_lines[-tail:]
    y = y0 + 56
    for l in cmd_lines[:max_lines]:
        d.text((x0 + 24, y), l, font=F_MONO, fill=PROMPT if l.startswith("PS>") else (120, 180, 245))
        y += line_h
    if output is not None:
        y += 8
        for l in out_lines:
            draw_mono(d, x0 + 24, y, l, INK)
            y += line_h
    if ok is not None:
        label = "exit 0" if ok else "non-zero exit"
        color = GOOD if ok else (220, 60, 61)
        tw = d.textlength(label, font=F_SMALL)
        d.rounded_rectangle([x1 - tw - 52, y0 + 10, x1 - 16, y0 + 44], radius=16, outline=color, width=2)
        d.text((x1 - tw - 34, y0 + 12), label, font=F_SMALL, fill=color)
    footer(d, foot)
    return img


def note_frame(chapter: str, title: str, text: str, foot: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    header(d, chapter, title)
    y = 200
    for para in text.split("\n"):
        for line in textwrap.wrap(para, 70) or [""]:
            d.text((120, y), line, font=F_SUB, fill=INK)
            y += 52
        y += 20
    footer(d, foot)
    return img


def image_frame(chapter: str, title: str, path: Path, foot: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    header(d, chapter, title)
    shot = Image.open(path).convert("RGB")
    box_w, box_h = W - 160, H - 220
    scale = min(box_w / shot.width, box_h / shot.height, 2.0)
    shot = shot.resize((int(shot.width * scale), int(shot.height * scale)), Image.LANCZOS)
    x, y = (W - shot.width) // 2, 120 + (box_h - shot.height) // 2
    d.rectangle([x - 2, y - 2, x + shot.width + 1, y + shot.height + 1], outline=(60, 60, 66), width=2)
    img.paste(shot, (x, y))
    footer(d, foot)
    return img


# ----------------------------------------------------------------------------- audio

def tts(text: str, dest: Path, url: str, voice: str) -> float:
    body = json.dumps({"model": "kokoro-v1", "input": text, "voice": voice,
                       "response_format": "wav"}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        dest.write_bytes(resp.read())
    return audio_duration(dest)


def audio_duration(path: Path) -> float:
    # Kokoro returns 32-bit float WAV (format 3), which the wave module can't read.
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    return float(r.stdout.strip())


def ff(*args: str) -> None:
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    out = []
    for p in parts:
        out += textwrap.wrap(p, 90) if len(p) > 90 else [p]
    return [p for p in out if p]


# ----------------------------------------------------------------------------- main

def load_capture(cid: str) -> dict:
    path = CAPTURE / f"{cid}.json"
    if not path.exists():
        raise SystemExit(f"missing capture {path}: run the step with capture.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--storyboard", default=str(ROOT / "storyboard.json"))
    ap.add_argument("--tts-url", default="http://localhost:13305/api/v1/audio/speech")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--out", default=str(ROOT / "out"))
    args = ap.parse_args()

    board = json.loads(Path(args.storyboard).read_text(encoding="utf-8"))
    out = Path(args.out)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    scenes = board["scenes"]
    n_steps = max((s.get("step") or 0) for s in scenes)
    foot = board.get("footer", "")

    clips, subs, chapters, transcript = [], [], [], [f"# {board['title']}\n"]
    t = 0.0
    for i, sc in enumerate(scenes):
        sid = f"{i:02d}"
        chapter = f"Step {sc['step']}/{n_steps}" if sc.get("step") else sc.get("chapter", "")
        frames: list[tuple[Image.Image, float | None]] = []
        kind = sc["kind"]
        cap = None
        if kind == "title":
            frames.append((title_frame(sc["title"], sc.get("subtitle", ""), sc.get("lines", [])), None))
        elif kind == "terminal":
            cap = load_capture(sc["capture"])
            command = sc.get("command_override") or cap["command"]
            output = cap["output"]
            # Selection only (never rewriting): a line range, an include and/or exclude regex.
            if sc.get("output_lines"):
                a, b = sc["output_lines"]
                output = "\n".join(output.splitlines()[a:b])
            if sc.get("output_filter"):
                rx = re.compile(sc["output_filter"], re.I)
                output = "\n".join(l for l in output.splitlines() if rx.search(l))
            if sc.get("output_exclude"):
                rx = re.compile(sc["output_exclude"], re.I)
                output = "\n".join(l for l in output.splitlines() if not rx.search(l))
            ok = cap.get("exit_code", 0) == 0
            frames.append((terminal_frame(chapter, sc["title"], command, None, None, foot), 1.6))
            frames.append((terminal_frame(chapter, sc["title"], command, output, ok, foot), None))
        elif kind == "note":
            cap = load_capture(sc["capture"]) if sc.get("capture") else None
            frames.append((note_frame(chapter, sc["title"], sc.get("text") or cap["text"], foot), None))
        elif kind == "images":
            paths = [ROOT / p for p in sc["images"] if (ROOT / p).exists()]
            for p in paths:
                frames.append((image_frame(chapter, sc["title"], p, foot), "share"))
            if not frames:
                frames.append((note_frame(chapter, sc["title"], sc.get("fallback_text", ""), foot), None))
        else:
            raise SystemExit(f"unknown scene kind {kind}")

        # Narration cache: re-synthesise only when the text or voice changes.
        key = hashlib.sha1(f"{args.voice}|{sc['narration']}".encode()).hexdigest()[:12]
        wav = work / f"{sid}-{key}.wav"
        if wav.exists():
            dur_audio = audio_duration(wav)
        else:
            dur_audio = tts(sc["narration"], wav, args.tts_url, args.voice)
        total = dur_audio + 0.9
        fixed = sum(d for _, d in frames if isinstance(d, (int, float)))
        flexible = [k for k, (_, d) in enumerate(frames) if not isinstance(d, (int, float))]
        remaining = max(1.0, total - fixed)
        concat = work / f"{sid}.txt"
        lines = []
        for k, (img, d) in enumerate(frames):
            png = work / f"{sid}-{k}.png"
            img.save(png)
            dur = d if isinstance(d, (int, float)) else remaining / len(flexible)
            lines.append(f"file '{png.name}'\nduration {dur:.3f}")
        # concat demuxer: repeat the last image so its duration is honoured
        lines.append(f"file '{sid}-{len(frames) - 1}.png'")
        concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
        clip = work / f"{sid}.mp4"
        ff("-f", "concat", "-safe", "0", "-i", str(concat), "-i", str(wav),
           "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,apad", "-t", f"{total:.3f}",
           "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-tune", "stillimage",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", str(clip))
        clips.append(clip)

        # subtitles: sentences spread over the narration by length
        parts = sentences(sc["narration"])
        total_chars = sum(len(p) for p in parts) or 1
        st = t + 0.15
        for p in parts:
            d = dur_audio * len(p) / total_chars
            subs.append((st, st + d, p))
            st += d
        # ffmpeg's MP4 chapter track stores durations at a ~1/48e6 timescale in 32 bits, so
        # chapters over ~44 s overflow ("Application provided duration ... is invalid").
        name = f"{chapter} {sc['title']}".strip()
        parts_n = max(1, int(total // 40) + (1 if total % 40 else 0))
        step = total / parts_n
        for k in range(parts_n):
            chapters.append((t + k * step, t + (k + 1) * step, name if k == 0 else f"{name} (continued)"))
        transcript.append(f"\n## {chapter} {sc['title']}".rstrip())
        transcript.append(f"\n{sc['narration']}\n")
        if cap and cap.get("kind") == "command":
            cmd = sc.get("command_override") or cap["command"]
            transcript.append(f"```powershell\n{cmd}\n```\n")
        t += total
        print(f"scene {sid} {total:5.1f}s  {sc['title']}", flush=True)

    concat_all = work / "all.txt"
    concat_all.write_text("".join(f"file '{c.name}'\n" for c in clips), encoding="utf-8")
    joined = work / "joined.mp4"
    ff("-f", "concat", "-safe", "0", "-i", str(concat_all), "-c", "copy", str(joined))

    out_name = board.get("output_name", "video")
    srt = out / f"{out_name}.srt"
    srt.write_text("".join(f"{k + 1}\n{srt_time(a)} --> {srt_time(b)}\n{txt}\n\n"
                           for k, (a, b, txt) in enumerate(subs)), encoding="utf-8")
    meta = work / "chapters.txt"
    meta.write_text(";FFMETADATA1\ntitle=" + board["title"] + "\n" + "".join(
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\nEND={int(b * 1000)}\ntitle={c}\n"
        for a, b, c in chapters), encoding="utf-8")
    final = out / f"{out_name}.mp4"
    # -map_chapters 2: use our chapter file; the concat demuxer adds its own per-clip chapters.
    ff("-i", str(joined), "-i", str(srt), "-i", str(meta), "-map", "0:v", "-map", "0:a", "-map", "1",
       "-map_metadata", "2", "-map_chapters", "2", "-c", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
       "-movflags", "+faststart", str(final))
    (out / f"{out_name}.md").write_text("\n".join(transcript), encoding="utf-8")
    print(f"\nvideo: {final}  ({t / 60:.1f} min)\nsubtitles: {srt}\ntranscript: {out / f'{out_name}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
