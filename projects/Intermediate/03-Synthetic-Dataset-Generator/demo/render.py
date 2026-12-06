"""Render demo\\build\\cast.json (from record.py) into a narrated 1080p MP4.

Draws a terminal-style view of the real recorded commands and output, types the
commands, reveals output in real time (long steps become a labelled time-lapse),
burns in captions, lays the Kokoro narration underneath, and also writes an .srt.

    python demo\\render.py
"""
import json
import shutil
import subprocess
import textwrap
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "demo" / "build"
FRAMES = BUILD / "frames"
OUT_MP4 = ROOT / "demo" / "lemonade_synthgen_demo.mp4"
OUT_SRT = OUT_MP4.with_suffix(".srt")

W, H = 1920, 1080
GRID = 1 / 20            # timeline resolution (s)
LEAD, GAP, TAIL = 0.7, 0.35, 1.1
RATE = 24000             # narration sample rate (record.py normalises to this)

F = "C:/Windows/Fonts/"
mono = ImageFont.truetype(F + "consola.ttf", 24)
mono_b = ImageFont.truetype(F + "consolab.ttf", 24)
mono_i = ImageFont.truetype(F + "consolai.ttf", 24)
ui = ImageFont.truetype(F + "segoeui.ttf", 36)
ui_small = ImageFont.truetype(F + "segoeui.ttf", 24)
ui_title = ImageFont.truetype(F + "seguisb.ttf", 40)
card_title = ImageFont.truetype(F + "seguisb.ttf", 72)
card_sub = ImageFont.truetype(F + "segoeuil.ttf", 38)
card_item = ImageFont.truetype(F + "segoeui.ttf", 38)
card_mono = ImageFont.truetype(F + "consola.ttf", 34)
badge_f = ImageFont.truetype(F + "seguisb.ttf", 22)

C = dict(bg="#0b0f14", panel="#161b22", border="#30363d", text="#e6edf3", dim="#8b949e",
         accent="#FFD23F", prompt="#7ee787", out="#c9d1d9", err="#ff7b72", ok="#7ee787",
         port="#79c0ff", caption_bg="#05070a")

TERM = (60, 130, 1860, 860)            # x0, y0, x1, y1
TITLEBAR = 44
PAD = 22
LINE_H = 32
CHAR_W = mono.getlength("M")
COLS = int((TERM[2] - TERM[0] - 2 * PAD) // CHAR_W)
ROWS = int((TERM[3] - TERM[1] - TITLEBAR - 2 * PAD) // LINE_H)
PROMPT = "PS ln-synthetic-dataset-creation> "


# ------------------------------------------------------------------ audio
def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def build_timeline(cast):
    """Assign absolute times to every scene, sentence and command."""
    t = 0.0
    for sc in cast:
        cursor = LEAD
        for s in sc["sentences"]:
            s["path"] = BUILD / s["wav"]
            s["dur"] = wav_seconds(s["path"])
            s["start"] = cursor
            cursor += s["dur"] + GAP
        narr_end = cursor - GAP
        # command plan: typing time + output window, scaled into the narration
        cmds = sc.get("commands", [])
        if cmds:
            for c in cmds:
                c["type_t"] = min(max(len(c["display"]) * 0.018, 0.5), 2.2)
                c["weight"] = 1 + min(c["duration"], 60) / 4 + len(c["lines"]) / 15
            fixed = sum(c["type_t"] + 0.35 for c in cmds)
            avail = max(narr_end - 0.4 - fixed, 0.8 * len(cmds))
            tw = sum(c["weight"] for c in cmds)
            cur = 0.4
            for c in cmds:
                c["start"] = cur
                c["out_start"] = cur + c["type_t"] + 0.2
                c["out_win"] = max(avail * c["weight"] / tw, 0.8)
                c["speed"] = max(c["duration"] / (c["out_win"] * 0.9), 1.0)
                cur = c["out_start"] + c["out_win"] + 0.15
            narr_end = max(narr_end, cur)
        sc["dur"] = narr_end + TAIL
        sc["t0"] = t
        t += sc["dur"]
    return t


def build_audio(cast, total: float, out: Path):
    buf = bytearray(int(total * RATE) * 2)
    for sc in cast:
        for s in sc["sentences"]:
            with wave.open(str(s["path"])) as w:
                assert w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() == 1
                data = w.readframes(w.getnframes())
            off = int((sc["t0"] + s["start"]) * RATE) * 2
            buf[off:off + len(data)] = data[: len(buf) - off]
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(buf))


def write_srt(cast, path: Path):
    def ts(x):
        ms = int(round(x * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    n, out = 0, []
    for sc in cast:
        for s in sc["sentences"]:
            n += 1
            a = sc["t0"] + s["start"]
            out.append(f"{n}\n{ts(a)} --> {ts(a + s['dur'])}\n{s['caption']}\n")
    path.write_text("\n".join(out), encoding="utf-8")


# ------------------------------------------------------------------ state
def color_for(text: str) -> str:
    low = text.lower()
    if text.lstrip().startswith("!") or "traceback" in low or "error" in low or "failed after" in low:
        return C["err"]
    if any(k in low for k in ("successfully", " is up", "lemonade ok", "done:", "server is running")):
        return C["ok"]
    if "listening" in low or "exit code" in low or low.startswith("listening on"):
        return C["port"]
    return C["out"]


def wrap(text: str, width: int):
    if not text:
        return [""]
    return [text[i:i + width] for i in range(0, len(text), width)]


def scene_state(sc, t: float):
    """Everything visible at scene-local time t, as a hashable tuple."""
    cap = next((s["caption"] for s in sc["sentences"] if s["start"] - 0.15 <= t < s["start"] + s["dur"] + GAP), "")
    if sc.get("kind") == "card":
        shown = sum(1 for i in range(len(sc.get("bullets", []))) if t >= LEAD + 0.9 + i * 0.7)
        return ("card", shown, cap)

    lines, badge, cursor_on = [], None, int(t * 2) % 2 == 0
    typing = False
    for c in sc["commands"]:
        if t < c["start"]:
            lines.append((("prompt", PROMPT), ("cmd", "")))
            break
        disp = c["display"].splitlines()
        n_chars = sum(len(l) for l in disp)
        typed = n_chars if t >= c["start"] + c["type_t"] else int(n_chars * (t - c["start"]) / c["type_t"])
        typing = typed < n_chars
        left = typed
        for i, l in enumerate(disp):
            seg = l[:max(left, 0)]
            left -= len(l)
            prefix = PROMPT if i == 0 else ">> "
            style = "comment" if l.lstrip().startswith("#") else "cmd"
            if i == 0 or seg:
                lines.append((("prompt" if i == 0 else "cont", prefix), (style, seg)))
            if left <= 0:
                break
        if t < c["out_start"]:
            break
        real = (t - c["out_start"]) * c["speed"]
        for ln in c["lines"]:
            if ln["t"] <= real:
                lines.append((("out", ln["text"]),))
        done = real >= c["duration"]
        if c["speed"] > 1.2 and not done:
            badge = (f"TIME-LAPSE  x{c['speed']:.1f}", f"real time {int(min(real, c['duration'])) // 60}:{int(min(real, c['duration'])) % 60:02d}")
        if not done:
            break
    else:
        lines.append((("prompt", PROMPT), ("cmd", "")))
    return ("term", tuple(lines), cap, badge, cursor_on and not typing or typing)


# ------------------------------------------------------------------ drawing
def draw_header(d, sc, idx, n, progress):
    d.rectangle([0, 0, W, 6], fill="#1f242c")
    d.rectangle([0, 0, int(W * progress), 6], fill=C["accent"])
    d.ellipse([60, 38, 92, 70], fill=C["accent"])
    d.ellipse([70, 46, 82, 58], fill="#e0b400")
    d.text((110, 30), sc["title"], font=ui_title, fill=C["text"])
    label = f"Lemonade · Synthetic Dataset Demo   {idx + 1}/{n}"
    d.text((W - 60 - ui_small.getlength(label), 44), label, font=ui_small, fill=C["dim"])


def draw_caption(d, cap):
    d.rectangle([0, 885, W, H], fill=C["caption_bg"])
    if not cap:
        return
    words, lines, cur = cap.split(), [], ""
    for w_ in words:
        trial = f"{cur} {w_}".strip()
        if ui.getlength(trial) > W - 240 and cur:
            lines.append(cur)
            cur = w_
        else:
            cur = trial
    lines.append(cur)
    lines = lines[:2]
    y = 985 - len(lines) * 26
    for l in lines:
        d.text(((W - ui.getlength(l)) / 2, y), l, font=ui, fill=C["text"])
        y += 52


def render_term(d, lines, badge, cursor):
    x0, y0, x1, y1 = TERM
    d.rounded_rectangle([x0, y0, x1, y1], 14, fill=C["panel"], outline=C["border"], width=2)
    d.rounded_rectangle([x0, y0, x1, y0 + TITLEBAR], 14, fill="#21262d")
    d.rectangle([x0, y0 + TITLEBAR - 14, x1, y0 + TITLEBAR], fill="#21262d")
    for i, col in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        d.ellipse([x0 + 20 + i * 26, y0 + 15, x0 + 34 + i * 26, y0 + 29], fill=col)
    ttl = "Windows PowerShell — ln-synthetic-dataset-creation"
    d.text(((x0 + x1 - ui_small.getlength(ttl)) / 2, y0 + 8), ttl, font=ui_small, fill=C["dim"])

    # flatten styled lines into wrapped rows of (text, color, font) segments
    rows = []
    for ln in lines:
        segs = []
        for kind, text in ln:
            if kind == "prompt":
                segs.append((text, C["prompt"], mono_b))
            elif kind == "cont":
                segs.append((text, C["dim"], mono))
            elif kind == "cmd":
                segs.append((text, C["text"], mono_b))
            elif kind == "comment":
                segs.append((text, C["dim"], mono_i))
            else:
                segs.append((text, color_for(text), mono))
        row, used = [], 0
        for text, col, fnt in segs:
            while text:
                take = COLS - used
                row.append((text[:take], col, fnt))
                used += len(text[:take])
                text = text[take:]
                if used >= COLS and text:
                    rows.append(row)
                    row, used = [], 0
        rows.append(row)
    rows = rows[-ROWS:]
    y = y0 + TITLEBAR + PAD
    for r_i, row in enumerate(rows):
        x = x0 + PAD
        for text, col, fnt in row:
            d.text((x, y), text, font=fnt, fill=col)
            x += len(text) * CHAR_W
        if cursor and r_i == len(rows) - 1:
            d.rectangle([x + 2, y + 4, x + CHAR_W, y + LINE_H - 4], fill=C["text"])
        y += LINE_H

    if badge:
        a, b = badge
        icon = 34  # two drawn "fast-forward" triangles
        wdt = max(icon + badge_f.getlength(a), ui_small.getlength(b)) + 44
        bx1, by0 = x1 - 24, y0 + TITLEBAR + 16
        bx0 = bx1 - wdt
        d.rounded_rectangle([bx0, by0, bx1, by0 + 80], 10, fill="#2b2410", outline=C["accent"], width=2)
        for k in (0, 14):
            d.polygon([(bx0 + 20 + k, by0 + 13), (bx0 + 20 + k, by0 + 33), (bx0 + 33 + k, by0 + 23)], fill=C["accent"])
        d.text((bx0 + 22 + icon, by0 + 8), a, font=badge_f, fill=C["accent"])
        d.text((bx0 + 20, by0 + 42), b, font=ui_small, fill=C["text"])


def render_card(d, sc, shown):
    d.text(((W - card_title.getlength(sc["title"])) / 2, 260), sc["title"], font=card_title, fill=C["text"])
    d.text(((W - card_sub.getlength(sc["subtitle"])) / 2, 360), sc["subtitle"], font=card_sub, fill=C["accent"])
    is_cmd = sc["id"] == "outro"
    fnt = card_mono if is_cmd else card_item
    widest = max(fnt.getlength(b) for b in sc["bullets"]) + 50
    x = (W - widest) / 2
    for i, b in enumerate(sc["bullets"][:shown]):
        y = 470 + i * 70
        if is_cmd:
            d.text((x, y), ">", font=card_mono, fill=C["prompt"])
            d.text((x + 50, y), b, font=card_mono, fill=C["text"])
        else:
            d.ellipse([x + 8, y + 18, x + 22, y + 32], fill=C["accent"])
            d.text((x + 50, y), b, font=card_item, fill=C["text"])


def render(sc, idx, n, state, progress) -> Image.Image:
    img = Image.new("RGB", (W, H), C["bg"])
    d = ImageDraw.Draw(img)
    if state[0] == "card":
        d.rectangle([0, 0, W, 6], fill="#1f242c")
        d.rectangle([0, 0, int(W * progress), 6], fill=C["accent"])
        render_card(d, sc, state[1])
        draw_caption(d, state[2])
    else:
        draw_header(d, sc, idx, n, progress)
        render_term(d, state[1], state[3], state[4])
        draw_caption(d, state[2])
    return img


# ------------------------------------------------------------------ main
def main():
    cast = json.loads((BUILD / "cast.json").read_text(encoding="utf-8"))
    total = build_timeline(cast)
    print(f"total duration {total:.1f}s, terminal {COLS}x{ROWS}")
    if FRAMES.exists():
        shutil.rmtree(FRAMES)
    FRAMES.mkdir(parents=True)
    build_audio(cast, total, BUILD / "narration.wav")
    write_srt(cast, OUT_SRT)

    entries, prev_key, frame_no = [], None, 0
    for idx, sc in enumerate(cast):
        steps = int(round(sc["dur"] / GRID))
        for k in range(steps):
            t = k * GRID
            state = scene_state(sc, t)
            progress = round((sc["t0"] + t) / total * 200) / 200
            key = (idx, state, progress)
            if key == prev_key:
                entries[-1][1] += GRID
                continue
            frame_no += 1
            p = FRAMES / f"f{frame_no:05d}.png"
            render(sc, idx, len(cast), state, progress).save(p, compress_level=1)
            entries.append([p, GRID])
            prev_key = key
        print(f"  scene {idx + 1}/{len(cast)} {sc['id']}: {sc['dur']:.1f}s, frames so far {frame_no}")

    lst = BUILD / "frames.txt"
    with lst.open("w", encoding="utf-8") as f:
        for p, dur in entries:
            f.write(f"file '{p.as_posix()}'\nduration {dur:.3f}\n")
        f.write(f"file '{entries[-1][0].as_posix()}'\n")

    fade_out = max(total - 1.0, 0)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-stats",
        "-f", "concat", "-safe", "0", "-i", str(lst),
        "-i", str(BUILD / "narration.wav"),
        "-vf", f"fps=30,format=yuv420p,fade=t=in:st=0:d=0.6,fade=t=out:st={fade_out:.2f}:d=1",
        "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,afade=t=in:st=0:d=0.3,afade=t=out:st={fade_out:.2f}:d=1",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "160k", "-t", f"{total:.2f}", "-movflags", "+faststart",
        str(OUT_MP4)], check=True)
    print(f"wrote {OUT_MP4}\nwrote {OUT_SRT}")


if __name__ == "__main__":
    main()
