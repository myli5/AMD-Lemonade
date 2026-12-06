"""Render a recorded demo run into a narrated MP4 (Pillow frames + ffmpeg)."""
from __future__ import annotations

import re
import shutil
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (17, 19, 23)
CARD = (28, 31, 38)
BORDER = (50, 55, 66)
TEXT = (236, 238, 241)
MUTED = (146, 153, 166)
LEMON = (246, 214, 72)
GREEN = (92, 200, 124)
RED = (236, 106, 98)
ORANGE = (242, 162, 82)
BLUE = (112, 172, 250)
PURPLE = (182, 142, 242)

KIND_STYLE = {
    "load": ("LOAD", GREEN), "unload": ("UNLOAD", RED), "pressure": ("PRESSURE", RED),
    "idle": ("IDLE", ORANGE), "prefetch": ("PREFETCH", BLUE), "plan": ("PLAN", MUTED),
    "policy": ("POLICY", LEMON), "result": ("RESULT", TEXT), "warn": ("WARN", ORANGE),
    "external": ("SERVER", PURPLE),
}
MODEL_COLORS = [(246, 214, 72), (112, 172, 250), (92, 200, 124), (242, 162, 82), (236, 106, 98), (182, 142, 242)]
PAD_S = 0.9  # silence after each narration clip

_FONTS: dict = {}


def font(size: int, bold: bool = False, mono: bool = False):
    key = (size, bold, mono)
    if key not in _FONTS:
        name = "consola.ttf" if mono else ("segoeuib.ttf" if bold else "segoeui.ttf")
        try:
            _FONTS[key] = ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            _FONTS[key] = ImageFont.load_default()
    return _FONTS[key]


def wrap(text: str, fnt, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if fnt.getlength(trial) <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def short_name(name: str) -> str:
    return name.replace("-GGUF", "").replace("-gguf", "")


def render_frame(snap: dict, *, title: str, scene_no: int, scene_count: int, caption: str,
                 log: list[tuple[str, str]], model_order: list[str], scale_gb: float,
                 image: str | None = None) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # Header ---------------------------------------------------------------------
    d.ellipse((30, 24, 52, 46), fill=LEMON)
    d.ellipse((48, 28, 56, 36), fill=(120, 190, 90))
    d.text((66, 18), "Dynamic Model Loading & Unloading", font=font(26, bold=True), fill=TEXT)
    d.text((66 + font(26, bold=True).getlength("Dynamic Model Loading & Unloading") + 12, 26),
           "with Lemonade Server", font=font(18), fill=MUTED)
    tag = f"{scene_no}/{scene_count}  {title}"
    tw = font(17, bold=True).getlength(tag)
    d.rounded_rectangle((W - 40 - tw - 24, 22, W - 40, 52), radius=15, fill=(52, 46, 20))
    d.text((W - 40 - tw - 12, 25), tag, font=font(17, bold=True), fill=LEMON)

    colors = {m: MODEL_COLORS[i % len(MODEL_COLORS)] for i, m in enumerate(model_order)}
    rows = {r["name"]: r for r in snap["models"]}

    # Memory card --------------------------------------------------------------
    x0, y0, x1, y1 = 30, 72, 770, 222
    d.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=CARD, outline=BORDER)
    d.text((x0 + 20, y0 + 12), "MANAGED MEMORY", font=font(14, bold=True), fill=MUTED)
    used, budget = snap["used_gb"], snap["budget_gb"]
    d.text((x0 + 20, y0 + 32), f"{used:.2f} GB", font=font(30, bold=True), fill=RED if used > budget else TEXT)
    d.text((x0 + 22 + font(30, bold=True).getlength(f"{used:.2f} GB") + 8, y0 + 46),
           f"of {budget:.1f} GB budget in use", font=font(17), fill=MUTED)
    bx0, bx1, by0, by1 = x0 + 20, x1 - 20, y0 + 84, y0 + 110
    d.rounded_rectangle((bx0, by0, bx1, by1), radius=6, fill=(40, 44, 54))
    px_per_gb = (bx1 - bx0) / scale_gb
    cx = bx0
    for name in model_order + [n for n in rows if n not in model_order]:
        r = rows.get(name)
        if not r or not r["loaded"]:
            continue
        w = max(3, r["est_gb"] * px_per_gb)
        d.rectangle((cx, by0, min(cx + w, bx1), by1), fill=colors.get(name, MUTED))
        cx += w + 2
    if any(r["loaded"] and r["name"] not in model_order for r in rows.values()):
        d.rectangle((x1 - 238, y0 + 16, x1 - 228, y0 + 26), fill=MUTED)
        d.text((x1 - 222, y0 + 12), "loaded by other clients", font=font(13), fill=MUTED)
    bx = bx0 + min(budget, scale_gb) * px_per_gb
    d.line((bx, by0 - 8, bx, by1 + 8), fill=LEMON, width=3)
    label = f"budget {budget:.1f} GB"
    if bx < x0 + 400:  # would collide with the headline: put it inside the bar, right of the marker
        lw = font(13, bold=True).getlength(label)
        d.rounded_rectangle((bx + 6, by0 + 4, bx + 14 + lw, by1 - 4), radius=4, fill=(40, 44, 54))
        d.text((bx + 10, by0 + 5), label, font=font(13, bold=True), fill=LEMON)
    else:
        d.text((min(bx + 6, bx1 - 90), by0 - 24), label, font=font(13, bold=True), fill=LEMON)
    d.text((x0 + 20, y1 - 26),
           f"System RAM available: {snap['sys_avail_gb']:.1f} of {snap['sys_total_gb']:.1f} GB   "
           f"reserve {snap['reserve_gb']:.0f} GB   idle timeout: "
           + (f"{snap['idle_ttl_s']:.0f}s" if snap.get("idle_ttl_s") else "off"),
           font=font(14), fill=MUTED)

    # Model table ----------------------------------------------------------------
    x0, y0, x1, y1 = 30, 236, 770, 560
    d.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=CARD, outline=BORDER)
    cols = [("MODEL", x0 + 20), ("TYPE", x0 + 290), ("EST. GB", x0 + 395), ("STATUS", x0 + 480),
            ("DEMAND", x0 + 590), ("IDLE", x0 + 670)]
    for label, cx in cols:
        d.text((cx, y0 + 14), label, font=font(13, bold=True), fill=MUTED)
    ry = y0 + 44
    for name in model_order:
        r = rows.get(name)
        if not r:
            continue
        d.line((x0 + 14, ry - 6, x1 - 14, ry - 6), fill=BORDER)
        d.rectangle((x0 + 20, ry + 8, x0 + 30, ry + 18), fill=colors[name])
        d.text((x0 + 38, ry + 2), short_name(name), font=font(17, bold=r["loaded"]),
               fill=TEXT if r["loaded"] else MUTED)
        d.text((cols[1][1], ry + 3), r["type"], font=font(15), fill=MUTED)
        d.text((cols[2][1], ry + 2), f"{r['est_gb']:.2f}", font=font(16, mono=True), fill=TEXT)
        if r["loaded"]:
            d.rounded_rectangle((cols[3][1], ry + 2, cols[3][1] + 80, ry + 24), radius=11, fill=(30, 70, 44))
            d.text((cols[3][1] + 12, ry + 4), "LOADED", font=font(13, bold=True), fill=GREEN)
        else:
            d.text((cols[3][1] + 12, ry + 4), "-", font=font(15), fill=MUTED)
        if r["pinned"]:
            d.text((cols[3][1] + 86, ry + 6), "PIN", font=font(11, bold=True), fill=LEMON)
        elif r.get("external") and r["loaded"]:
            d.text((cols[3][1] + 86, ry + 6), "EXT", font=font(11, bold=True), fill=PURPLE)
        d.text((cols[4][1], ry + 2), f"{r['demand']:.1f}" if r["demand"] else "-", font=font(16, mono=True),
               fill=TEXT)
        idle = r["idle_s"]
        d.text((cols[5][1], ry + 2), f"{idle:.0f}s" if idle is not None else "-", font=font(16, mono=True),
               fill=TEXT)
        ry += 44

    # Event log ------------------------------------------------------------------
    x0, y0, x1, y1 = 790, 72, 1250, 560
    d.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=CARD, outline=BORDER)
    d.text((x0 + 20, y0 + 12), "MANAGER EVENT LOG", font=font(14, bold=True), fill=MUTED)
    has_image = bool(image and Path(image).exists())
    top = y0 + 178 if has_image else y0 + 40
    if has_image:
        thumb = Image.open(image).convert("RGB").resize((150, 150))
        img.paste(thumb, (x1 - 170, y0 + 14))
        d.rectangle((x1 - 171, y0 + 13, x1 - 20, y0 + 164), outline=LEMON, width=2)
    fnt = font(14)
    blocks = []
    for i, (kind, msg) in enumerate(log):
        label, color = KIND_STYLE.get(kind, (kind.upper(), MUTED))
        blocks.append((label, color, wrap(msg, fnt, x1 - x0 - 130), i == len(log) - 1))
    # fill from the bottom up with the newest entries
    avail_h = y1 - 14 - top
    chosen, h = [], 0
    for b in reversed(blocks):
        bh = len(b[2]) * 19 + 9
        if h + bh > avail_h:
            break
        chosen.append(b)
        h += bh
    chosen.reverse()
    ty = top
    for label, color, lines, newest in chosen:
        if newest:
            d.rounded_rectangle((x0 + 10, ty - 3, x1 - 10, ty + len(lines) * 19 + 3), radius=6, fill=(44, 48, 60))
        d.text((x0 + 20, ty + 1), label, font=font(12, bold=True), fill=color)
        for j, line in enumerate(lines):
            d.text((x0 + 108, ty + j * 19), line, font=fnt, fill=TEXT if newest else (196, 200, 208))
        ty += len(lines) * 19 + 9

    # Caption --------------------------------------------------------------------
    x0, y0, x1, y1 = 30, 578, 1250, 700
    d.rounded_rectangle((x0, y0, x1, y1), radius=12, fill=(24, 26, 31), outline=(92, 82, 36))
    lines = wrap(caption, font(21), x1 - x0 - 48)[:4]
    cy = y0 + (y1 - y0 - len(lines) * 27) // 2
    for line in lines:
        d.text((x0 + 24, cy), line, font=font(21), fill=TEXT)
        cy += 27
    return img


def caption_chunks(text: str, max_chars: int = 220) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def build_video(scenes: list[dict], out_dir: Path, model_order: list[str], scale_gb: float,
                out_name: str = "lemonade_dynamic_models_demo.mp4") -> Path:
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    entries: list[tuple[Path, float]] = []
    log: list[tuple[str, str]] = []
    image: str | None = None
    n = len(scenes)
    for si, sc in enumerate(scenes):
        dur = sc["duration"] + PAD_S
        # caption timing proportional to text length (over the spoken part)
        chunks = caption_chunks(sc["narration"])
        total = sum(len(c) for c in chunks)
        cap_times, t = [], 0.0
        for c in chunks:
            cap_times.append((t, c))
            t += sc["duration"] * len(c) / total
        steps = sc["steps"]
        start = min(2.5, dur * 0.25)
        span = max(dur * 0.92 - start, 0.5)
        step_times = [start + k * span / max(len(steps), 1) for k in range(len(steps))]
        points = sorted({0.0, *[t for t, _ in cap_times], *step_times})
        points = [p for p in points if p < dur]
        for pi, a in enumerate(points):
            b = points[pi + 1] if pi + 1 < len(points) else dur
            caption = [c for t, c in cap_times if t <= a + 1e-6][-1]
            visible = [st for st, tt in zip(steps, step_times) if tt <= a + 1e-6]
            snap = visible[-1]["snap"] if visible else sc["before"]
            scene_log = log + [(st["kind"], st["message"]) for st in visible]
            for st in visible:
                if st.get("image"):
                    image = st["image"]
            frame = render_frame(snap, title=sc["title"], scene_no=si + 1, scene_count=n, caption=caption,
                                 log=scene_log, model_order=model_order, scale_gb=scale_gb, image=image)
            path = frames_dir / f"s{si:02d}_{pi:03d}.png"
            frame.save(path)
            entries.append((path, b - a))
        log += [(st["kind"], st["message"]) for st in steps]

    # Concatenate narration with padding so audio lines up with each scene.
    audio_path = out_dir / "narration_full.wav"
    params, chunks_out = None, []
    for sc in scenes:
        with wave.open(str(sc["clip"])) as w:
            if params is None:
                params = w.getparams()
            data = w.readframes(w.getnframes())
            pad_frames = int((sc["duration"] + PAD_S) * params.framerate) - w.getnframes()
        chunks_out.append(data + b"\x00" * (max(pad_frames, 0) * params.sampwidth * params.nchannels))
    with wave.open(str(audio_path), "wb") as w:
        w.setparams(params)
        for c in chunks_out:
            w.writeframes(c)

    list_path = out_dir / "frames.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for path, dur in entries:
            f.write(f"file '{path.resolve().as_posix()}'\nduration {dur:.3f}\n")
        f.write(f"file '{entries[-1][0].resolve().as_posix()}'\n")

    out_path = out_dir / out_name
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_path),
           "-i", str(audio_path), "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "medium",
           "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path
