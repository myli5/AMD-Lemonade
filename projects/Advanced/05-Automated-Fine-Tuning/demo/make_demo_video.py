"""Render a narrated end-to-end demo video from a REAL pipeline run.

Inputs are the run's own artifacts (console log, state, training history, eval results), plus a live query
to the deployed model. Narration is synthesized by Kokoro through Lemonade Server (/v1/audio/speech),
frames are drawn with Pillow, and ffmpeg encodes the result.

    python demo/make_demo_video.py --run runs/demo --log runs/demo/console.log --out demo/ftpipe_demo.mp4
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ftpipe.config import load_config  # noqa: E402
from ftpipe.lemonade import LemonadeClient  # noqa: E402

# ------------------------------------------------------------------ look & feel
W, H, FPS = 1920, 1080, 24
BG = (13, 17, 23)
PANEL = (22, 27, 34)
PANEL_EDGE = (48, 54, 61)
FG = (230, 237, 243)
MUTED = (139, 148, 158)
ACCENT = (255, 199, 44)      # lemonade yellow
GREEN = (63, 185, 80)
RED = (248, 81, 73)
BLUE = (88, 166, 255)
PURPLE = (188, 140, 255)

FONT_DIR = Path("C:/Windows/Fonts")


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (FONT_DIR / name, Path(name)):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size)


F_TITLE = font("segoeuib.ttf", 84)
F_H1 = font("segoeuib.ttf", 46)
F_H2 = font("segoeuib.ttf", 34)
F_BODY = font("segoeui.ttf", 30)
F_SMALL = font("segoeui.ttf", 24)
F_SUB = font("segoeui.ttf", 34)
F_MONO = font("consola.ttf", 25)
F_MONO_B = font("consolab.ttf", 25)

STAGES = ["Prepare", "Train", "Export", "Deploy", "Evaluate"]


def ease(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


# ------------------------------------------------------------------ narration (Kokoro via Lemonade)
def tts(base_url: str, text: str, voice: str, cache_dir: Path) -> bytes:
    key = hashlib.sha256(f"{voice}|{text}".encode()).hexdigest()[:16]
    path = cache_dir / f"{key}.wav"
    if not path.exists():
        r = requests.post(f"{base_url}/v1/audio/speech", timeout=300, json={
            "model": "kokoro-v1", "input": text, "voice": voice, "response_format": "wav"})
        r.raise_for_status()
        raw = cache_dir / f"{key}.raw.wav"
        raw.write_bytes(r.content)
        # Kokoro emits 32-bit float WAV; normalize to 16-bit PCM mono 24 kHz for the wave module.
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", "24000",
                        "-c:a", "pcm_s16le", str(path)], check=True)
        raw.unlink()
    return path.read_bytes()


def wav_info(data: bytes) -> tuple[int, int, int, bytes]:
    with wave.open(io.BytesIO(data)) as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.readframes(w.getnframes())


# ------------------------------------------------------------------ drawing helpers
def wrap(text: str, fnt, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if fnt.getlength(trial) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def panel(d: ImageDraw.ImageDraw, box, radius=18, fill=PANEL, outline=PANEL_EDGE):
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)


def header(d: ImageDraw.ImageDraw, title: str, stage_idx: int | None):
    d.text((80, 48), title, font=F_H1, fill=FG)
    # stage pills
    x = W - 80
    for i in reversed(range(len(STAGES))):
        label = STAGES[i]
        tw = F_SMALL.getlength(label) + 36
        x0 = x - tw
        active = stage_idx is not None and i == stage_idx
        done = stage_idx is not None and i < stage_idx
        fill = ACCENT if active else ((40, 60, 45) if done else PANEL)
        col = BG if active else (GREEN if done else MUTED)
        d.rounded_rectangle((x0, 56, x, 98), radius=21, fill=fill, outline=PANEL_EDGE)
        d.text((x0 + 18, 61), label, font=F_SMALL, fill=col)
        x = x0 - 10
    d.line((80, 130, W - 80, 130), fill=PANEL_EDGE, width=2)


def subtitles(img: Image.Image, sentences: list[tuple[float, float, str]], t: float):
    current = next((s for s0, s1, s in sentences if s0 <= t < s1), None)
    if not current:
        return
    lines = wrap(current, F_SUB, W - 360)
    lh = 46
    h = lh * len(lines) + 30
    overlay = Image.new("RGBA", (W, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle((160, 0, W - 160, h), radius=16, fill=(0, 0, 0, 175))
    for i, line in enumerate(lines):
        tw = F_SUB.getlength(line)
        od.text(((W - tw) / 2, 12 + i * lh), line, font=F_SUB, fill=(255, 255, 255, 255))
    img.paste(overlay, (0, H - h - 36), overlay)


@dataclass
class TermLine:
    text: str
    kind: str = "out"            # cmd | out
    color: tuple = FG


def colorize(line: str) -> tuple:
    if "FAILED" in line or "ERROR" in line:
        return RED
    if "WARNING" in line:
        return ACCENT
    if "PASSED" in line or "done in" in line or "OK" in line:
        return GREEN
    if line.startswith("{"):
        return PURPLE
    return FG


def terminal(img: Image.Image, box, lines: list[TermLine], progress: float, title="PowerShell"):
    """Typing animation: commands type char-by-char, output lines appear one at a time."""
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    panel(d, box, radius=14, fill=(10, 12, 16))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse((x0 + 20 + i * 28, y0 + 16, x0 + 36 + i * 28, y0 + 32), fill=c)
    d.text((x0 + 120, y0 + 10), title, font=F_SMALL, fill=MUTED)
    weights = [max(len(l.text) / 18, 1.5) if l.kind == "cmd" else 1.0 for l in lines]
    total = sum(weights) or 1
    budget = progress * total
    shown: list[tuple[str, tuple, bool]] = []
    for line, w in zip(lines, weights):
        if budget <= 0:
            break
        frac = min(1.0, budget / w)
        budget -= w
        if line.kind == "cmd":
            n = int(len(line.text) * frac)
            shown.append(("PS> " + line.text[:n], ACCENT, frac < 1))
        else:
            shown.append((line.text, line.color, False))
    lh = 33
    max_chars = int((x1 - x0 - 48) / F_MONO.getlength("M"))
    rows = []
    for text, col, cursor in shown:
        chunks = [text[i:i + max_chars] for i in range(0, max(len(text), 1), max_chars)] or [""]
        for j, ch in enumerate(chunks):
            rows.append((ch, col, cursor and j == len(chunks) - 1))
    capacity = int((y1 - y0 - 70) / lh)
    rows = rows[-capacity:]
    for i, (text, col, cursor) in enumerate(rows):
        y = y0 + 54 + i * lh
        d.text((x0 + 24, y), text, font=F_MONO_B if text.startswith("PS>") else F_MONO, fill=col)
        if cursor:
            cx = x0 + 24 + F_MONO.getlength(text)
            d.rectangle((cx + 2, y + 4, cx + 14, y + 28), fill=ACCENT)


def line_chart(img, box, series: list[tuple[str, list[tuple[float, float]], tuple]], progress: float,
               title: str, x_label: str):
    d = ImageDraw.Draw(img)
    panel(d, box)
    x0, y0, x1, y1 = box
    d.text((x0 + 30, y0 + 20), title, font=F_H2, fill=FG)
    px0, py0, px1, py1 = x0 + 100, y0 + 90, x1 - 40, y1 - 70
    pts = [p for _, s, _ in series for p in s]
    if not pts:
        return
    xmax = max(p[0] for p in pts)
    ymax = max(p[1] for p in pts) * 1.1
    for k in range(5):
        yv = ymax * k / 4
        yy = py1 - (py1 - py0) * k / 4
        d.line((px0, yy, px1, yy), fill=(35, 40, 48), width=1)
        d.text((x0 + 30, yy - 14), f"{yv:.2f}", font=F_SMALL, fill=MUTED)
    d.text(((px0 + px1) / 2 - 30, py1 + 20), x_label, font=F_SMALL, fill=MUTED)
    cutoff = xmax * ease(progress)
    lx = px1 - 330
    for i, (name, s, col) in enumerate(series):
        xy = [(px0 + (px1 - px0) * x / xmax, py1 - (py1 - py0) * y / ymax) for x, y in s if x <= cutoff]
        if len(xy) >= 2:
            d.line(xy, fill=col, width=5, joint="curve")
        for p in xy[-1:]:
            d.ellipse((p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8), fill=col)
        d.rectangle((lx, y0 + 32 + i * 38, lx + 26, y0 + 44 + i * 38), fill=col)
        d.text((lx + 40, y0 + 22 + i * 38), name, font=F_SMALL, fill=FG)


def bar_chart(img, box, groups: list[str], series: list[tuple[str, list[float], tuple]], progress: float,
              title: str):
    d = ImageDraw.Draw(img)
    panel(d, box)
    x0, y0, x1, y1 = box
    d.text((x0 + 30, y0 + 20), title, font=F_H2, fill=FG)
    px0, py0, px1, py1 = x0 + 60, y0 + 110, x1 - 40, y1 - 70
    gw = (px1 - px0) / len(groups)
    bw = gw * 0.32
    for i, (name, _, col) in enumerate(series):
        d.rectangle((x1 - 380, y0 + 32 + i * 38, x1 - 354, y0 + 44 + i * 38), fill=col)
        d.text((x1 - 340, y0 + 22 + i * 38), name, font=F_SMALL, fill=FG)
    d.line((px0, py1, px1, py1), fill=PANEL_EDGE, width=2)
    for gi, g in enumerate(groups):
        gx = px0 + gi * gw + gw * 0.18
        for si, (_, vals, col) in enumerate(series):
            v = vals[gi] * ease(clamp01(progress * 1.3 - si * 0.25))
            bx = gx + si * (bw + 12)
            top = py1 - (py1 - py0) * v
            d.rectangle((bx, top, bx + bw, py1), fill=col)
            label = f"{v:.2f}"
            d.text((bx + bw / 2 - F_SMALL.getlength(label) / 2, top - 34), label, font=F_SMALL, fill=FG)
        d.text((px0 + gi * gw + gw / 2 - F_BODY.getlength(g) / 2, py1 + 16), g, font=F_BODY, fill=MUTED)


# ------------------------------------------------------------------ gather real run data
def short(line: str, run_dir: Path) -> str:
    line = line.replace(str(ROOT) + "\\", "").replace(str(ROOT), ".")
    line = re.sub(r"[A-Z]:\\Users\\[^\\]+\\\.cache\\huggingface\\hub\\[^ ]+", "<hf-cache>", line)
    line = line.replace(str(run_dir.resolve()), str(run_dir))
    return line


def stage_lines(log: list[str], stage: str, run_dir: Path, keep=None) -> list[TermLine]:
    out, inside = [], False
    for raw in log:
        if f"== {stage}: starting" in raw:
            inside = True
        if inside:
            if keep is None or keep(raw):
                txt = short(raw.rstrip(), run_dir)
                out.append(TermLine(txt, "out", colorize(txt)))
        if inside and (f"== {stage}: done" in raw or f"== {stage}: FAILED" in raw):
            break
    return out


def gather(run_dir: Path, log_path: Path, cfg) -> dict:
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))["stages"]
    noise = ("RemoteException", "warnings.warn", "Warning:", "UserWarning", "FutureWarning", "ERROR:ftpipe:",
             "To support symlinks", "At line:", "CategoryInfo", "FullyQualifiedErrorId", "+ ")
    log = [l for l in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
           if l.strip() and not any(n in l for n in noise)]
    stats = json.loads((run_dir / "data" / "stats.json").read_text(encoding="utf-8"))
    hist = json.loads((run_dir / "train_log_history.json").read_text(encoding="utf-8"))
    results = json.loads((run_dir / "eval" / "results.json").read_text(encoding="utf-8"))
    preds = [json.loads(l) for l in (run_dir / "eval" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    tm = json.loads((run_dir / "adapter" / "train_metrics.json").read_text(encoding="utf-8"))

    def stage_secs(stage):
        for l in log:
            m = re.search(rf"== {stage}: done in ([\d.]+)s", l)
            if m:
                return float(m.group(1))
        return None

    trainable = next((re.search(r"LoRA trainable params: ([\d,]+) / ([\d,]+) \(([\d.]+)%\)", l) for l in log
                      if "LoRA trainable params" in l), None)
    gguf = Path(state["export"]["outputs"]["gguf_path"])
    runtime = next((re.search(r"'train_runtime': '([\d.]+)'", l) for l in log if "'train_runtime'" in l), None)
    return {
        "state": state, "log": log, "stats": stats, "results": results, "preds": preds, "train_metrics": tm,
        "train_loss": [(h["step"], h["loss"]) for h in hist if "loss" in h and "eval_loss" not in h],
        "eval_loss": [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h],
        "secs": {s: stage_secs(s) for s in STAGES_LC},
        "trainable_pct": float(trainable.group(3)) if trainable else None,
        "trainable": trainable.group(1) if trainable else None,
        "train_runtime": float(runtime.group(1)) if runtime else None,
        "gguf_name": gguf.name,
        "gguf_gb": gguf.stat().st_size / 1e9 if gguf.exists() else None,
    }


STAGES_LC = [s.lower() for s in STAGES]


def live_query(cfg, model_id: str, question: str) -> dict | None:
    client = LemonadeClient(cfg.lemonade.base_url, cfg.lemonade.api_key)
    if not client.has_model(model_id):
        return None
    msgs = [{"role": "system", "content": cfg.data.system_prompt}, {"role": "user", "content": question}]
    client.chat(model_id, msgs, max_tokens=32, **cfg.lemonade.chat_extra())  # warm-up (loads the model)
    out = client.chat(model_id, msgs, max_tokens=32, temperature=0, **cfg.lemonade.chat_extra())
    return {"question": question, "answer": out["text"].strip(), "latency_ms": round(out["latency_s"] * 1000)}


def env_check_lines(cfg) -> list[TermLine]:
    proc = subprocess.run([sys.executable, "-m", "ftpipe", "check", "-c", "configs/unit_converter.yaml"],
                          cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [TermLine("ftpipe check -c configs/unit_converter.yaml", "cmd")]
    for l in proc.stdout.splitlines():
        l = l.replace("[ok]  ", "[ok]").strip()
        lines.append(TermLine(l, "out", GREEN if l.startswith("[ok]") else ACCENT))
    return lines


# ------------------------------------------------------------------ scenes
@dataclass
class Scene:
    narration: str
    render: callable
    stage: int | None = None
    title: str = ""
    sentences: list = field(default_factory=list)
    dur: float = 0.0


def pct(x: float) -> str:
    v = x * 100
    return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"


def build_scenes(cfg, run_dir: Path, data: dict, live: dict | None, check_lines: list[TermLine]) -> list[Scene]:
    R = data["results"]
    ft, base = R["finetuned"], R.get("baseline")
    gate = R["gate"]
    stats = data["stats"]
    secs = data["secs"]
    model_short = cfg.model.base.split("/")[-1]
    ev = data["eval_loss"]

    # ---- 1. title
    def r_title(img, d, t, dur):
        a = ease(t / 1.2)
        d.text((160, 330), "Automated LLM Fine-Tuning", font=F_TITLE, fill=FG)
        d.text((160, 430), "with Lemonade Server", font=F_TITLE, fill=ACCENT)
        d.text((164, 560), "dataset  ›  LoRA training  ›  GGUF export  ›  Lemonade deploy  ›  evaluation gate",
               font=F_BODY, fill=MUTED)
        d.text((164, 620), f"Real run on AMD Radeon 8060S (ROCm)  ·  base model {model_short}", font=F_BODY, fill=MUTED)
        d.rectangle((160, 300, 160 + int(900 * a), 306), fill=ACCENT)

    # ---- 2. architecture
    stage_desc = [
        ("Prepare", "clean · dedupe · split", "data/*.jsonl"),
        ("Train", "LoRA · PEFT · ROCm bf16", "adapter/"),
        ("Export", "merge · llama.cpp", ".gguf"),
        ("Deploy", "register · load · smoke", "user.* model"),
        ("Evaluate", "vs. base · gate", "report.md"),
    ]

    def r_arch(img, d, t, dur):
        n = len(stage_desc)
        bw, gap, y = 300, 60, 380
        x0 = (W - (n * bw + (n - 1) * gap)) / 2
        active = min(n - 1, int(clamp01((t - 2.0) / (dur * 0.62)) * n)) if t > 2.0 else -1
        for i, (name, sub, art) in enumerate(stage_desc):
            x = x0 + i * (bw + gap)
            on = i <= active
            panel(d, (x, y, x + bw, y + 220), fill=(38, 34, 18) if i == active else PANEL,
                  outline=ACCENT if on else PANEL_EDGE)
            d.text((x + 28, y + 30), f"{i + 1}", font=F_H2, fill=ACCENT if on else MUTED)
            d.text((x + 70, y + 30), name, font=F_H2, fill=FG if on else MUTED)
            d.text((x + 28, y + 100), sub, font=F_SMALL, fill=FG if on else MUTED)
            d.text((x + 28, y + 150), art, font=F_MONO, fill=BLUE if on else MUTED)
            if i < n - 1:
                ax = x + bw + 8
                d.line((ax, y + 110, ax + gap - 16, y + 110), fill=ACCENT if i < active else PANEL_EDGE, width=4)
                d.polygon([(ax + gap - 16, y + 100), (ax + gap - 4, y + 110), (ax + gap - 16, y + 120)],
                          fill=ACCENT if i < active else PANEL_EDGE)
        d.text((x0, y + 290), "runs/<run>/state.json records every stage  →  re-running resumes where it stopped",
               font=F_BODY, fill=MUTED)
        d.text((x0, y + 340), "exit code  0 = gate passed   ·   2 = gate failed   ·   1 = stage error",
               font=F_BODY, fill=MUTED)

    # ---- 3. environment
    def r_env(img, d, t, dur):
        terminal(img, (80, 170, W - 80, 760), check_lines, clamp01(t / (dur * 0.6)))

    # ---- 4. data
    sample = json.loads((run_dir / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    data_lines = [TermLine("python scripts/make_sample_data.py", "cmd"),
                  TermLine("wrote 800 examples to data\\sample\\unit_conversions.jsonl", "out", GREEN),
                  TermLine("ftpipe run -c configs/unit_converter.yaml -s run_name=demo "
                           f"-s model.base={cfg.model.base}", "cmd")]
    data_lines += stage_lines(data["log"], "prepare", run_dir)

    def r_data(img, d, t, dur):
        terminal(img, (80, 170, 1180, 900), data_lines, clamp01(t / (dur * 0.55)))
        a = clamp01((t - dur * 0.45) / 1.0)
        if a > 0:
            panel(d, (1220, 170, W - 80, 900))
            d.text((1250, 195), "One training example", font=F_H2, fill=FG)
            y = 260
            for m in sample["messages"]:
                col = {"system": MUTED, "user": BLUE, "assistant": GREEN}[m["role"]]
                d.text((1250, y), m["role"], font=F_MONO_B, fill=col)
                y += 36
                for ln in wrap(m["content"], F_BODY, 560):
                    d.text((1250, y), ln, font=F_BODY, fill=FG)
                    y += 40
                y += 20
            d.text((1250, y + 10), f"kept {stats['kept']} / {stats['raw']}", font=F_H2, fill=ACCENT)
            d.text((1250, y + 60), f"train {stats['train']} · val {stats['val']} · test {stats['test']}",
                   font=F_BODY, fill=FG)

    # ---- 5. train
    train_lines = stage_lines(data["log"], "train", run_dir,
                              keep=lambda l: "|" in l or l.startswith("{"))

    def r_train(img, d, t, dur):
        terminal(img, (80, 170, W - 80, 560), train_lines, clamp01(t / (dur * 0.7)), title="training log")
        line_chart(img, (80, 590, W - 80, 1010 - 60),
                   [("train loss", data["train_loss"], BLUE), ("validation loss", ev, ACCENT)],
                   clamp01((t - 1.5) / (dur * 0.65)), "Loss", "step")

    # ---- 6. export
    export_lines = stage_lines(data["log"], "export", run_dir,
                               keep=lambda l: "| INFO" in l or "| ERROR" in l)

    def r_export(img, d, t, dur):
        terminal(img, (80, 170, W - 80, 900), export_lines, clamp01(t / (dur * 0.75)), title="export")

    # ---- 7. deploy
    deploy_lines = stage_lines(data["log"], "deploy", run_dir)

    def r_deploy(img, d, t, dur):
        terminal(img, (80, 170, W - 80, 640), deploy_lines, clamp01(t / (dur * 0.6)), title="deploy")
        a = clamp01((t - dur * 0.5) / 1.0)
        if a > 0:
            panel(d, (80, 670, W - 80, 900))
            d.text((110, 690), "POST /v1/models/register", font=F_MONO_B, fill=ACCENT)
            body = (f'{{"model_name": "{cfg.lemonade.model_name}", "recipe": "llamacpp", '
                    f'"source": "local_path", "checkpoint": "...\\\\{data["gguf_name"]}"}}')
            for i, ln in enumerate(wrap(body, F_MONO, W - 260)):
                d.text((110, 740 + i * 34), ln, font=F_MONO, fill=FG)
            d.text((110, 840), "no upload, no copy: Lemonade serves the file straight from the run folder",
                   font=F_SMALL, fill=MUTED)

    # ---- 8. evaluate
    sample_preds = [p for p in data["preds"] if p["model"] == ft["model"]][:5]

    def r_eval(img, d, t, dur):
        series = [("fine-tuned", [ft["exact_match"], ft["token_f1"], ft["rouge_l"]], ACCENT)]
        if base:
            series.insert(0, ("base model", [base["exact_match"], base["token_f1"], base["rouge_l"]], MUTED))
        bar_chart(img, (80, 170, 1000, 760), ["exact match", "token F1", "ROUGE-L"], series,
                  clamp01((t - 0.5) / (dur * 0.35)), f"{ft['n']} held-out test questions")
        panel(d, (1040, 170, W - 80, 760))
        d.text((1070, 195), "Fine-tuned answers", font=F_H2, fill=FG)
        a = clamp01((t - dur * 0.3) / (dur * 0.3))
        for i, p in enumerate(sample_preds[: int(a * len(sample_preds) + 0.999)]):
            y = 260 + i * 96
            d.text((1070, y), p["prompt"][:46], font=F_SMALL, fill=MUTED)
            ok = p["exact_match"] == 1.0
            d.text((1070, y + 34), p["prediction"][:30], font=F_MONO_B, fill=GREEN if ok else RED)
            d.text((1500, y + 34), f"ref {p['reference']}", font=F_MONO, fill=MUTED)
        g = clamp01((t - dur * 0.62) / 0.8)
        if g > 0:
            col = GREEN if gate["passed"] else RED
            panel(d, (80, 790, W - 80, 930), fill=(18, 40, 24) if gate["passed"] else (48, 18, 18), outline=col)
            msg = (f"GATE PASSED  ·  exact match {pct(ft['exact_match'])}%  ≥  {pct(cfg.evaluate.min_score)}%"
                   if gate["passed"] else
                   f"GATE FAILED  ·  {'; '.join(gate['reasons'])}  →  rolled back")
            d.text((120, 830), msg, font=F_H1, fill=col)

    # ---- 9. live query / rollback
    def r_live(img, d, t, dur):
        if live:
            lines = [TermLine(f'curl {cfg.lemonade.base_url}/v1/chat/completions -d '
                              f'\'{{"model": "{cfg.lemonade.model_name}", "messages": [{{"role": "user", '
                              f'"content": "{live["question"]}"}}]}}\'', "cmd"),
                     TermLine(f'"content": "{live["answer"]}"', "out", GREEN),
                     TermLine(f"latency: {live['latency_ms']} ms", "out", MUTED)]
            terminal(img, (80, 170, W - 80, 600), lines, clamp01(t / (dur * 0.5)), title="any OpenAI-compatible client")
            if t > dur * 0.5:
                d.text((80, 660), live["answer"], font=F_TITLE, fill=ACCENT)
                d.text((84, 770), f"“{live['question']}”  ·  served by Lemonade from a model trained minutes ago",
                       font=F_BODY, fill=MUTED)
        else:
            d.text((80, 200), "Model rolled back", font=F_TITLE, fill=RED)
            d.text((84, 320), "The gate failed, so the pipeline removed it from Lemonade automatically.",
                   font=F_BODY, fill=FG)
            panel(d, (80, 400, W - 80, 880))
            d.text((110, 420), "Close, but not exact to 2 decimals:", font=F_H2, fill=FG)
            near = [p for p in data["preds"] if p["model"] == ft["model"] and p["exact_match"] < 1][:6]
            for i, p in enumerate(near[: int(clamp01(t / (dur * 0.5)) * len(near) + 0.999)]):
                y = 480 + i * 62
                d.text((110, y), p["prompt"][:52], font=F_BODY, fill=MUTED)
                d.text((1000, y), p["prediction"][:24], font=F_MONO_B, fill=ACCENT)
                d.text((1400, y), f"ref {p['reference']}", font=F_MONO, fill=MUTED)

    # ---- 10. outro
    total_secs = sum(v for v in secs.values() if v)

    def r_outro(img, d, t, dur):
        d.text((160, 280), "One command. Raw data → tested local model.", font=F_H1, fill=FG)
        terminal(img, (160, 380, W - 160, 560),
                 [TermLine("ftpipe run -c configs/your_task.yaml", "cmd")], clamp01(t / 2.5))
        rows = [f"{s.capitalize():<10} {secs[s]:>7.1f} s" for s in STAGES_LC if secs.get(s) is not None]
        for i, r in enumerate(rows):
            d.text((160, 610 + i * 40), r, font=F_MONO, fill=MUTED)
        d.text((700, 610), f"end-to-end: {total_secs / 60:.1f} minutes", font=F_H2, fill=ACCENT)
        d.text((700, 670), "includes model download, two GGUF conversions and evaluation", font=F_BODY, fill=MUTED)
        d.text((700, 720), "configs/  ·  src/ftpipe/  ·  tests/  ·  demo/", font=F_BODY, fill=MUTED)

    # ---------------- narration (numbers come from the run)
    s_dup = stats["rejected"].get("duplicate", 0)
    first_ev, last_ev = (ev[0][1], ev[-1][1]) if ev else (None, None)
    gate_sentence = (f"That clears the {pct(cfg.evaluate.min_score)} percent gate, so the model stays live."
                     if gate["passed"] else
                     f"That is below the {pct(cfg.evaluate.min_score)} percent gate, so the pipeline "
                     "removes the model from Lemonade automatically.")
    base_sentence = (f"The untuned base model scores {pct(base['exact_match'])} percent exact match. "
                     if base else "")
    live_text = (f"The model is now an ordinary Lemonade model, so any OpenAI compatible client can call it. "
                 f"Asked: {live['question']} It answers {live['answer']}, in {live['latency_ms']} milliseconds."
                 if live else
                 "The answers are close, but most miss the second decimal place, so the gate did its job and "
                 "nothing below the bar is left behind. Adjust the data, the base model, or the metric, "
                 "and run the same command again.")
    return [
        Scene("This is an end to end demo of an automated fine tuning pipeline for local language models. "
              "With one command, it prepares a dataset, trains a LoRA adapter on an AMD Radeon GPU, converts the "
              "model to GGUF, deploys it to Lemonade Server, and keeps it only if it passes an evaluation gate.",
              r_title, None, ""),
        Scene("The pipeline has five stages. Prepare cleans and splits the data. Train fine tunes a LoRA adapter "
              "with Hugging Face PEFT. Export merges the adapter and converts the model with llama dot c p p. "
              "Deploy registers the model with Lemonade. And evaluate compares it with the untuned base model "
              "before deciding whether it stays live. Every stage saves its state, so a failed run resumes "
              "where it stopped.", r_arch, None, "Pipeline"),
        Scene("Here is the machine: a Ryzen AI Max with Radeon 8060S graphics, running PyTorch on ROCm, with "
              "Lemonade Server on port 13305. The check command confirms that the GPU and the server are ready.",
              r_env, None, "Environment"),
        Scene(f"For this demo, we teach a model to convert units and answer with only the value and the unit. "
              f"A generator writes {stats['raw']} examples. The prepare stage adds a system prompt, removes "
              f"{s_dup} duplicates, and splits the rest into {stats['train']} training, {stats['val']} validation, "
              f"and {stats['test']} test examples.", r_data, 0, "Prepare the dataset"),
        Scene(f"Now training. The base model is {model_short.replace('-', ' ').replace('.', ' point ')}. "
              f"LoRA trains about {data['trainable_pct']:.1f} percent of the weights, and the loss counts only "
              f"the assistant's answers. On the Radeon GPU in b f 16, {data['train_metrics']['steps']} steps take "
              f"{data['train_runtime'] or secs['train']:.0f} seconds. "
              f"Validation loss falls from {first_ev:.2f} to {last_ev:.2f}.",
              r_train, 1, "LoRA training on the GPU"),
        Scene(f"Export merges the adapter into the base model. Then llama dot c p p converts it to an eight bit "
              f"GGUF file of {data['gguf_gb']:.1f} gigabytes. The base model is converted the same way, "
              "so the comparison is fair.", r_export, 2, "Merge and convert to GGUF"),
        Scene("Deploy registers both files with Lemonade straight from disk, using the local path source. It "
              "loads the fine tuned model and sends a smoke test to make sure it answers.",
              r_deploy, 3, "Deploy to Lemonade"),
        Scene(f"Evaluation sends all {ft['n']} test questions through Lemonade's OpenAI compatible API. "
              f"{base_sentence}The fine tuned model scores {pct(ft['exact_match'])} percent. {gate_sentence}",
              r_eval, 4, "Evaluate and gate"),
        Scene(live_text, r_live, None, "Use it" if live else "Rollback"),
        Scene(f"That is the whole loop, from raw data to a tested model on a local AMD machine, in about "
              f"{total_secs / 60:.0f} minutes. Point the config at your own dataset, choose a base model, "
              "and run it again.", r_outro, None, "Done"),
    ]


# ------------------------------------------------------------------ assembly
def sentence_times(text: str, start: float, length: float) -> list[tuple[float, float, str]]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    total = sum(len(p) for p in parts) or 1
    out, t = [], start
    for p in parts:
        d = length * len(p) / total
        out.append((t, t + d, p))
        t += d
    return out


def subtitle_text(s: str) -> str:
    return (s.replace("llama dot c p p", "llama.cpp").replace("b f 16", "bf16")
            .replace(" point ", ".").replace("fine tuned", "fine-tuned").replace("fine tunes", "fine-tunes")
            .replace("fine tuning", "fine-tuning").replace("end to end", "end-to-end")
            .replace("OpenAI compatible", "OpenAI-compatible"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/unit_converter.yaml")
    ap.add_argument("--run", default="runs/demo")
    ap.add_argument("--log", default=None, help="console log of the run (default: <run>/console.log)")
    ap.add_argument("--out", default="demo/ftpipe_demo.mp4")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--question", default="Convert 42 kilometers to miles.")
    ap.add_argument("-s", "--set", dest="overrides", action="append", default=[])
    args = ap.parse_args()

    run_dir = Path(args.run)
    cfg = load_config(ROOT / args.config, args.overrides)
    data = gather(run_dir, Path(args.log) if args.log else run_dir / "console.log", cfg)
    live = live_query(cfg, cfg.lemonade.model_name, args.question) if data["results"]["gate"]["passed"] else None
    print("live query:", live)
    scenes = build_scenes(cfg, run_dir, data, live, env_check_lines(cfg))

    cache = ROOT / "demo" / ".tts_cache"
    cache.mkdir(parents=True, exist_ok=True)
    lead, tail = 0.5, 0.9
    audio_chunks, params = [], None
    for i, sc in enumerate(scenes):
        rate, ch, sw, frames = wav_info(tts(cfg.lemonade.base_url, sc.narration, args.voice, cache))
        params = params or (rate, ch, sw)
        if (rate, ch, sw) != params:
            raise RuntimeError("TTS returned inconsistent audio formats")
        length = len(frames) / (rate * ch * sw)
        sc.dur = lead + length + tail
        sc.sentences = sentence_times(subtitle_text(sc.narration), lead, length)
        silence = lambda secs: b"\x00" * (int(secs * rate) * ch * sw)
        audio_chunks += [silence(lead), frames, silence(tail)]
        print(f"scene {i + 1}: {sc.dur:5.1f}s  {sc.title}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out.with_suffix(".narration.wav")
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(params[1]); w.setsampwidth(params[2]); w.setframerate(params[0])
        w.writeframes(b"".join(audio_chunks))

    total = sum(s.dur for s in scenes)
    print(f"rendering {total:.0f}s at {FPS} fps -> {out}")
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    t0 = time.time()
    for si, sc in enumerate(scenes):
        nframes = int(round(sc.dur * FPS))
        for f in range(nframes):
            t = f / FPS
            img = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(img)
            if sc.title:
                header(d, sc.title, sc.stage)
            sc.render(img, d, t, sc.dur)
            # fade in/out between scenes
            fade = min(1.0, t / 0.35, (sc.dur - t) / 0.35)
            if fade < 1.0:
                img = Image.blend(Image.new("RGB", (W, H), BG), img, max(0.0, fade))
            subtitles(img, sc.sentences, t)
            ff.stdin.write(img.tobytes())
        print(f"  scene {si + 1}/{len(scenes)} rendered ({time.time() - t0:.0f}s elapsed)")
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"done: {out} ({out.stat().st_size / 1e6:.1f} MB, {total:.0f}s)")


if __name__ == "__main__":
    main()
