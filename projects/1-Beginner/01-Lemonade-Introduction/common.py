"""Shared theme, narration engine and drawing helpers for the
"Module 1: Introduction to AMD Lemonade Server" Manim course.

Every lesson scene subclasses NarratedScene and wraps animations in

    with self.voiceover("Narration text...") as t:
        self.play(...)

The narration is synthesized with edge-tts (neural voice, cached in
media/voice), falling back to the offline Windows SAPI voice.  The block
waits until the narration has finished, so picture and voice stay in sync.
Captions for every block are collected and written to media/subtitles.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from manim import *  # noqa: F401,F403

# --------------------------------------------------------------------------
# Paths / settings
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
VOICE_DIR = MEDIA / "voice"
SUB_DIR = MEDIA / "subtitles"
CUE_DIR = MEDIA / "audio_cues"
I18N_DIR = ROOT / "i18n"

# Course language: en (default), es, fr. Set COURSE_LANG before importing.
LANG = os.environ.get("COURSE_LANG", "en").lower()
LANG_VOICES = {"en": "en-US-AndrewNeural", "es": "es-MX-JorgeNeural", "fr": "fr-FR-YvesNeural"}
LANG_SUFFIX = "" if LANG == "en" else f"_{LANG.upper()}"
VOICE = os.environ.get("COURSE_VOICE", LANG_VOICES.get(LANG, LANG_VOICES["en"]))
RATE = os.environ.get("COURSE_RATE", "+0%")
# COURSE_EXTRACT=1: dry run that records every translatable string (no TTS).
EXTRACT = os.environ.get("COURSE_EXTRACT") == "1"

MODULE_NO = 1
MODULE_TITLE = "Introduction to AMD Lemonade Server"
LESSONS = [
    "Introduction to AMD Lemonade Server",
    "Local vs. Cloud-Based Inference",
    "Lemonade Architecture and Components",
    "The Lemonade Server REST API",
    "Supported AMD Hardware Platforms",
    "AMD Ryzen AI Architecture",
    "CPU, Integrated GPU, and NPU Roles",
    "Operating Systems and Software Requirements",
    "Installation and Configuration",
]

# --------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------
BG = "#0E1120"
PANEL = "#181D33"
CODE_BG = "#0A0D18"
LEMON = "#FFD43B"
TEAL = "#2EC4B6"
CORAL = "#FF6B6B"
VIOLET = "#A77BF3"
SKY = "#4CC9F0"
GREEN_ = "#7BD389"
ORANGE_ = "#FF9F43"
WHITE_ = "#F2F4FA"
GREY_L = "#B9C0D8"
GREY_ = "#7D86A6"
CPU_C = SKY
GPU_C = CORAL
NPU_C = VIOLET
FONT = "Segoe UI"
MONO = "Consolas"

# --------------------------------------------------------------------------
# Narration (TTS)
# --------------------------------------------------------------------------
# Spoken-form replacements: captions keep the written form, the voice
# gets something it can pronounce.
PRONOUNCE = [
    (r"Qwen3-0\.6B-GGUF", "Qwen 3, zero point six B, G G U F"),
    (r"Llama-3\.1-8B-Instruct-Hybrid", "Llama 3 point 1, 8 B Instruct Hybrid"),
    (r"lemonade\.msi", "lemonade dot M S I"),
    (r"stable-diffusion\.cpp", "stable diffusion dot C P P"),
    (r"\bsd\.cpp\b", "stable diffusion dot C P P"),
    (r"llama\.cpp", "llama dot C P P"),
    (r"whisper\.cpp", "whisper dot C P P"),
    (r"config\.json", "config dot JSON"),
    (r"lemonade-server\.ai", "lemonade server dot A I"),
    (r"localhost:13305", "localhost, port one three three zero five"),
    (r"\b13305\b", "one three three zero five"),
    (r"/api/v1", "slash A P I slash V 1"),
    (r"\blemond\b", "lemon-D"),
    (r"\bGGUF\b", "G G U F"),
    (r"\bROCm\b", "rock-M"),
    (r"\bXDNA\b", "X D N A"),
    (r"\bRDNA\b", "R D N A"),
    (r"\bTOPS\b", "tops"),
    (r"\bFastFlowLM\b", "Fast Flow L M"),
    (r"\bFLM\b", "F L M"),
    (r"\biGPU\b", "integrated GPU"),
    (r"\bLLMs\b", "L L Ms"),
    (r"\bLLM\b", "L L M"),
    (r"\bTTFT\b", "time to first token"),
    (r"\bKV\b", "K V"),
    (r"\bPPA\b", "P P A"),
    (r"\bLPDDR5X\b", "L P D D R 5 X"),
    (r"\.deb\b", " dot deb"),
    (r"\.rpm\b", " dot R P M"),
    (r"\.pkg\b", " dot P K G"),
    (r"\bLEMONADE_API_KEY\b", "lemonade underscore API underscore key"),
    (r"\bLEMONADE_PORT\b", "lemonade underscore port"),
    (r"\bLEMONADE_HOST\b", "lemonade underscore host"),
    (r"\bctx_size\b", "context size"),
    (r"\bmax_loaded_models\b", "max loaded models"),
    (r"\bQwen3\b", "Qwen 3"),
]


def _rules(d: dict) -> list[tuple[str, str]]:
    """Build a rule list for another language from {key: spoken form}."""
    pats = {
        "qwen06": r"Qwen3-0\.6B-GGUF", "llama31": r"Llama-3\.1-8B-Instruct-Hybrid",
        "msi": r"lemonade\.msi", "sdcpp": r"stable-diffusion\.cpp", "sdcpp2": r"\bsd\.cpp\b",
        "llamacpp": r"llama\.cpp", "whispercpp": r"whisper\.cpp", "config": r"config\.json",
        "site": r"lemonade-server\.ai", "lh": r"localhost:13305", "port": r"\b13305\b",
        "api": r"/api/v1", "lemond": r"\blemond\b", "gguf": r"\bGGUF\b", "rocm": r"\bROCm\b",
        "xdna": r"\bXDNA\b", "rdna": r"\bRDNA\b", "tops": r"\bTOPS\b",
        "ffl": r"\bFastFlowLM\b", "flm": r"\bFLM\b", "igpu": r"\biGPU\b", "llms": r"\bLLMs\b",
        "llm": r"\bLLM\b", "ttft": r"\bTTFT\b", "kv": r"\bKV\b", "ppa": r"\bPPA\b",
        "lpddr": r"\bLPDDR5X\b", "deb": r"\.deb\b", "rpm": r"\.rpm\b", "pkg": r"\.pkg\b",
        "key": r"\bLEMONADE_API_KEY\b", "lport": r"\bLEMONADE_PORT\b",
        "lhost": r"\bLEMONADE_HOST\b", "ctx": r"\bctx_size\b", "mlm": r"\bmax_loaded_models\b",
        "qwen3": r"\bQwen3\b", "baseurl": r"\bbase_url\b", "npu": r"\bNPU\b",
    }
    return [(pats[k], v) for k, v in d.items()]


PRONOUNCE_ES = _rules({
    "qwen06": "Qwen 3, cero punto seis B, G G U F",
    "llama31": "Llama 3 punto 1, 8 B Instruct Hybrid",
    "msi": "lemonade punto M S I", "sdcpp": "stable diffusion punto C P P",
    "sdcpp2": "stable diffusion punto C P P", "llamacpp": "llama punto C P P",
    "whispercpp": "whisper punto C P P", "config": "config punto yéison",
    "site": "lemonade server punto A I",
    "lh": "localhost, puerto uno, tres, tres, cero, cinco",
    "port": "uno, tres, tres, cero, cinco", "api": "barra A P I barra V 1",
    "lemond": "lemon D", "gguf": "G G U F", "rocm": "rok eme", "xdna": "X D N A",
    "rdna": "R D N A", "tops": "tops", "ffl": "Fast Flow L M", "flm": "F L M",
    "igpu": "GPU integrada", "llms": "L L M", "llm": "L L M",
    "ttft": "tiempo hasta el primer token", "kv": "K V", "ppa": "P P A",
    "lpddr": "L P D D R 5 X", "deb": " punto deb", "rpm": " punto R P M",
    "pkg": " punto P K G", "key": "lemonade API key", "lport": "lemonade port",
    "lhost": "lemonade host", "ctx": "ctx size", "mlm": "max loaded models",
    "qwen3": "Qwen 3", "baseurl": "base U R L", "npu": "N P U",
}) + [(r"\bJSON\b", "yéison"), (r"C\+\+", "C más más")]

PRONOUNCE_FR = _rules({
    "qwen06": "Qwen 3, zéro virgule six B, G G U F",
    "llama31": "Llama 3 point 1, 8 B Instruct Hybrid",
    "msi": "lemonade point M S I", "sdcpp": "stable diffusion point C P P",
    "sdcpp2": "stable diffusion point C P P", "llamacpp": "llama point C P P",
    "whispercpp": "whisper point C P P", "config": "config point JSON",
    "site": "lemonade server point A I",
    "lh": "localhost, port un, trois, trois, zéro, cinq",
    "port": "un, trois, trois, zéro, cinq", "api": "slash A P I slash V 1",
    "lemond": "lemon D", "gguf": "G G U F", "rocm": "rok èm", "xdna": "X D N A",
    "rdna": "R D N A", "tops": "tops", "ffl": "Fast Flow L M", "flm": "F L M",
    "igpu": "GPU intégré", "llms": "L L M", "llm": "L L M",
    "ttft": "temps jusqu'au premier jeton", "kv": "K V", "ppa": "P P A",
    "lpddr": "L P D D R 5 X", "deb": " point deb", "rpm": " point R P M",
    "pkg": " point P K G", "key": "lemonade API key", "lport": "lemonade port",
    "lhost": "lemonade host", "ctx": "ctx size", "mlm": "max loaded models",
    "qwen3": "Qwen 3", "baseurl": "base U R L",
}) + [(r"C\+\+", "C plus plus")]

LANG_RULES = {"en": PRONOUNCE, "es": PRONOUNCE_ES, "fr": PRONOUNCE_FR}

# --------------------------------------------------------------------------
# Translation
# --------------------------------------------------------------------------
_CATALOGS: dict[str, dict[str, str]] = {}
_SEEN: dict[str, None] = {}      # strings recorded in extract mode, in order
_MISSING: set[str] = set()


def catalog(lang: str) -> dict[str, str]:
    """English → lang map from i18n/<lang>.json ({section: {en: translation}})."""
    if lang not in _CATALOGS:
        p = I18N_DIR / f"{lang}.json"
        flat: dict[str, str] = {}
        if lang != "en" and p.exists():
            for sec in json.loads(p.read_text(encoding="utf-8")).values():
                flat.update({k: v for k, v in sec.items() if v})
        _CATALOGS[lang] = flat
    return _CATALOGS[lang]


def translatable(s: str) -> bool:
    return bool(re.search(r"[A-Za-z]{2,}", s))


def tr(s: str, lang: str | None = None) -> str:
    """Translate an English UI/narration string into the course language."""
    lang = lang or LANG
    if not isinstance(s, str) or not translatable(s):
        return s
    if EXTRACT:
        _SEEN.setdefault(s, None)
    if lang == "en":
        return s
    out = catalog(lang).get(s)
    if out is None:
        if s not in _MISSING:
            _MISSING.add(s)
            print(f"[i18n] missing {lang} translation: {s!r}", file=sys.stderr)
        return s
    return out


def spoken(text: str, rules=None) -> str:
    if rules is None:
        rules = LANG_RULES.get(LANG, PRONOUNCE)
    for pat, rep in rules:
        text = re.sub(pat, rep, text)
    return text


def audio_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(out.strip())


def synthesize(text: str, voice: str | None = None, rules=None) -> tuple[Path, float]:
    """Return (audio file, duration in seconds) for a narration line (cached).

    voice: edge-tts voice name (default COURSE_VOICE); rules: pronunciation
    list like PRONOUNCE (default: the course language's rules)."""
    if EXTRACT:  # string extraction only: no audio needed
        return Path(os.devnull), 1.0
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    VOICE_ = voice or VOICE
    say = spoken(text, rules)
    key = hashlib.sha1(f"{VOICE_}|{RATE}|{say}".encode("utf-8")).hexdigest()[:16]
    for ext in (".mp3", ".wav"):
        p = VOICE_DIR / f"{key}{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p, audio_duration(p)

    mp3 = VOICE_DIR / f"{key}.mp3"
    err: Exception | None = None
    for attempt in range(6):
        try:
            subprocess.run(
                ["edge-tts", "--voice", VOICE_, f"--rate={RATE}", "--text", say,
                 "--write-media", str(mp3)],
                check=True, capture_output=True, timeout=120,
            )
            if mp3.stat().st_size == 0:
                raise RuntimeError("edge-tts produced an empty file")
            return mp3, audio_duration(mp3)
        except Exception as exc:  # network hiccup / rate limit
            if mp3.exists():
                mp3.unlink()
            err = exc
            time.sleep(2 ** attempt + random.random())  # 1, 2, 4, 8, 16, 32 s
    # Never silently switch to a different (robotic) voice: that breaks the course's
    # consistency. The offline Windows voice is only used when explicitly allowed.
    if os.environ.get("COURSE_ALLOW_SAPI") != "1":
        raise RuntimeError(
            f"edge-tts failed after 6 attempts ({err}). Check the internet connection and "
            "re-run; set COURSE_ALLOW_SAPI=1 to accept the offline Windows voice instead.")
    print(f"[narration] edge-tts failed ({err}); using Windows SAPI voice", file=sys.stderr)

    wav = VOICE_DIR / f"{key}.wav"
    txt = VOICE_DIR / f"{key}.txt"
    txt.write_text(say, encoding="utf-8")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{wav}'); "
        f"$s.Speak([IO.File]::ReadAllText('{txt}')); $s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    txt.unlink()
    return wav, audio_duration(wav)


def caption_chunks(text: str, start: float, dur: float, max_chars: int = 90):
    """Split narration into subtitle-sized chunks, timed by character count."""
    chunks: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        words, line = sentence.split(), ""
        for w in words:
            if line and len(line) + 1 + len(w) > max_chars:
                chunks.append(line)
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            chunks.append(line)
    total = sum(len(c) for c in chunks) or 1
    out, t = [], start
    for c in chunks:
        d = dur * len(c) / total
        out.append((t, t + d, c))
        t += d
    return out


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
def fit(m: Mobject, w: float | None = None, h: float | None = None) -> Mobject:
    if w is not None and m.width > w:
        m.scale_to_fit_width(w)
    if h is not None and m.height > h:
        m.scale_to_fit_height(h)
    return m


def T(s: str, size: float = 30, color=WHITE_, weight=NORMAL, font=FONT,
      align: str = "center", **kw) -> Mobject:
    """Text helper (translated to the course language). Multi-line strings become a
    VGroup of aligned lines."""
    s = tr(s)
    if "\n" not in s:
        return Text(s, font=font, font_size=size, color=color, weight=weight, **kw)
    edge = {"left": LEFT, "right": RIGHT}.get(align, ORIGIN)
    lines = VGroup(*[Text(l or " ", font=font, font_size=size, color=color,
                          weight=weight, **kw) for l in s.split("\n")])
    return lines.arrange(DOWN, buff=0.14 * size / 30, aligned_edge=edge)


def pill(label: str, color, size: float = 22, text_color=None, fill_opacity=0.15):
    txt = T(label, size, text_color or color, BOLD)
    h = T("Ag", size).height + 0.26
    bg = RoundedRectangle(corner_radius=h / 2, width=txt.width + 0.55, height=h,
                          stroke_color=color, stroke_width=2,
                          fill_color=color, fill_opacity=fill_opacity)
    txt.move_to(bg)
    return VGroup(bg, txt)


def card(label: str, color, w: float = 3.0, h: float = 1.0, sub: str | None = None,
         size: float = 28, sub_size: float | None = None, fill_opacity=0.12,
         label_color=WHITE_):
    rect = RoundedRectangle(corner_radius=0.16, width=w, height=h,
                            stroke_color=color, stroke_width=2.5,
                            fill_color=color, fill_opacity=fill_opacity)
    parts = [T(label, size, label_color, BOLD)]
    if sub:
        parts.append(T(sub, sub_size or size * 0.66, GREY_L))
    content = VGroup(*parts).arrange(DOWN, buff=0.12)
    fit(content, w - 0.3, h - 0.18)
    content.move_to(rect)
    return VGroup(rect, content)


def bullet_list(items, size: float = 28, color=WHITE_, dot_color=LEMON,
                buff: float = 0.32, max_w: float = 12.0):
    rows = VGroup()
    for it in items:
        txt = T(it, size, color, align="left")
        dot = Dot(radius=0.065, color=dot_color)
        row = VGroup(dot, txt).arrange(RIGHT, buff=0.25)
        dot.align_to(txt, UP).shift(DOWN * (T("A", size).height / 2 - 0.065))
        rows.add(row)
    rows.arrange(DOWN, aligned_edge=LEFT, buff=buff)
    return fit(rows, max_w)


def grid_table(data, col_w, row_h: float = 0.62, size: float = 24,
               head_colors=None, first_col_color=GREY_L, zebra: bool = True):
    """data[0] is the header row. Returns VGroup(rows) of VGroup(cells)."""
    rows = VGroup()
    for r, row in enumerate(data):
        cells = VGroup()
        for c, val in enumerate(row):
            is_head = r == 0
            fill = PANEL if is_head else ("#141830" if (zebra and r % 2) else BG)
            rect = Rectangle(width=col_w[c], height=row_h, stroke_color=GREY_,
                             stroke_width=1, stroke_opacity=0.45,
                             fill_color=fill, fill_opacity=1)
            if is_head:
                color = (head_colors[c] if head_colors else LEMON)
            else:
                color = first_col_color if c == 0 else WHITE_
            txt = T(val, size, color, BOLD if (is_head or c == 0) else NORMAL)
            fit(txt, col_w[c] - 0.25, row_h - 0.12)
            txt.move_to(rect)
            cells.add(VGroup(rect, txt))
        cells.arrange(RIGHT, buff=0)
        rows.add(cells)
    return rows.arrange(DOWN, buff=0)


def code_block(code: str, size: float = 22, title: str | None = None,
               max_w: float = 12.5, extra_t2c: dict | None = None):
    """Terminal / editor style code panel. Returns VGroup(bg, bar, text)."""
    code = textwrap.dedent(code).strip("\n")
    # translate comments ("# ..." lines and trailing "  # ..."); code itself stays as is
    out_lines = []
    for line in code.split("\n"):
        st = line.lstrip()
        if st.startswith("# "):
            line = line[:len(line) - len(st)] + "# " + tr(st[2:])
        elif "  # " in line:
            i = line.index("  # ")
            line = line[:i + 4] + tr(line[i + 4:])
        out_lines.append(line)
    code = "\n".join(out_lines)
    lines = code.split("\n")
    t2c: dict = {}
    for s in re.findall(r'"[^"\n]*"', code):
        t2c[s] = TEAL
    for line in lines:
        st = line.lstrip()
        if st.startswith("$ "):
            t2c["$ "] = LEMON
        if st.startswith("#"):
            t2c[st] = GREY_
        elif "  #" in line:
            t2c[line[line.index("  #") + 2:]] = GREY_
    if extra_t2c:
        t2c.update(extra_t2c)
    txt = Text(code, font=MONO, font_size=size, color=WHITE_, t2c=t2c)
    fit(txt, max_w - 0.8)
    bg = RoundedRectangle(corner_radius=0.18, width=max(txt.width + 0.8, 4),
                          height=txt.height + 1.15, stroke_color=GREY_,
                          stroke_width=1.5, stroke_opacity=0.6,
                          fill_color=CODE_BG, fill_opacity=1)
    dots = VGroup(*[Dot(radius=0.07, color=c) for c in (CORAL, LEMON, GREEN_)]
                  ).arrange(RIGHT, buff=0.14)
    dots.move_to(bg.get_corner(UL) + RIGHT * 0.45 + DOWN * 0.27)
    bar = VGroup(dots)
    if title:
        bar.add(T(title, 18, GREY_).next_to(dots, RIGHT, buff=0.3))
    txt.move_to(bg).shift(DOWN * 0.2)
    txt.align_to(bg, LEFT).shift(RIGHT * 0.4)
    block = VGroup(bg, bar, txt)
    block.n_lines = len(lines)
    # glyph index range of each line (Text has one submobject per visible char)
    spans, k = [], 0
    for line in lines:
        n = len(re.sub(r"\s", "", line))
        spans.append((k, k + n))
        k += n
    block.spans = spans
    return block


def code_line_box(block, i: int, color=LEMON):
    """Highlight rectangle around line i (0-based) of a code_block."""
    txt = block[2]
    h = txt.height / block.n_lines
    a, b = block.spans[i]
    y = VGroup(*txt[a:b]).get_y() if b > a else txt.get_top()[1] - (i + 0.5) * h
    r = Rectangle(width=block[0].width - 0.25, height=h * 1.05,
                  stroke_color=color, stroke_width=2.5,
                  fill_color=color, fill_opacity=0.08)
    return r.move_to([block[0].get_x(), y, 0])


def arrow(a, b, color=GREY_L, buff: float = 0.12, sw: float = 4):
    return Arrow(a, b, buff=buff, color=color, stroke_width=sw,
                 max_tip_length_to_length_ratio=0.2, max_stroke_width_to_length_ratio=8)


# ---------------------------- icons ---------------------------------------
def lemon_icon(r: float = 0.6):
    rind = Circle(radius=r, stroke_width=0, fill_color=LEMON, fill_opacity=1)
    pulp = Circle(radius=r * 0.84, stroke_width=0, fill_color="#FFF1A8", fill_opacity=1)
    segs = VGroup(*[
        Line(ORIGIN, r * 0.84 * np.array([np.cos(a), np.sin(a), 0]),
             stroke_width=max(2, r * 7), color=LEMON)
        for a in np.arange(8) * TAU / 8])
    hub = Circle(radius=r * 0.13, stroke_width=0, fill_color=LEMON, fill_opacity=1)
    return VGroup(rind, pulp, segs, hub)


def laptop(color=GREY_L, w: float = 1.6):
    screen = RoundedRectangle(corner_radius=0.06, width=w, height=w * 0.62,
                              stroke_color=color, stroke_width=3,
                              fill_color=PANEL, fill_opacity=1)
    base = Polygon([-w * 0.62, 0, 0], [w * 0.62, 0, 0], [w * 0.52, w * 0.09, 0],
                   [-w * 0.52, w * 0.09, 0], stroke_color=color, stroke_width=3,
                   fill_color=color, fill_opacity=0.5)
    base.next_to(screen, DOWN, buff=0.03)
    return VGroup(screen, base)


def cloud(color=SKY, s: float = 1.0):
    parts = [Circle(radius=0.45 * s).shift(LEFT * 0.55 * s + DOWN * 0.05 * s),
             Circle(radius=0.6 * s).shift(UP * 0.15 * s),
             Circle(radius=0.42 * s).shift(RIGHT * 0.6 * s),
             RoundedRectangle(corner_radius=0.28 * s, width=2.1 * s,
                              height=0.6 * s).shift(DOWN * 0.22 * s)]
    for p in parts:
        p.set_stroke(width=0).set_fill(color, 1)
    return VGroup(*parts)


def chip(label: str, color, s: float = 1.0):
    body = Square(s, stroke_color=color, stroke_width=3, fill_color=color, fill_opacity=0.2)
    pins = VGroup()
    L = 0.16 * s
    for i in np.linspace(-0.3, 0.3, 4) * s:
        pins.add(Line([i, s / 2, 0], [i, s / 2 + L, 0]),
                 Line([i, -s / 2, 0], [i, -s / 2 - L, 0]),
                 Line([s / 2, i, 0], [s / 2 + L, i, 0]),
                 Line([-s / 2, i, 0], [-s / 2 - L, i, 0]))
    pins.set_stroke(color, 3)
    txt = fit(T(label, 26 * s, WHITE_, BOLD), s * 0.82)
    return VGroup(pins, body, txt)


def server_rack(color=GREY_L, s: float = 1.0):
    units = VGroup()
    for k in range(3):
        u = RoundedRectangle(corner_radius=0.05, width=1.3 * s, height=0.36 * s,
                             stroke_color=color, stroke_width=2,
                             fill_color=PANEL, fill_opacity=1)
        leds = VGroup(*[Dot(radius=0.035 * s, color=GREEN_ if j == 0 else GREY_L)
                        for j in range(3)]).arrange(RIGHT, buff=0.07 * s)
        leds.move_to(u.get_right() + LEFT * 0.3 * s)
        units.add(VGroup(u, leds))
    return units.arrange(DOWN, buff=0.06 * s)


def person(color=GREY_L, s: float = 1.0):
    head = Circle(radius=0.2 * s, stroke_width=0, fill_color=color, fill_opacity=1)
    body = AnnularSector(inner_radius=0, outer_radius=0.38 * s, angle=PI,
                         start_angle=0, fill_color=color, fill_opacity=1, stroke_width=0)
    body.next_to(head, DOWN, buff=0.06 * s)
    return VGroup(head, body)


def lock_icon(color=LEMON, s: float = 1.0):
    body = RoundedRectangle(corner_radius=0.08 * s, width=0.7 * s, height=0.55 * s,
                            stroke_width=0, fill_color=color, fill_opacity=1)
    shackle = Arc(radius=0.22 * s, start_angle=0, angle=PI, stroke_color=color,
                  stroke_width=7 * s)
    shackle.next_to(body, UP, buff=0)
    legs = VGroup(Line(shackle.get_start(), shackle.get_start() + DOWN * 0.08 * s),
                  Line(shackle.get_end(), shackle.get_end() + DOWN * 0.08 * s)
                  ).set_stroke(color, 7 * s)
    hole = Dot(body.get_center(), radius=0.06 * s, color=BG)
    return VGroup(shackle, legs, body, hole)


# --------------------------------------------------------------------------
# Base scene
# --------------------------------------------------------------------------
class Tracker:
    def __init__(self, duration: float):
        self.duration = duration

    def __call__(self, frac: float, lo: float = 0.3) -> float:
        """A run_time that is `frac` of the narration (at least `lo` s)."""
        return max(lo, self.duration * frac)


class NarratedScene(Scene):
    LESSON = 1
    SUBTITLE = ""
    VOICE_NAME: str | None = None   # edge-tts voice; None = COURSE_VOICE
    RULES = None                    # pronunciation rules; None = PRONOUNCE

    # ---- lifecycle -------------------------------------------------------
    def setup(self):
        self.camera.background_color = BG
        self._captions: list[tuple[float, float, str]] = []
        self._cues: list[tuple[float, str]] = []
        self.header = None

    def tear_down(self):
        name = type(self).__name__
        if self.VOICE_NAME is None:   # course lessons: one cue/subtitle file per language
            name += LANG_SUFFIX
        lay = MEDIA / "layout"
        lay.mkdir(parents=True, exist_ok=True)
        (lay / f"{name}.txt").write_text("\n".join(getattr(self, "_layout", {})),
                                         encoding="utf-8")
        if EXTRACT:
            if LANG == "en":
                out = I18N_DIR / "_strings"
                out.mkdir(parents=True, exist_ok=True)
                (out / f"{type(self).__name__}.json").write_text(
                    json.dumps(list(_SEEN), indent=1, ensure_ascii=False), encoding="utf-8")
            return
        CUE_DIR.mkdir(parents=True, exist_ok=True)
        (CUE_DIR / f"{name}.json").write_text(json.dumps(
            {"duration": self.renderer.time, "cues": self._cues}, indent=1), encoding="utf-8")
        SUB_DIR.mkdir(parents=True, exist_ok=True)
        path = SUB_DIR / f"{name}.srt"
        with open(path, "w", encoding="utf-8") as f:
            for i, (a, b, txt) in enumerate(self._captions, 1):
                f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{txt}\n\n")

    # ---- narration -------------------------------------------------------
    @contextmanager
    def voiceover(self, text: str, pause: float = 0.35):
        if self.VOICE_NAME is None:   # course lessons: translated narration
            text = tr(text)
        path, dur = synthesize(text, self.VOICE_NAME, self.RULES)
        start = self.renderer.time
        # Manim's own audio muxing (raw AAC packets without timestamps) can drop most
        # of the soundtrack, so we only record cues here; build.py mixes the
        # narration itself and muxes it with ffmpeg.
        self._cues.append((start, str(path)))
        self._captions += caption_chunks(text, start, dur)
        yield Tracker(dur)
        self._layout_check()
        elapsed = self.renderer.time - start
        if elapsed < dur:
            self.wait(dur - elapsed)
        if pause > 0:
            self.wait(pause)

    # ---- layout QA ----------------------------------------------------------
    def _layout_check(self, tol: float = 0.04):
        """Record visible Text that leaves the frame or overlaps another Text
        (written to media/layout/<scene>.txt; used to QA translated layouts)."""
        if not hasattr(self, "_layout"):
            self._layout: dict[str, None] = {}
        seen, texts = set(), []
        for top in self.mobjects:
            for m in top.get_family():
                if isinstance(m, Text) and id(m) not in seen and m.width > 0.01:
                    seen.add(id(m))
                    if max(m.get_fill_opacity(), m.get_stroke_opacity()) > 0.2:
                        texts.append(m)
        W, H = config.frame_width / 2, config.frame_height / 2
        t_now = f"{self.renderer.time:7.1f}s"
        for m in texts:
            if (m.get_left()[0] < -W - 0.01 or m.get_right()[0] > W + 0.01
                    or m.get_bottom()[1] < -H - 0.01 or m.get_top()[1] > H + 0.01):
                self._layout.setdefault(f"{t_now} off-frame: {m.text[:50]!r}", None)
        for i, a in enumerate(texts):
            for b in texts[i + 1:]:
                ox = min(a.get_right()[0], b.get_right()[0]) - max(a.get_left()[0], b.get_left()[0])
                oy = min(a.get_top()[1], b.get_top()[1]) - max(a.get_bottom()[1], b.get_bottom()[1])
                if ox > tol and oy > tol:
                    self._layout.setdefault(
                        f"{t_now} overlap: {a.text[:40]!r} <> {b.text[:40]!r}", None)

    # ---- layout helpers ---------------------------------------------------
    def set_header(self):
        tag = pill(f"LESSON {self.LESSON}", LEMON, size=18, text_color=BG, fill_opacity=1)
        title = T(LESSONS[self.LESSON - 1], 26, WHITE_, BOLD)
        grp = VGroup(tag, title).arrange(RIGHT, buff=0.3).to_corner(UL, buff=0.42)
        mod = T(f"MODULE {MODULE_NO}", 18, GREY_, BOLD).to_corner(UR, buff=0.5)
        mod.set_y(grp.get_y())
        line = Line(LEFT * 6.7, RIGHT * 6.7, stroke_width=1.5, color=GREY_)
        line.set_opacity(0.4).next_to(grp, DOWN, buff=0.22).set_x(0)
        self.header = VGroup(grp, mod, line)
        self.play(FadeIn(self.header, shift=DOWN * 0.2), run_time=0.6)

    def body(self):
        return [m for m in self.mobjects if m is not self.header]

    def clear_body(self, run_time: float = 0.6):
        mobs = self.body()
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=run_time)

    def send_packets(self, pairs, color=LEMON, run_time: float = 1.0,
                     radius: float = 0.08):
        """Animate dots travelling along straight segments [(start, end), ...]."""
        dots = [Dot(s, radius=radius, color=color) for s, _ in pairs]
        self.add(*dots)
        self.play(*[MoveAlongPath(d, Line(s, e)) for d, (s, e) in zip(dots, pairs)],
                  run_time=run_time, rate_func=smooth)
        self.remove(*dots)

    # ---- standard intro / outro -------------------------------------------
    def intro(self, narration: str):
        icon = lemon_icon(0.75)
        kicker = T(f"MODULE {MODULE_NO}  ·  LESSON {self.LESSON} OF {len(LESSONS)}",
                   22, LEMON, BOLD)
        title = fit(T(LESSONS[self.LESSON - 1], 54, WHITE_, BOLD), 12.5)
        bar = Line(LEFT * 1.5, RIGHT * 1.5, color=LEMON, stroke_width=4)
        sub = fit(T(self.SUBTITLE, 28, GREY_L), 12)
        g = VGroup(icon, kicker, title, bar, sub).arrange(DOWN, buff=0.35)
        with self.voiceover(narration):
            self.play(GrowFromCenter(icon), run_time=0.8)
            self.play(Rotate(icon, PI / 4), FadeIn(kicker, shift=UP * 0.2), run_time=0.8)
            self.play(FadeIn(title, shift=UP * 0.3), Create(bar), run_time=1.0)
            self.play(FadeIn(sub), run_time=0.6)
        self.play(FadeOut(g), run_time=0.6)
        self.set_header()

    def outro(self, lead: str, points: list[tuple[str, str]]):
        """points: [(bullet text, narration sentence), ...]"""
        self.clear_body()
        head = T("Key takeaways", 40, LEMON, BOLD)
        items = bullet_list([p for p, _ in points], 28, buff=0.38)
        g = VGroup(head, items).arrange(DOWN, aligned_edge=LEFT, buff=0.55)
        fit(g, 12.5, 5.6).move_to(DOWN * 0.3)
        with self.voiceover(lead):
            self.play(FadeIn(head, shift=RIGHT * 0.2), run_time=0.6)
        for row, (_, say) in zip(items, points):
            with self.voiceover(say, pause=0.15):
                self.play(FadeIn(row, shift=RIGHT * 0.3), run_time=0.6)
        self.wait(0.6)
        self.play(FadeOut(g), FadeOut(self.header), run_time=0.7)

        n = self.LESSON
        if n < len(LESSONS):
            top = T("UP NEXT", 24, GREY_, BOLD)
            nxt = fit(T(f"Lesson {n + 1}: {LESSONS[n]}", 42, WHITE_, BOLD), 12.5)
            say = f"Up next, lesson {n + 1}: {LESSONS[n]}. See you there."
        else:
            top = T(f"MODULE {MODULE_NO} COMPLETE", 26, LEMON, BOLD)
            nxt = fit(T("You're ready to build with Lemonade Server", 42, WHITE_, BOLD), 12.5)
            say = ("Congratulations, you've completed Module one. You now know what Lemonade "
                   "Server is, how it works, what hardware it runs on, and how to install "
                   "and configure it. Thanks for watching!")
        icon = lemon_icon(0.45)
        g2 = VGroup(icon, top, nxt).arrange(DOWN, buff=0.35)
        with self.voiceover(say):
            self.play(GrowFromCenter(icon), FadeIn(top, shift=UP * 0.2), run_time=0.7)
            self.play(FadeIn(nxt, shift=UP * 0.2), run_time=0.8)
        self.play(FadeOut(g2), run_time=0.8)
        self.wait(0.4)
