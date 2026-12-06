"""Slide renderer (Pillow + Pygments). Every frame of both videos is drawn here as a 1280x720 image."""

from __future__ import annotations

import os
import textwrap
from functools import lru_cache
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (16, 20, 24)
PANEL = (24, 29, 35)
CODE_BG = (40, 44, 52)          # pygments "one-dark" background
EDGE = (50, 57, 67)
FG = (232, 230, 227)
MUTED = (122, 130, 140)
ACCENT = (255, 209, 102)
BLUE = (103, 169, 207)

TOP = 70                        # content area: below the chip bar ...
CAPTION_TOP = H - 132           # ... and above the caption

_WIN_FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
_MPL_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_FONT_FILES = {  # first existing file wins; DejaVu ships with matplotlib, so this works off Windows too
    "ui": [_WIN_FONTS / "segoeui.ttf", _MPL_FONTS / "DejaVuSans.ttf"],
    "bold": [_WIN_FONTS / "seguisb.ttf", _MPL_FONTS / "DejaVuSans-Bold.ttf"],
    "mono": [_WIN_FONTS / "consola.ttf", _MPL_FONTS / "DejaVuSansMono.ttf"],
}


@lru_cache(maxsize=None)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_FILES[kind]:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def wrap(text: str, fnt, max_w: float) -> list[str]:
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if line and fnt.getlength(trial) > max_w:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    return img, ImageDraw.Draw(img)


def fit(im: Image.Image, max_w: float, max_h: float, upscale: float = 1.0) -> Image.Image:
    s = min(max_w / im.width, max_h / im.height, upscale)
    return im if abs(s - 1) < 1e-3 else im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))),
                                                  Image.LANCZOS)


def paste(base: Image.Image, im: Image.Image, xy):
    xy = (round(xy[0]), round(xy[1]))
    base.paste(im, xy, im if im.mode == "RGBA" else None)


# ------------------------------------------------------------------------ shared furniture
def caption(img, text: str):
    f = font("ui", 24)
    lines = wrap(text, f, 1100)
    block_w = max(f.getlength(l) for l in lines)
    x, lh = (W - block_w) / 2, 33
    y = H - 26 - lh * len(lines)
    band = Image.new("RGBA", (W, H - (y - 16)), BG + (215,))  # keeps captions legible over artwork
    img.paste(band, (0, y - 16), band)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((x, y + i * lh), line, font=f, fill=FG)


def chips(img, names: list[str], current: int):
    d = ImageDraw.Draw(img)
    n, gap, x0 = len(names), 10, 40
    w = (W - 2 * x0 - gap * (n - 1)) / n
    for i, name in enumerate(names):
        now, done = i == current, i < current
        x = x0 + i * (w + gap)
        d.rounded_rectangle((x, 16, x + w, 50), radius=8, width=2,
                            outline=ACCENT if now else EDGE, fill=(58, 52, 36) if now else PANEL)
        label = f"{i + 1:02d}  {name}"
        size = 18
        while font("ui", size).getlength(label) > w - 16 and size > 11:
            size -= 1
        d.text((x + w / 2, 33), label, font=font("ui", size), anchor="mm",
               fill=ACCENT if now else FG if done else MUTED)


def text_lines(d, xy, lines, fnt, fill, lh):
    for i, line in enumerate(lines):
        d.text((xy[0], xy[1] + i * lh), line, font=fnt, fill=fill)


# ---------------------------------------------------------------------- code + output panels
def _code_png(code: str, size: int) -> Image.Image:
    from pygments import highlight
    from pygments.formatters import ImageFormatter
    from pygments.lexers import PythonLexer

    import io
    fmt = ImageFormatter(style="one-dark", font_name="Consolas", font_size=size, line_numbers=False,
                         image_pad=16, line_pad=5)
    return Image.open(io.BytesIO(highlight(code, PythonLexer(), fmt))).convert("RGB")


def code_panel(code: str, max_w: float, max_h: float) -> Image.Image:
    """Syntax-highlighted code in a window frame, at the largest font size (20 down to 11) that fits."""
    for size in range(20, 10, -1):
        body = _code_png(code.rstrip(), size)
        if body.width <= max_w and body.height + 30 <= max_h:
            break
    body = fit(body, max_w, max_h - 30)
    panel = Image.new("RGBA", (body.width, body.height + 30), (0, 0, 0, 0))
    d = ImageDraw.Draw(panel)
    d.rounded_rectangle((0, 0, panel.width - 1, panel.height - 1), radius=10, fill=CODE_BG, outline=EDGE, width=1)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse((14 + i * 20, 10, 26 + i * 20, 22), fill=c)
    panel.paste(body, (0, 28))
    return panel


def text_panel(text: str, max_w: float, max_h: float, max_lines: int = 18) -> Image.Image:
    """Monospace output text, wrapped and sized (19 down to 12) to fit."""
    for size in range(19, 11, -1):
        f = font("mono", size)
        cols = int((max_w - 36) / f.getlength("M"))
        lines = []
        for raw in text.splitlines():
            indent = " " * (len(raw) - len(raw.lstrip()))
            lines += textwrap.wrap(raw, cols, subsequent_indent=indent + "  ") or [""]
        if len(lines) > max_lines:
            lines = lines[: max_lines - 1] + [f"... ({len(lines) - max_lines + 1} more lines)"]
        lh = round(size * 1.35)
        h = lh * len(lines) + 28
        if h <= max_h:
            break
    w = min(max_w, max(f.getlength(l) for l in lines) + 36)
    panel = Image.new("RGBA", (round(w), round(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(panel)
    d.rounded_rectangle((0, 0, panel.width - 1, panel.height - 1), radius=10, fill=PANEL, outline=EDGE, width=1)
    text_lines(d, (18, 14), lines, f, FG, lh)
    return panel


def image_panel(path: str, max_w: float, max_h: float) -> Image.Image:
    im = fit(Image.open(path).convert("RGB"), max_w - 12, max_h - 12, upscale=1.6)
    panel = Image.new("RGB", (im.width + 12, im.height + 12), EDGE)
    panel.paste(im, (6, 6))
    return panel


# ------------------------------------------------------------------------------- slides
def title_slide(title: str, subtitle: str, tag: str, text: str, art: Path | None = None) -> Image.Image:
    img, d = canvas()
    if art and Path(art).exists():
        a = Image.open(art).convert("RGB").resize((H, H), Image.LANCZOS)
        a = Image.blend(Image.new("RGB", a.size, BG), a, 0.75)
        mask = Image.linear_gradient("L").rotate(90).resize((H, H))  # transparent on the left edge
        mask = mask.point(lambda v: min(255, int(v * 1.6)))
        img.paste(a, (W - H, 0), mask)
    tf = font("bold", 76)
    lines = wrap(title, tf, 760)
    y = 300 - 46 * len(lines)
    text_lines(d, (80, y), lines, tf, FG, 88)
    y += 88 * len(lines) + 18
    for line in wrap(subtitle, font("ui", 30), 700):
        d.text((82, y), line, font=font("ui", 30), fill=BLUE)
        y += 40
    if tag:
        d.text((82, y + 10), tag, font=font("ui", 22), fill=MUTED)
    caption(img, text)
    return img


def map_slide(rows: list[tuple[str, str]], text: str) -> Image.Image:
    img, d = canvas()
    d.text((40, 22), "Project map", font=font("ui", 28), fill=MUTED)
    fm, fn = font("mono", 21), font("ui", 19)
    lh = min(31, (CAPTION_TOP - TOP - 10) / len(rows))
    x0 = 210
    xn = x0 + max(fm.getlength(p) for p, _ in rows) + 50
    y0 = TOP + (CAPTION_TOP - TOP - lh * len(rows)) / 2
    for i, (path, note) in enumerate(rows):
        y = y0 + i * lh + 22  # shared baseline, so the two fonts line up
        d.text((x0, y), path, font=fm, fill=ACCENT if path.endswith(".ipynb") else FG, anchor="ls")
        if note:
            d.text((xn, y), note, font=fn, fill=MUTED, anchor="ls")
    caption(img, text)
    return img


def nb_intro_slide(chip_names, idx, title, path, body, text) -> Image.Image:
    img, d = canvas()
    chips(img, chip_names, idx)
    num, ft, fp, fb = font("bold", 120), font("ui", 42), font("mono", 20), font("ui", 25)
    body_lines = wrap(body, fb, 1000)
    num_w = num.getlength(f"{idx + 1:02d}")
    head_w = num_w + 40 + max(ft.getlength(title), fp.getlength(path))
    block_h = 150 + 30 + 36 * len(body_lines)
    x = (W - max(head_w, 1000)) / 2
    y = TOP + (CAPTION_TOP - TOP - block_h) / 2
    d.text((x, y), f"{idx + 1:02d}", font=num, fill=ACCENT)
    d.text((x + num_w + 40, y + 30), title, font=ft, fill=FG)
    d.text((x + num_w + 42, y + 88), path, font=fp, fill=MUTED)
    text_lines(d, (x, y + 180), body_lines, fb, FG, 36)
    caption(img, text)
    return img


def cell_slides(chip_names, idx, label: str, code: str, output: dict | None, text: str) -> list[Image.Image]:
    """Two frames, like running a cell: [code only, code + output] (one frame if no output)."""
    avail_h = CAPTION_TOP - TOP - 20
    full_w = W - 80
    frames = []

    def base():
        img, d = canvas()
        chips(img, chip_names, idx)
        caption(img, text)
        return img, d

    if output is None or output["type"] == "text":
        out_panel = None
        if output:
            cp = code_panel(code, full_w, avail_h * 0.5)
            out_panel = text_panel(output["text"], full_w, avail_h - cp.height - 60)
        else:
            cp = code_panel(code, full_w, avail_h - 30)
        total = 26 + cp.height + (34 + 26 + out_panel.height if out_panel else 0)
        y = TOP + (avail_h - total) / 2 + 10
        x = (W - max(cp.width, out_panel.width if out_panel else 0)) / 2
        for show_out in ([False, True] if out_panel else [False]):
            img, d = base()
            d.text((x, y), label, font=font("mono", 16), fill=MUTED)
            paste(img, cp, (x, y + 26))
            if show_out:
                oy = y + 26 + cp.height + 34
                d.text((x, oy - 2), "Out", font=font("mono", 17), fill=BLUE)
                paste(img, out_panel, (x, oy + 24))
            frames.append(img)
        return frames

    # image output: code first at full size, then code left + figure right
    big = code_panel(code, full_w, avail_h - 30)
    img, d = base()
    x, y = (W - big.width) / 2, TOP + (avail_h - big.height - 26) / 2 + 10
    d.text((x, y), label, font=font("mono", 16), fill=MUTED)
    paste(img, big, (x, y + 26))
    frames.append(img)

    pic = image_panel(output["path"], 640, avail_h - 30)
    small = code_panel(code, full_w - pic.width - 40, avail_h - 30)
    img, d = base()
    x = (W - small.width - 40 - pic.width) / 2
    cy = TOP + 10 + (avail_h - small.height - 26) / 2
    d.text((x, cy), label, font=font("mono", 16), fill=MUTED)
    paste(img, small, (x, cy + 26))
    px, py = x + small.width + 40, TOP + 10 + (avail_h - pic.height - 26) / 2
    d.text((px, py), "Out", font=font("mono", 17), fill=BLUE)
    paste(img, pic, (px, py + 26))
    frames.append(img)
    return frames


def resources_slide(items: list[tuple[str, str]], text: str) -> Image.Image:
    img, d = canvas()
    d.text((W / 2, 60), "Resources", font=font("bold", 46), fill=FG, anchor="mm")
    fn, fu = font("ui", 25), font("mono", 19)
    name_w = max(fn.getlength(n) for n, _ in items) + 40
    url_w = max(fu.getlength(u) for _, u in items)
    x = (W - name_w - url_w) / 2
    lh = 52
    y = 110 + (CAPTION_TOP - 110 - lh * len(items)) / 2
    for i, (name, url) in enumerate(items):
        d.text((x, y + i * lh), name, font=fn, fill=ACCENT)
        d.text((x + name_w, y + i * lh + 5), url, font=fu, fill=FG)
    caption(img, text)
    return img


def card_slide(headline: str, sub: str, text: str) -> Image.Image:
    img, d = canvas()
    d.text((W / 2, 290), headline, font=font("bold", 64), fill=FG, anchor="mm")
    for i, line in enumerate(sub.split("\n")):
        d.text((W / 2, 370 + i * 34), line, font=font("ui", 22), fill=MUTED, anchor="mm")
    caption(img, text)
    return img


def figure_slide(header: str, note: str, figure: Path, text: str) -> Image.Image:
    """A matplotlib figure (already sized to the content area) with a header line."""
    img, d = canvas()
    d.text((40, 22), header, font=font("ui", 30), fill=FG)
    if note:
        d.text((W - 40, 30), note, font=font("ui", 20), fill=MUTED, anchor="ra")
    pic = fit(Image.open(figure).convert("RGB"), W - 60, CAPTION_TOP - TOP - 4)
    paste(img, pic, ((W - pic.width) / 2, TOP + 2))
    caption(img, text)
    return img
