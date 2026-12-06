"""Render build/story.json as a narrated explainer video: demo/embedding_explainer.mp4.

Visuals are matplotlib figures and Pillow slides; title art comes from Lemonade's image model;
narration audio comes from build_story (Lemonade TTS). ffmpeg assembles the clips (video.py).
"""

from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure  # OO API: no pyplot, so importing this never changes a notebook's backend

import lemonade
import slides
import video

ROOT = Path(__file__).parent
BUILD = ROOT / "build"
WORK = BUILD / "explainer"
OUT = ROOT / "demo" / "embedding_explainer.mp4"
ART = BUILD / "art.png"
ART_PROMPT = ("abstract glowing constellation of coloured dots connected by thin lines on a dark background, "
              "data visualization art, cinematic")

PALETTE = {"animals": "#EF8A62", "space": "#67A9CF", "cooking": "#E6C35C", "sports": "#7FC97F"}
BG, FG, MUTED, ACCENT = "#101418", "#E8E6E3", "#7A828C", "#FFD166"


def ensure_art(log=print) -> Path | None:
    """Title art from Lemonade's image model (cached). The videos still render if it fails."""
    if not ART.exists():
        try:
            log(f"     drawing title art with {lemonade.IMAGE_MODEL} ...")
            lemonade.generate_image(ART_PROMPT, ART)
        except lemonade.LemonadeError as e:
            log(f"     image generation failed ({e}); continuing without art.")
            return None
    return ART


def _figure(story: dict, stage: str, out: Path) -> Path:
    """stage: scatter | clusters | star | query"""
    pts = story["points"]
    pc = np.array([p["pc"] for p in pts])
    q = np.array(story["query_pc"])
    nbr = [n["index"] for n in story["neighbors"]]

    fig = Figure(figsize=(12.2, 5.14), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.05, 0.1, 0.63, 0.86], facecolor=BG)
    side = fig.add_axes([0.71, 0.04, 0.28, 0.92], facecolor=BG)
    side.set_xlim(0, 1), side.set_ylim(0, 1), side.axis("off")
    for s in ax.spines.values():
        s.set_color(MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([]), ax.set_yticks([])
    lo, hi = np.minimum(pc.min(0), q), np.maximum(pc.max(0), q)
    pad = (hi - lo) * 0.08
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]), ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])

    if stage == "scatter":
        rng = random.Random(7)
        xy = np.array([[rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])] for _ in pts])
        ax.scatter(xy[:, 0], xy[:, 1], s=90, c=MUTED)
        ax.spines[["left", "bottom"]].set_visible(False)
        side.text(0.02, 0.6, f"{len(pts)} sentences\n\neach one is a vector\nof {story['dim']} numbers",
                  color=FG, fontsize=17, va="center")
    else:
        dim = stage in ("star", "query")
        for cat, col in PALETTE.items():
            idx = [i for i, p in enumerate(pts) if p["category"] == cat]
            ax.scatter(pc[idx, 0], pc[idx, 1], s=90, c=col, alpha=0.35 if dim else 1)
        ev = story["explained_variance"]
        ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)", color=MUTED, fontsize=13)
        ax.set_ylabel(f"PC2 ({ev[1]:.0%})", color=MUTED, fontsize=13)
        for k, (cat, col) in enumerate(PALETTE.items()):
            side.scatter(0.05, 0.93 - k * 0.075, s=90, c=col)
            side.text(0.11, 0.93 - k * 0.075, cat, color=FG, fontsize=15, va="center")
        if dim:
            ax.scatter(*q, marker="*", s=700, c="white", edgecolors=ACCENT, linewidths=2, zorder=5)
            side.text(0.04, 0.56, textwrap.fill(f"“{story['query']}”", 30), color=ACCENT, fontsize=14,
                      va="top",
                      bbox=dict(boxstyle="round,pad=0.6", fc=BG, ec=ACCENT))
        if stage == "query":
            side.text(0.02, 0.33, "nearest by cosine similarity", color=MUTED, fontsize=13)
            for r, n in enumerate(story["neighbors"]):
                p = pts[n["index"]]
                side.text(0.02, 0.25 - r * 0.075, f"{r + 1}. {p['short']}   {n['similarity']:.2f}",
                          color=PALETTE[p["category"]], fontsize=15)
            for i in nbr:
                ax.plot([q[0], pc[i, 0]], [q[1], pc[i, 1]], ls="--", c=ACCENT, lw=1.6, zorder=3)
                ax.scatter(*pc[i], s=220, c=PALETTE[pts[i]["category"]], zorder=4, edgecolors="white")
    fig.savefig(out, facecolor=BG)
    return out


def render(story_path: Path = BUILD / "story.json", log=print) -> tuple[Path, list[Path]]:
    story = json.loads(story_path.read_text(encoding="utf-8"))
    WORK.mkdir(parents=True, exist_ok=True)
    art = ensure_art(log)
    beats = story["beats"]
    figs = {s: _figure(story, s, WORK / f"{s}.png") for s in ("scatter", "clusters", "star", "query")}
    header = "Sentence embeddings"
    m = story["models"]
    narrator = m["chat"] if story["narration_source"].startswith("llm") else "built-in script"
    voice = m["tts"] if beats["intro"]["audio"] else "none"

    plan = {
        "intro": [(slides.title_slide("How a computer sees meaning",
                                      "Sentence embeddings, running locally on Lemonade Server", "",
                                      beats["intro"]["text"], art), None)],
        "scatter": [(slides.figure_slide(header, "", figs["scatter"], beats["scatter"]["text"]), None)],
        "clusters": [(slides.figure_slide(header, f"PCA: {story['dim']} → 2 dimensions", figs["clusters"],
                                          beats["clusters"]["text"]), None)],
        "query": [(slides.figure_slide(header, "semantic search", figs["star"], beats["query"]["text"]), 2.0),
                  (slides.figure_slide(header, "semantic search", figs["query"], beats["query"]["text"]), None)],
        "outro": [(slides.card_slide("Meaning → geometry",
                                     f"Embeddings: {m['embed']}  ·  Narration: {narrator}  ·  Voice: {voice}\n"
                                     f"Title art: {lemonade.IMAGE_MODEL}  ·  all served locally by Lemonade Server",
                                     beats["outro"]["text"]), None)],
    }
    clips = []
    for key, frames in plan.items():
        b = beats[key]
        out = WORK / "clips" / f"{key}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        video.clip(frames, Path(b["audio"]) if b["audio"] else None, b["duration"], out)
        clips.append(out)
    video.join(clips, OUT)
    return OUT, clips


if __name__ == "__main__":
    print(render()[0])
