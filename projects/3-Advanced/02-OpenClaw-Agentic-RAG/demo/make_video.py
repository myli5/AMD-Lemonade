"""Build the demo video from REAL captured runs (demo/runs/*) with Lemonade Kokoro TTS narration.

    python demo/capture_runs.ps1   (or the commands in README) -> demo/runs/*.txt|json|png
    python -m demo.make_video      -> demo/agentic_graphrag_demo.mp4
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kgrag import lemonade as lm  # noqa: E402

RUNS = ROOT / "demo" / "runs"
BUILD = ROOT / "demo" / "build"
OUT = ROOT / "demo" / "agentic_graphrag_demo.mp4"
W, H = 1920, 1080
BG, FG, DIM, ACC = (15, 17, 23), (225, 228, 235), (130, 136, 150), (90, 160, 255)
GREEN, YEL, ORANGE = (90, 200, 120), (240, 200, 80), (242, 153, 74)
FONTS = Path("C:/Windows/Fonts")
MONO = ImageFont.truetype(str(FONTS / "consola.ttf"), 19)
MONO_B = ImageFont.truetype(str(FONTS / "consolab.ttf"), 19)
SANS = lambda s: ImageFont.truetype(str(FONTS / "segoeui.ttf"), s)  # noqa: E731
SANS_B = lambda s: ImageFont.truetype(str(FONTS / "segoeuib.ttf"), s)  # noqa: E731


# ------------------------------------------------------------------ drawing helpers
def canvas(title: str | None = None, step: str | None = None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    if title:
        d.rectangle([0, 0, W, 70], fill=(24, 27, 36))
        d.text((40, 14), title, font=SANS_B(32), fill=FG)
        if step:
            d.text((W - 40, 20), step, font=SANS(24), fill=DIM, anchor="ra")
    return im, d


def line_color(s: str):
    t = s.strip()
    if t.startswith(("ROUTE", "FETCH", "GRADE", "RETRY", "WRITE", "CHECK", "REDO")):
        if "insufficient" in t or t.startswith("RETRY"):
            return YEL
        return GREEN if t.startswith("CHECK") else ACC
    if t.startswith(("PS>", ">")):
        return ORANGE
    if t.startswith("[") and "]" in t[:5]:
        return DIM
    return FG


def terminal_frames(lines: list[str], title: str, step: str, n_frames: int, cmd: str | None = None):
    """Progressively reveal terminal lines; scroll when the screen is full."""
    if cmd:
        lines = [f"PS> {cmd}", ""] + lines
    max_rows = (H - 130) // 23
    frames = []
    for f in range(1, n_frames + 1):
        shown = lines[: max(1, round(len(lines) * f / n_frames))]
        view = shown[-max_rows:]
        im, d = canvas(title, step)
        d.rounded_rectangle([30, 90, W - 30, H - 25], 14, fill=(10, 11, 15), outline=(45, 50, 62))
        y = 108
        for ln in view:
            d.text((55, y), ln[:155], font=MONO_B if ln.startswith("PS>") else MONO, fill=line_color(ln))
            y += 23
        frames.append(im)
    return frames


def slide(title: str, bullets: list[str], step: str, sub: str | None = None):
    im, d = canvas(title, step)
    y = 150
    if sub:
        d.text((80, y), sub, font=SANS(34), fill=DIM)
        y += 90
    for b in bullets:
        for i, ln in enumerate(textwrap.wrap(b, 80)):
            d.text((80, y), ("•  " if i == 0 else "    ") + ln, font=SANS(36), fill=FG)
            y += 54
        y += 18
    return im


def title_card():
    im, d = canvas()
    d.text((W // 2, 380), "Agentic RAG + Knowledge Graph", font=SANS_B(84), fill=FG, anchor="mm")
    d.text((W // 2, 490), "OpenClaw  ·  Lemonade  ·  LangGraph  ·  GraphRAG  ·  ChromaDB",
           font=SANS(44), fill=ACC, anchor="mm")
    d.text((W // 2, 600), "100% local: every model call is served by Lemonade on this PC",
           font=SANS(34), fill=DIM, anchor="mm")
    d.text((W // 2, 990), "Recorded from real runs · synthetic demo company 'Helios Robotics'",
           font=SANS(26), fill=DIM, anchor="mm")
    return im


def box(d, xy, label, sub, color):
    x0, y0, x1, y1 = xy
    d.rounded_rectangle(xy, 18, fill=(24, 27, 36), outline=color, width=4)
    d.text(((x0 + x1) // 2, y0 + 38), label, font=SANS_B(32), fill=color, anchor="mm")
    for i, s in enumerate(sub):
        d.text(((x0 + x1) // 2, y0 + 84 + i * 36), s, font=SANS(25), fill=FG, anchor="mm")


def arrow(d, a, b, label=""):
    d.line([a, b], fill=DIM, width=4)
    import math
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    for s in (2.6, -2.6):
        d.line([b, (b[0] + 22 * math.cos(ang + s), b[1] + 22 * math.sin(ang + s))], fill=DIM, width=4)
    if label:
        d.text(((a[0] + b[0]) // 2, (a[1] + b[1]) // 2 - 22), label, font=SANS(22), fill=DIM, anchor="mm")


def architecture():
    im, d = canvas("Architecture", "1 / 7")
    box(d, (60, 140, 520, 330), "OpenClaw", ["personal agent (CLI/chat)", "skill: helios-kb", "tool: exec"], ORANGE)
    box(d, (730, 140, 1190, 330), "kb.cmd / FastAPI", ["python -m kgrag.cli ask", "--json"], FG)
    box(d, (1400, 140, 1860, 330), "Lemonade Server", ["Qwen3-4B (chat, tools)", "nomic-embed (vectors)", "Kokoro (TTS)"], GREEN)
    box(d, (560, 430, 1360, 700), "LangGraph agent", ["router → retrieve → grade", "rewrite & retry (max 2) → generate",
                                                     "verify: hallucination check, regenerate once"], ACC)
    box(d, (120, 800, 620, 1010), "ChromaDB", ["chunks · entities ·", "community reports"], YEL)
    box(d, (710, 800, 1210, 1010), "Knowledge graph", ["NetworkX · LLM-extracted", "entities & relations"], YEL)
    box(d, (1300, 800, 1800, 1010), "GraphRAG", ["local search (multi-hop)", "global search (communities)"], YEL)
    arrow(d, (520, 235), (730, 235), "exec")
    arrow(d, (960, 330), (960, 430))
    arrow(d, (1360, 520), (1600, 330))
    d.text((1640, 420), "LLM + embeddings", font=SANS(22), fill=DIM)
    arrow(d, (800, 700), (400, 800))
    arrow(d, (960, 700), (960, 800))
    arrow(d, (1120, 700), (1520, 800))
    d.line([(290, 140), (290, 105), (1630, 105)], fill=ORANGE, width=3)
    arrow(d, (1630, 105), (1630, 140))
    d.text((960, 90), "OpenClaw's own LLM: lemonade/Qwen3-4B-GGUF", font=SANS(22), fill=ORANGE, anchor="mm")
    return im


def image_slide(path: Path, title: str, step: str):
    im, d = canvas(title, step)
    g = Image.open(path).convert("RGB")
    g.thumbnail((W - 60, H - 100))
    im.paste(g, ((W - g.width) // 2, 80))
    return im


# ------------------------------------------------------------------ audio / encoding
def narrate(text: str, path: Path) -> float:
    if not path.exists():
        lm.tts(text, str(path))
    # Kokoro returns 32-bit float WAV, which the stdlib `wave` module can't parse; ask ffprobe.
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def encode_scene(idx: int, frames: list[Image.Image], audio: Path, dur: float) -> Path:
    sdir = BUILD / f"s{idx:02d}"
    sdir.mkdir(parents=True, exist_ok=True)
    per = dur / len(frames)
    lst = []
    for i, fr in enumerate(frames):
        p = sdir / f"f{i:04d}.png"
        fr.save(p)
        lst.append(f"file '{p.as_posix()}'\nduration {per:.4f}")
    lst.append(f"file '{(sdir / f'f{len(frames) - 1:04d}.png').as_posix()}'")
    (sdir / "list.txt").write_text("\n".join(lst), encoding="utf-8")
    out = BUILD / f"scene{idx:02d}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(sdir / "list.txt"),
                    "-i", str(audio), "-af", f"apad=whole_dur={dur:.3f}", "-t", f"{dur:.3f}",
                    "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                    "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", str(out)], check=True)
    return out


def read_lines(name: str) -> list[str]:
    return (RUNS / name).read_text(encoding="utf-8-sig").rstrip().splitlines()


# ------------------------------------------------------------------ scenes
def openclaw_lines() -> list[str]:
    j = json.loads((RUNS / "openclaw_q1.json").read_text(encoding="utf-8-sig"))
    meta, am = j["meta"], j["meta"]["agentMeta"]
    lines = ["# summary of the run's --json result (demo/runs/openclaw_q1.json)", "",
             "OpenClaw 2026.12.3  ·  agent=main  ·  runner=embedded (local)",
             f"provider={am['provider']}  model={am['model']}  credential=none  cost=${am['costUsd']}",
             "", "[skills] helios-kb  (workspace skill, ready)",
             f"[tools ] calls={meta['toolSummary']['calls']}  tools={','.join(meta['toolSummary']['tools'])}  "
             f"failures={meta['toolSummary']['failures']}",
             '[exec  ] "...\\kb.cmd" ask "..." --json   (helios-kb skill -> LangGraph agent)',
             "", "Assistant:"]
    for para in j["payloads"][0]["text"].replace("**", "").split("\n"):
        lines += textwrap.wrap(para, 110) or [""]
    lines += ["", f"[done] {meta['durationMs'] / 1000:.0f}s on-device · prompt tokens {am['promptTokens']} · "
                  f"stop={meta['stopReason']}"]
    return lines


INGEST_LOG = """# condensed log of the indexing run used for this demo
[1/5] 4 documents -> 8 chunks
[2/5] embedded 8 chunks into ChromaDB (nomic-embed-text-v1-GGUF)
      chunk 1/8 ... 8/8: Qwen3-4B extracts entities + relations as JSON
      merged alias 'Helios' -> 'Helios Robotics'
[3/5] knowledge graph: 26 nodes, 44 edges
      community 0: Atlas Platform Team and Incident (8 entities)
      community 1: Heron Arm and GreenLeaf Pilot (7 entities)
      community 2: Sparrow and Falcon Robots (6 entities)
      community 3: Helios Robotics and Bluewater Ventures (5 entities)
[4/5] 4 communities summarised
[5/5] saved graph + 26 entity vectors + 4 community vectors""".splitlines()

SCENES = [
    ("title", "This is an agentic rag and knowledge graph assistant. It combines OpenClaw, Lemonade, LangGraph, "
              "Graph rag and a vector database, and every model runs locally on this PC through Lemonade."),
    ("arch", "OpenClaw is the user-facing agent. Its helios K B skill calls our LangGraph agent through the exec tool. "
             "The agent routes each question, retrieves from Chroma D B and the knowledge graph, grades the context, "
             "rewrites the query if needed, then writes and verifies a grounded answer. Lemonade serves the Qwen 3 "
             "chat model and the nomic embedding model."),
    ("ingest", "Indexing works like Microsoft's Graph rag. Documents are chunked and embedded into Chroma. Then the "
               "local model extracts entities and relationships from each chunk, aliases are merged, communities "
               "are detected, and each community gets an L L M written report."),
    ("graph", "Here is the resulting knowledge graph: twenty six entities and forty four relationships, "
              "coloured by community."),
    ("local", "First, a multi-hop question. The router picks graph local search. The seeds include incident H X 17, "
              "and the graph walk links it to Wei Zhang, and then to Raj Patel. The answer is graded, generated "
              "with citations, and verified as grounded."),
    ("global", "A broad question goes to global search. Instead of single passages, the agent reads the community "
               "reports and summarises themes across the whole knowledge base."),
    ("retry", "Now a question the knowledge base cannot answer. The grader marks the context insufficient, so the "
              "agent rewrites the query and widens to hybrid search, twice. Then it honestly says the stock price "
              "is not in the data, instead of making one up."),
    ("openclaw", "Finally, the same question through OpenClaw. OpenClaw runs on the local Qwen model from Lemonade, "
                 "loads the helios K B skill, calls exec once, and replies with the grounded answer. Total cost: "
                 "zero dollars, fully on device."),
    ("outro", "That's the demo: OpenClaw, Lemonade, LangGraph, Graph rag and Chroma D B, working together as one "
              "local, agentic knowledge assistant."),
]


def build():
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")
    BUILD.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, (key, text) in enumerate(SCENES):
        wav = BUILD / f"n{i:02d}_{key}.wav"
        dur = narrate(text, wav) + 1.2
        if key == "title":
            frames = [title_card()]
        elif key == "arch":
            frames = [architecture()]
        elif key == "ingest":
            frames = terminal_frames(INGEST_LOG, "GraphRAG indexing", "2 / 7", 24, "kb.cmd ingest")
        elif key == "graph":
            frames = [image_slide(RUNS / "graph.png", "Knowledge graph (communities by colour)", "3 / 7")]
        elif key == "local":
            frames = terminal_frames(read_lines("q_local.txt"), "Multi-hop question → GraphRAG local search",
                                     "4 / 7", 40, 'kb.cmd ask "Which team fixed incident HX-17, ..."')
        elif key == "global":
            frames = terminal_frames(read_lines("q_global.txt"), "Broad question → GraphRAG global search",
                                     "5 / 7", 30, 'kb.cmd ask "What are the main themes ..."')
        elif key == "retry":
            frames = terminal_frames(read_lines("q_retry.txt"), "Self-correction: grade → rewrite → retry",
                                     "6 / 7", 45, 'kb.cmd ask "What is the stock price of Helios Robotics?"')
        elif key == "openclaw":
            frames = terminal_frames(openclaw_lines(), "OpenClaw agent + helios-kb skill (on Lemonade)", "7 / 7",
                                     30, 'openclaw agent --agent main --local --message "Which team fixed HX-17 ..."')
        else:
            frames = [slide("Summary", [
                "OpenClaw: agent front-end, calls the knowledge base through a skill + exec",
                "Lemonade: local Qwen3-4B, nomic-embed and Kokoro TTS (this narration)",
                "LangGraph: route, retrieve, grade, rewrite, generate, verify",
                "GraphRAG: entity graph, communities, local and global search",
                "ChromaDB: vectors for chunks, entities and community reports"], "", "Agentic GraphRAG, fully local")]
        clips.append(encode_scene(i, frames, wav, dur))
        print(f"scene {i} {key}: {dur:.1f}s")
    lst = BUILD / "scenes.txt"
    lst.write_text("\n".join(f"file '{c.as_posix()}'" for c in clips), encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(OUT)], check=True)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
