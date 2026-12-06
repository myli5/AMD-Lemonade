"""Narrated walkthrough of the notebook series, start to finish.

    python tour.py               # run all notebooks, build + voice the tour, render, append the explainer
    python tour.py --no-exec     # reuse the outputs already saved in the notebooks

Cells whose metadata has a "tour" entry are shown in the video, with their real code and outputs from
the executed notebook; the entry's "narration" is spoken by Kokoro through Lemonade Server. Slides are
drawn with Pillow (slides.py) and assembled with ffmpeg (video.py).
Result: demo/ln-ml_walkthrough.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import sys
from pathlib import Path

import nbformat

import build_story
import explainer
import lemonade
import slides
import video

ROOT = Path(__file__).parent
NB_DIR = ROOT / "notebooks"
BUILD = ROOT / "build"
ASSETS = BUILD / "tour_assets"
AUDIO = BUILD / "tour_audio"
CLIPS = BUILD / "tour_clips"
OUT = ROOT / "demo" / "ln-ml_walkthrough.mp4"

# Segments that are not in a notebook ---------------------------------------------------------
INTRO = ("This is a start to finish walkthrough of the L N M L project: a small machine learning demo where every "
         "model, for text, embeddings, speech and images, runs locally on Lemonade Server.")
MAP = ("Here is the project. A handful of Python modules do the work, six numbered notebooks walk through it in "
       "order, and the README lists every command. We'll open each notebook in turn.")
RESOURCES = ("If you want to go further, these are the resources behind each piece: Lemonade Server, the four models "
             "it serves here, and a classic tutorial on principal component analysis.")
OUTRO = ("That's the whole journey, from checking the server to a finished, narrated video. "
         "Here is the final result, generated end to end by the project.")
MAP_ROWS = [
    ("ln-ml/", ""),
    ("├─ lemonade.py", "Lemonade Server client"),
    ("├─ build_story.py", "data · embeddings · PCA · LLM · TTS"),
    ("├─ slides.py", "draws every slide (Pillow)"),
    ("├─ video.py", "slides + narration → video (ffmpeg)"),
    ("├─ explainer.py", "the embedding explainer video"),
    ("├─ main.py", "one-command pipeline"),
    ("├─ tour.py", "this walkthrough"),
    ("├─ notebooks/", ""),
]
RESOURCE_LIST = [
    ("Lemonade Server", "lemonade-server.ai  ·  github.com/lemonade-sdk/lemonade"),
    ("nomic-embed-text-v1", "huggingface.co/nomic-ai/nomic-embed-text-v1"),
    ("Qwen3-4B", "huggingface.co/Qwen/Qwen3-4B"),
    ("Kokoro TTS", "huggingface.co/hexgrad/Kokoro-82M"),
    ("SD-Turbo", "huggingface.co/stabilityai/sd-turbo"),
    ("PCA tutorial", "Shlens, A Tutorial on PCA  ·  arXiv:1404.1100"),
    ("This project", "README.md  ·  notebooks/  ·  main.py  ·  tour.py"),
]


def log(msg: str):
    print(msg, flush=True)


# 1. Execute ------------------------------------------------------------------------------------
def execute_notebooks(paths: list[Path]):
    from nbclient import NotebookClient

    if sys.platform == "win32":  # pyzmq + asyncio on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    for p in paths:
        log(f"  running {p.name} ...")
        nb = nbformat.read(p, as_version=4)
        NotebookClient(nb, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbformat.write(nb, p)


# 2. Extract -----------------------------------------------------------------------------------
def cell_output(cell, stem: str, idx: int) -> dict | None:
    texts = []
    for out in cell.get("outputs", []):
        if out["output_type"] == "error":
            raise RuntimeError(f"{stem} cell {idx} raised {out['ename']}: {out['evalue']}")
        data = out.get("data", {})
        if "image/png" in data:
            path = ASSETS / f"{stem}_{idx}.png"
            path.write_bytes(base64.b64decode(data["image/png"]))
            return {"type": "image", "path": str(path.resolve())}
        if out["output_type"] == "stream":
            texts.append(out["text"])
        elif "text/plain" in data and "IPython.lib.display.Audio" not in data["text/plain"]:
            texts.append(data["text/plain"])
    text = "".join(texts).rstrip()
    return {"type": "text", "text": text} if text else None


def plain_markdown(md: str) -> str:
    import re
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)
    return re.sub(r"[*`]", "", md)


def extract(paths: list[Path]) -> list[dict]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    chips = [nbformat.read(p, as_version=4).metadata.get("tour", {}).get("short", p.stem) for p in paths]
    rows = MAP_ROWS + [(f"│   {'└' if i == len(paths) - 1 else '├'}─ {p.name}", "") for i, p in enumerate(paths)]
    rows += [("└─ README.md", "commands + config")]
    segs = [{"kind": "title", "text": INTRO}, {"kind": "map", "text": MAP, "rows": rows}]
    for n, p in enumerate(paths):
        nb = nbformat.read(p, as_version=4)
        for idx, cell in enumerate(nb.cells):
            tour = cell.metadata.get("tour")
            if not tour:
                continue
            base = {"nb": p.name, "nb_index": n, "chips": chips, "text": tour["narration"]}
            if tour.get("intro"):
                lines = cell.source.splitlines()
                title = lines[0].lstrip("# ").split("·", 1)[-1].strip()
                body = plain_markdown(" ".join(l.strip() for l in lines[1:] if l.strip()))
                segs.append({**base, "kind": "nb_intro", "title": title, "body": body})
            else:
                segs.append({**base, "kind": "cell", "code": cell.source,
                             "exec_count": cell.get("execution_count"),
                             "output": cell_output(cell, p.stem, idx)})
    segs.append({"kind": "resources", "text": RESOURCES})
    segs.append({"kind": "outro", "text": OUTRO})
    return segs


# 3. Voice -------------------------------------------------------------------------------------
def voice(segs: list[dict]):
    AUDIO.mkdir(parents=True, exist_ok=True)
    key = f"{lemonade.TTS_MODEL}|{lemonade.TTS_VOICE}|"
    for i, s in enumerate(segs):
        wav = AUDIO / (hashlib.sha1((key + s["text"]).encode()).hexdigest()[:12] + ".wav")
        if not wav.exists():
            lemonade.speak(s["text"], wav)
        s["audio"] = wav
        s["duration"] = build_story.wav_duration(wav)
        log(f"  [{i + 1:2}/{len(segs)}] {s['duration']:5.1f}s  {s['kind']:<9} {s.get('nb', '')}")


# 4. Slides --------------------------------------------------------------------------------------
def frames_for(seg: dict, art: Path | None) -> list[tuple]:
    k, text = seg["kind"], seg["text"]
    if k == "title":
        return [(slides.title_slide("ln-ml", "Local machine learning with Lemonade Server",
                                    "notebook walkthrough · start to finish", text, art), None)]
    if k == "map":
        return [(slides.map_slide(seg["rows"], text), None)]
    if k == "nb_intro":
        return [(slides.nb_intro_slide(seg["chips"], seg["nb_index"], seg["title"], f"notebooks/{seg['nb']}",
                                       seg["body"], text), None)]
    if k == "cell":
        n = seg["exec_count"]
        label = f"In [{n if n is not None else ' '}]   {seg['nb']}"
        frames = slides.cell_slides(seg["chips"], seg["nb_index"], label, seg["code"], seg["output"], text)
        if len(frames) == 1:
            return [(frames[0], None)]
        return [(frames[0], video.LEAD + min(2.2, 0.3 * seg["duration"])), (frames[1], None)]
    if k == "resources":
        return [(slides.resources_slide(RESOURCE_LIST, text), None)]
    if k == "outro":
        return [(slides.card_slide("Final result →", "the embedding explainer, generated by python main.py",
                                   text), None)]
    raise ValueError(k)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-exec", action="store_true", help="reuse outputs saved in the notebooks")
    ap.add_argument("--no-final", action="store_true", help="don't append the explainer video")
    args = ap.parse_args()

    paths = sorted(NB_DIR.glob("[0-9][0-9]_*.ipynb"))
    if not paths:
        print("error: no notebooks found in notebooks/", file=sys.stderr)
        return 1
    try:
        lemonade.health()
    except lemonade.LemonadeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if not args.no_exec:
        log(f"1/5  Executing {len(paths)} notebooks (notebook 06 also builds the explainer) ...")
        execute_notebooks(paths)
    else:
        log("1/5  Using saved notebook outputs.")
    log("2/5  Extracting tour cells ...")
    segs = extract(paths)
    log(f"3/5  Voicing {len(segs)} segments with {lemonade.TTS_MODEL} ...")
    voice(segs)

    log("4/5  Drawing slides and encoding clips ...")
    art = explainer.ensure_art(log)
    CLIPS.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, seg in enumerate(segs):
        out = CLIPS / f"{i:02d}_{seg['kind']}.mp4"
        video.clip(frames_for(seg, art), seg["audio"], seg["duration"], out)
        clips.append(out)
    if not args.no_final:
        story = BUILD / "story.json"
        if not story.exists():
            print("error: build/story.json missing; run `python main.py` first.", file=sys.stderr)
            return 1
        log("     rendering the explainer ...")
        clips += explainer.render(story, log)[1]

    log("5/5  Joining clips ...")
    video.join(clips, OUT)
    log(f"\nDone: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
