"""Narrate (Kokoro TTS via Lemonade, local) and assemble the final demo video with ffmpeg.

Inputs (from record_demo.py): build/recording.webm, build/marks.json, build/slide_*.png
Output: output/rocm_multimodal_rag_demo.mp4 (+ .srt)
"""
from __future__ import annotations

import json
import re
import subprocess
import wave
from pathlib import Path

import requests

HERE = Path(__file__).parent
BUILD, OUT = HERE / "build", HERE / "output"
LEMONADE = "http://127.0.0.1:13305/api/v1"
VOICE = "af_heart"
FPS, SIZE = 30, (1920, 1080)
LEAD, TAIL = 0.35, 0.8  # silence before / after each narration line (s)

# Spoken forms for TTS only (subtitles keep the written form)
PRONOUNCE = {
    r"gfx1151": "G F X eleven fifty-one", r"ROCm": "Rock M", r"FastAPI": "Fast A P I", r"Qdrant": "Quadrant",
    r"Qwen3 4B": "Qwen 3, 4 B", r"EasyOCR": "Easy O C R", r"OCR": "O C R", r"PDF": "P D F", r"GPU": "G P U",
    r"LLM": "L L M", r"CLIP": "Clip", r"BLIP": "Blip", r"AMD": "A M D", r"8060S": "eighty sixty S",
    r"Ryzen AI Max": "Ryzen A I Max", r"Ryzen AI": "Ryzen A I", r"\bAI\b": "A I", r"Streamlit": "Streamlit",
}


def narration(m: dict) -> list[dict]:
    """Scene list. Recorded scenes reference marks; slides reference PNGs."""
    h = m["health"]["rocm_worker"]
    lat = [a["latency_s"] for a in m["answers"]]
    return [
        {"id": "title", "slide": "title",
         "text": "This is a start-to-finish demo of a fully local, multimodal AI assistant. It runs on a single AMD "
                 "Ryzen AI Max machine with a Radeon 8060S GPU. No cloud services are involved."},
        {"id": "arch", "slide": "arch",
         "text": "Here is the stack. A Streamlit interface talks to a FastAPI backend, where a LangGraph agent "
                 "orchestrates the work and selects tools. PyTorch models for OCR, vision and embeddings run in the "
                 "ROCm worker. Lemonade serves the local language model, Qwen3 4B, for reasoning and tool calling. "
                 "Qdrant stores the document and image embeddings, and the Radeon GPU accelerates all of it."},
        {"id": "gpu", "slide": "gpu",
         "text": f"First, a system check. PyTorch sees the Radeon 8060S through ROCm, with the gfx1151 architecture "
                 f"and {round(h['total_memory_gb'])} gigabytes of GPU memory. The worker has four models loaded on "
                 f"the GPU: a text embedder, CLIP, a BLIP image captioner, and EasyOCR."},
        {"id": "ui", "rec": ("ui", "upload"),
         "text": "This is the Streamlit interface. The sidebar shows live health for each component: the ROCm "
                 "worker, Lemonade, and Qdrant are all green."},
        {"id": "upload", "rec": ("upload", "processing"),
         "text": "Let's upload a twelve-page annual report from a fictional company. It mixes body text, financial "
                 "tables, charts, and a scanned letter that has no text layer at all."},
        {"id": "processing", "rec": ("processing", "q0"),
         "text": f"The backend sends the PDF to the ROCm worker in batches. On the GPU, the worker extracts text and "
                 f"tables, runs OCR on the scanned letter, captions and reads every chart, and creates CLIP and text "
                 f"embeddings. The whole report was indexed into Qdrant in about {round(m['ingest_s'])} seconds."},
        {"id": "q0", "rec": ("q0", "a0"),
         "text": "First, a question that needs a table: how did total revenue change, and which region grew fastest?"},
        {"id": "a0", "rec": ("a0", "q1"),
         "text": f"The answer arrives in about {round(lat[0])} seconds. Revenue grew twenty-nine percent, from 459.1 to "
                 "592.3 million dollars, and Asia-Pacific grew fastest, at 47.2 percent. The answer is cited, and "
                 "the sources panel shows exactly which passages and tables were used."},
        {"id": "q1", "rec": ("q1", "a1"),
         "text": "Next, a question about a chart: which quarter was strongest?"},
        {"id": "a1", "rec": ("a1", "q2"),
         "text": "Those numbers only exist as pixels inside a chart image. The worker read them with OCR, so the agent "
                 "can answer: the fourth quarter, with 169.4 million dollars. The sources include the chart thumbnails "
                 "found by CLIP image search."},
        {"id": "q2", "rec": ("q2", "a2"),
         "text": "Now the scanned page: what risks does the CEO mention in her letter?"},
        {"id": "a2", "rec": ("a2", "q3"),
         "text": "That letter was only an image, but OCR made it searchable. The answer names both risks, lithium "
                 "carbonate supply and European permitting delays, and the responses: a sodium-ion battery agreement "
                 "and a new permitting team in Madrid."},
        {"id": "q3", "rec": ("q3", "a3"),
         "text": "Finally, a request about one specific page."},
        {"id": "a3", "rec": ("a3", "end"),
         "text": "Because the question names a page, the LangGraph router sends it to the read page tool. The tool "
                 "call is shown under the answer. It pulls everything indexed for page seven, and the summary is "
                 "grounded in the operations table: data centers have the highest uptime, at 99.99 percent. "
                 "Charts remain the hardest part: OCR captures axis labels, not the "
                 "plotted line, which is why every answer links back to its sources."},
        {"id": "outro", "slide": "outro",
         "text": "That's the full loop: upload, GPU extraction and embedding, vector search, and grounded answers "
                 "with tool calling, all running locally on one AMD Ryzen AI machine."},
    ]


def check_answers(m: dict) -> None:
    """The narration states facts; make sure this recording's answers contain them."""
    expect = [["29", "592.3", "Asia-Pacific"], ["Q4|fourth", "169.4"], ["lithium", "Madrid"], ["read_page", "7|seven", "[Dd]ata centers.*99.99"]]
    for a, keys in zip(m["answers"], expect):
        missing = [k for k in keys if not re.search(k, a["answer"], re.I)]
        if missing:
            raise SystemExit(f"Answer to {a['question']!r} lacks {missing}; re-record or adjust narration.")


def spoken(text: str) -> str:
    for pat, rep in PRONOUNCE.items():
        text = re.sub(pat, rep, text)
    return text


def tts(text: str, path: Path) -> float:
    if not path.exists():
        r = requests.post(f"{LEMONADE}/audio/speech", timeout=300, json={
            "model": "kokoro-v1", "input": spoken(text), "voice": VOICE, "response_format": "wav"})
        r.raise_for_status()
        path.write_bytes(r.content)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def render_scene(sc: dict, marks: dict, audio: Path, dur: float, out: Path) -> None:
    W, H = SIZE
    a_filter = f"[1:a]adelay={int(LEAD * 1000)}:all=1,aresample=48000,apad[a]"
    enc = ["-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}", "-r", FPS, "-c:v", "libx264", "-preset", "medium",
           "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ac", "2", out]
    if "slide" in sc:
        v = f"[0:v]scale={W}:{H},fps={FPS},fade=in:st=0:d=0.4,fade=out:st={dur - 0.4:.3f}:d=0.4,format=yuv420p[v]"
        ff("-loop", 1, "-t", f"{dur:.3f}", "-i", BUILD / f"slide_{sc['slide']}.png", "-i", audio,
           "-filter_complex", f"{v};{a_filter}", *enc)
        return
    s0, s1 = marks[sc["rec"][0]], marks[sc["rec"][1]]
    seg = s1 - s0
    speed = max(seg / dur, 1.0)  # longer than narration -> speed up; shorter -> hold last frame
    hold = max(dur - seg / speed, 0) + 0.5
    v = (f"[0:v]setpts=(PTS-STARTPTS)/{speed:.4f},scale={W}:{H}:flags=lanczos,fps={FPS},"
         f"tpad=stop_mode=clone:stop_duration={hold:.3f},format=yuv420p[v]")
    ff("-ss", f"{s0:.3f}", "-t", f"{seg:.3f}", "-i", BUILD / "recording.webm", "-i", audio,
       "-filter_complex", f"{v};{a_filter}", *enc)


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def main():
    meta = json.loads((BUILD / "marks.json").read_text())
    marks = {m["scene"]: m["t"] for m in meta["marks"]}
    check_answers(meta)
    OUT.mkdir(exist_ok=True)
    scenes_dir = BUILD / "scenes"
    scenes_dir.mkdir(exist_ok=True)

    parts, srt, t = [], [], 0.0
    for i, sc in enumerate(narration(meta)):
        audio = scenes_dir / f"{i:02d}_{sc['id']}.wav"
        a_dur = tts(sc["text"], audio)
        dur = LEAD + a_dur + TAIL
        clip = scenes_dir / f"{i:02d}_{sc['id']}.mp4"
        render_scene(sc, marks, audio, dur, clip)
        parts.append(clip)
        # subtitles: split into sentences, time proportionally to length
        sentences = [s for s in re.split(r"(?<=[.?!:])\s+", sc["text"]) if s]
        total = sum(len(s) for s in sentences)
        st = t + LEAD
        for s in sentences:
            d = a_dur * len(s) / total
            srt.append((st, st + d, s))
            st += d
        print(f"{sc['id']:<11} audio {a_dur:5.1f}s  scene {dur:5.1f}s")
        t += dur

    concat = scenes_dir / "concat.txt"
    concat.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
    srt_path = OUT / "rocm_multimodal_rag_demo.srt"
    srt_path.write_text("".join(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{s}\n\n" for n, (a, b, s) in enumerate(srt, 1)),
                        encoding="utf-8")
    final = OUT / "rocm_multimodal_rag_demo.mp4"
    ff("-f", "concat", "-safe", 0, "-i", concat, "-i", srt_path, "-map", 0, "-map", 1, "-c", "copy",
       "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-movflags", "+faststart", final)
    print(f"\n{final}  ({t:.0f}s)")


if __name__ == "__main__":
    main()
