"""Turn slides + narration into video with ffmpeg (no animation library needed).

Each narrated segment becomes one clip: its slide frames held on screen for the length of the spoken
line (fading in and out), over the Lemonade/Kokoro audio. Clips share identical encoding settings, so
they are joined losslessly with ffmpeg's concat demuxer.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image

FPS = 30
LEAD, TAIL, FADE = 0.3, 0.55, 0.25   # silence before / after each line, fade length (seconds)


def _ffmpeg(*args: str):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH")
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def clip(frames: list[tuple[Image.Image, float | None]], audio: Path | None, speech: float, out: Path) -> float:
    """Render one clip.

    frames: (image, seconds) pairs; seconds=None means "the rest of the clip" (use it on the last frame).
    audio:  narration WAV (or None for a silent clip of `speech` seconds).
    Returns the clip duration.
    """
    total = LEAD + speech + TAIL
    work = out.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    fixed = sum(s for _, s in frames if s is not None)
    listing = []
    for i, (img, secs) in enumerate(frames):
        png = work / f"f{i}.png"
        img.save(png)
        listing += [f"file '{png.resolve().as_posix()}'", f"duration {secs if secs is not None else max(0.5, total - fixed):.3f}"]
    listing.append(listing[-2])  # concat demuxer: repeat the last file so its duration is honoured
    (work / "frames.txt").write_text("\n".join(listing) + "\n", encoding="utf-8")

    audio_in = ["-i", str(audio)] if audio else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    delay = int(LEAD * 1000)
    graph = (f"[0:v]fps={FPS},format=yuv420p,fade=t=in:st=0:d={FADE},fade=t=out:st={total - FADE:.3f}:d={FADE}[v];"
             f"[1:a]aresample=48000,aformat=channel_layouts=stereo,adelay={delay}|{delay},apad,atrim=0:{total:.3f}[a]")
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(work / "frames.txt"), *audio_in,
            "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}",
            "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage", "-crf", "20", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", str(out))
    return total


def join(clips: list[Path], out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in clips), encoding="utf-8")
    _ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out))
    listing.unlink()
