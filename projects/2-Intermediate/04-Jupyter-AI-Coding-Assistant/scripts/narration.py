"""Voice-over for the demo recording: script, offline text-to-speech, and audio muxing.

Speech is synthesized locally, so no text is sent to an online service:
- "kokoro" (default): Kokoro-82M neural TTS via kokoro-onnx; natural-sounding.
  Model files go in .models/ (kokoro-v1.0.onnx, voices-v1.0.bin from the kokoro-onnx releases).
- "windows": the built-in System.Speech voices (robotic, but needs nothing extra).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / ".models"
KOKORO_MODEL = MODELS / "kokoro-v1.0.onnx"
KOKORO_VOICES = MODELS / "voices-v1.0.bin"
DEFAULT_KOKORO_VOICE = "af_heart"

# key -> spoken line. Keys are referenced by record_demo.py at the matching moment in the video.
# Some words are spelled the way they sound so the TTS says them right:
# "Jupiter Lab" (JOO-pih-ter, not JUP-eye-ter), "Kwen" for Qwen, "rock-em" for ROCm.
SCRIPT: dict[str, str] = {
    "intro": ("Hi! This is a local AI coding assistant for Jupiter Lab. "
              "A Kwen Coder model runs on Lemonade Server, right on your own machine, "
              "and any code you approve runs with PyTorch on AMD rock-em. "
              "Quick note: this recording uses the offline mock backend, so the answers are canned."),
    "setup": ("Let's start by loading the extension and spinning up the assistant API. "
              "The status check tells us which backend, model, and GPU we're working with."),
    "explain": ("Here's a pairwise distance function that's slow on purpose. "
                "Let's ask the assistant to explain it. It looks at the cell along with the rest of the notebook, "
                "and walks us through what the code does."),
    "optimize": ("Now let's ask it to optimize. It suggests a vectorized PyTorch version... "
                 "but nothing runs yet. You stay in control."),
    "approve": "That looks right, so I'll click Approve and Run. It runs in the kernel, and on the GPU if there is one.",
    "timing": "Same result... and it's hundreds of times faster.",
    "debug": ("Next up, a cell with a bug. The assistant reads the traceback, spots the typo, and suggests a fix. "
              "This time, I'll approve it from code, with the AI run command."),
    "generate": ("You can also just describe what you want. Here, I'm asking for a matrix multiply benchmark, "
                 "on the GPU and the CPU. One click to approve, and there are the numbers."),
    "panel": ("Prefer point and click? The assistant panel lives in the right sidebar. "
              "Pick a cell, choose an action, and ask."),
    "panel_approve": "Then review the proposal, and approve it right from the panel.",
    "metrics": ("And finally, every request shows up in Prometheus metrics, ready for a Grafana dashboard. "
                "That's it! A coding assistant that's local, private, and always under your control."),
}

_PS_TTS = r"""
param([string]$JobFile, [string]$Voice, [int]$Rate)
Add-Type -AssemblyName System.Speech
$jobs = Get-Content -Raw -Encoding UTF8 $JobFile | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($Voice) { try { $s.SelectVoice($Voice) } catch { } }
$s.Rate = $Rate
foreach ($j in $jobs) {
  $s.SetOutputToWaveFile($j.path)
  $s.Speak($j.text)
}
$s.SetOutputToNull()
$s.Dispose()
"""


def kokoro_available() -> bool:
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        return False
    return KOKORO_MODEL.exists() and KOKORO_VOICES.exists()


def synthesize(lines: dict[str, str], outdir: Path, voice: str | None = None, engine: str = "auto",
               speed: float = 1.0) -> dict[str, Path]:
    """Write one 16-bit WAV per line into outdir. Returns key -> path."""
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {k: outdir / f"{k}.wav" for k in lines}
    if engine == "auto":
        engine = "kokoro" if kokoro_available() else ("windows" if os.name == "nt" else "system")

    if engine == "kokoro":
        import soundfile as sf
        from kokoro_onnx import Kokoro

        tts = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
        for k, text in lines.items():
            samples, rate = tts.create(text, voice=voice or DEFAULT_KOKORO_VOICE, speed=speed, lang="en-us")
            sf.write(paths[k], samples, rate, subtype="PCM_16")
    elif engine == "windows":
        ps1, job = outdir / "tts.ps1", outdir / "jobs.json"
        ps1.write_text(_PS_TTS, encoding="utf-8")
        job.write_text(json.dumps([{"path": str(paths[k]), "text": t} for k, t in lines.items()]), encoding="utf-8")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1),
                        "-JobFile", str(job), "-Voice", voice or "Microsoft Zira Desktop", "-Rate", "0"], check=True)
    elif shutil.which("espeak-ng"):
        for k, t in lines.items():
            subprocess.run(["espeak-ng", "-v", "en-us", "-s", "165", "-w", str(paths[k]), t], check=True)
    elif sys.platform == "darwin":
        for k, t in lines.items():
            subprocess.run(["say", "-o", str(paths[k]), "--data-format=LEI16@22050", t], check=True)
    else:
        raise RuntimeError("No offline text-to-speech engine found (install kokoro-onnx + model files).")
    return paths


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


@dataclass
class Narrator:
    """Tracks when each line starts relative to the video, and keeps lines from overlapping.

    say(key) waits until the previous line has finished, notes the start time, and returns.
    The browser keeps working while the line "plays"; the audio is mixed in afterwards.
    """

    clips: dict[str, Path]
    gap: float = 0.4
    t0: float = 0.0
    cues: list[tuple[float, Path]] = field(default_factory=list)
    _busy_until: float = 0.0

    def start(self) -> None:
        self.t0 = time.monotonic()

    def say(self, key: str) -> None:
        now = time.monotonic()
        if now < self._busy_until:
            time.sleep(self._busy_until - now)
        start = time.monotonic()
        clip = self.clips[key]
        self.cues.append((start - self.t0, clip))
        self._busy_until = start + wav_seconds(clip) + self.gap

    def finish(self, tail: float = 1.5) -> None:
        """Wait for the last line to end, plus a short tail."""
        remaining = self._busy_until - time.monotonic()
        time.sleep(max(remaining, 0) + tail)


def mux(video: Path, cues: list[tuple[float, Path]], out: Path, ffmpeg: str,
        video_args: list[str] | None = None) -> None:
    """Encode video to H.264 MP4 with the narration clips placed at their cue times."""
    args = [ffmpeg, "-y", "-loglevel", "error", "-i", str(video)]
    for _, clip in cues:
        args += ["-i", str(clip)]
    parts = []
    for i, (t, _) in enumerate(cues, start=1):
        ms = max(int(t * 1000), 0)
        parts.append(f"[{i}:a]aresample=44100,adelay={ms}:all=1[a{i}]")
    mix_inputs = "".join(f"[a{i}]" for i in range(1, len(cues) + 1))
    parts.append(f"{mix_inputs}amix=inputs={len(cues)}:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100,apad[aout]")
    args += ["-filter_complex", ";".join(parts), "-map", "0:v", "-map", "[aout]",
             *(video_args or ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23"]),
             "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(out)]
    subprocess.run(args, check=True)
