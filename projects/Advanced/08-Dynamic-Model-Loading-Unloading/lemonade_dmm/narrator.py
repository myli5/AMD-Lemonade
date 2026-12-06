"""Narration via Lemonade's own text-to-speech endpoint (Kokoro)."""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

from .client import LemonadeClient


class Narrator:
    def __init__(self, client: LemonadeClient, out_dir: Path, voice: str = "af_heart",
                 model: str = "kokoro-v1", play: bool = True):
        self.client, self.voice, self.model, self.play = client, voice, model, play
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def say(self, text: str, name: str) -> tuple[Path, float]:
        raw = self.out_dir / f"{name}.raw.wav"
        path = self.out_dir / f"{name}.wav"
        raw.write_bytes(self.client.speech(text, model=self.model, voice=self.voice, fmt="wav"))
        # Kokoro returns 32-bit float WAV; normalise to 16-bit PCM, 24 kHz mono for playback/concat.
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", "24000",
                        "-c:a", "pcm_s16le", str(path)], check=True)
        raw.unlink()
        with wave.open(str(path)) as w:
            duration = w.getnframes() / w.getframerate()
        if self.play:
            try:
                import winsound
                winsound.PlaySound(str(path), winsound.SND_FILENAME)
            except ImportError:  # non-Windows: just keep the clip
                pass
        return path, duration
