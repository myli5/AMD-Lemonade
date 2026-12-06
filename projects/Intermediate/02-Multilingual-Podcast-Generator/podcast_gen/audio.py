"""Text-to-speech rendering (Lemonade/Kokoro) and mixing/mastering (FFmpeg)."""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .languages import Language
from .lemonade import Lemonade
from .script import Script

RATE = 24000          # Kokoro's native sample rate
LEAD_IN = 0.4         # seconds of silence at the start of the voice track
CHUNK_GAP = 0.12      # between sentence chunks of one turn
SAME_SPEAKER_GAP = 0.3
TURN_GAP = 0.45       # when the speaker changes
SEGMENT_GAP = 1.1     # between segments / chapters
MAX_CHUNK_CHARS = 280


@dataclass
class Cue:
    start: float
    end: float
    speaker: str
    text: str


@dataclass
class Timeline:
    duration: float
    cues: list[Cue]
    chapters: list[tuple[float, str]]


# --------------------------------------------------------------------------
# FFmpeg helpers
# --------------------------------------------------------------------------
def ffmpeg_path() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("FFmpeg not found on PATH. Install it (e.g. `winget install Gyan.FFmpeg`).")
    return exe


def run_ffmpeg(args: list[str]) -> None:
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()[-1500:]
        raise RuntimeError(f"FFmpeg failed ({proc.returncode}):\n{err}")


def to_pcm16(src: Path, dst: Path) -> None:
    """Normalise any TTS output to mono 16-bit PCM WAV at RATE."""
    run_ffmpeg(["-i", str(src), "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(dst)])


def split_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split long turns at sentence boundaries so TTS stays stable."""
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?。！？।])\s*", text)
    chunks, cur = [], ""
    for s in filter(None, (s.strip() for s in sentences)):
        if cur and len(cur) + len(s) + 1 > limit:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    return chunks


# --------------------------------------------------------------------------
# Voice track
# --------------------------------------------------------------------------
class VoiceRenderer:
    def __init__(self, llm: Lemonade, tts_model: str, cache_dir: Path,
                 log: Callable[[str], None] = print):
        self.llm = llm
        self.tts_model = tts_model
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log = log

    def clip(self, text: str, voice: str, speed: float) -> Path:
        key = hashlib.sha1(f"{self.tts_model}|{voice}|{speed}|{text}".encode("utf-8")).hexdigest()[:20]
        out = self.cache_dir / f"{key}.wav"
        if out.exists() and out.stat().st_size > 44:
            return out
        raw = self.cache_dir / f"{key}.raw.wav"
        raw.write_bytes(self.llm.speech(text, voice=voice, model=self.tts_model, speed=speed))
        try:
            to_pcm16(raw, out)
        finally:
            raw.unlink(missing_ok=True)
        return out

    def render(self, script: Script, lang: Language, voices: tuple[str, str], out_wav: Path) -> Timeline:
        voice_for = {"A": (voices[0], lang.speeds[0]), "B": (voices[1], lang.speeds[1])}
        total = len(script.lines)
        done = 0
        cues: list[Cue] = []
        chapters: list[tuple[float, str]] = []
        silence = lambda sec: b"\x00\x00" * int(RATE * sec)

        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            t = 0.0

            def write(frames: bytes) -> None:
                nonlocal t
                w.writeframes(frames)
                t += len(frames) / 2 / RATE

            write(silence(LEAD_IN))
            prev_speaker = None
            for si, seg in enumerate(script.segments):
                if si > 0:
                    write(silence(SEGMENT_GAP))
                    prev_speaker = None
                chapters.append((t, seg.title))
                for line in seg.lines:
                    if prev_speaker is not None:
                        write(silence(TURN_GAP if line.speaker != prev_speaker else SAME_SPEAKER_GAP))
                    voice, speed = voice_for[line.speaker]
                    start = t
                    for ci, chunk in enumerate(split_text(line.text)):
                        if ci:
                            write(silence(CHUNK_GAP))
                        with wave.open(str(self.clip(chunk, voice, speed)), "rb") as c:
                            write(c.readframes(c.getnframes()))
                    cues.append(Cue(start, t, script.hosts[line.speaker], line.text))
                    prev_speaker = line.speaker
                    done += 1
                    if done % 10 == 0 or done == total:
                        self.log(f"  [{lang.code}] voiced {done}/{total} lines")
            write(silence(0.6))
        return Timeline(duration=t, cues=cues, chapters=chapters)


# --------------------------------------------------------------------------
# Mastering
# --------------------------------------------------------------------------
def _meta_escape(value: str) -> str:
    return re.sub(r"([=;#\\\n])", r"\\\1", value)


def write_ffmetadata(path: Path, title: str, chapters: list[tuple[float, str]], end: float,
                     offset: float) -> None:
    rows = [";FFMETADATA1", f"title={_meta_escape(title)}"]
    for i, (start, name) in enumerate(chapters):
        stop = chapters[i + 1][0] if i + 1 < len(chapters) else end
        rows += ["[CHAPTER]", "TIMEBASE=1/1000",
                 f"START={int((start + offset) * 1000)}", f"END={int((stop + offset) * 1000)}",
                 f"title={_meta_escape(name)}"]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


CODECS = {
    "mp3": ["-c:a", "libmp3lame", "-b:a", "160k", "-id3v2_version", "3"],
    "m4a": ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart"],
    "wav": ["-c:a", "pcm_s16le"],
}


def master(voice_wav: Path, out_path: Path, *, timeline: Timeline, title: str, artist: str,
           lang: Language, music: Path | None = None, music_volume: float = 0.18,
           intro: float = 4.0, outro: float = 5.0) -> float:
    """Mix optional ducked background music, loudness-normalise and encode with chapters.

    Returns the offset (seconds) at which the voice track starts in the final file.
    """
    fmt = out_path.suffix.lstrip(".").lower()
    if fmt not in CODECS:
        raise ValueError(f"Unsupported output format: {fmt}")
    offset = intro if music else 0.0
    end = timeline.duration
    meta = out_path.with_suffix(".ffmeta.txt")
    write_ffmetadata(meta, title, timeline.chapters, end, offset)

    loudnorm = "loudnorm=I=-16:TP=-1.5:LRA=11"
    fmt_stereo = "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
    args = ["-i", str(voice_wav)]
    if music:
        total = intro + end + outro
        ms = int(intro * 1000)
        args += ["-stream_loop", "-1", "-i", str(music)]
        graph = (
            f"[0:a]{fmt_stereo},adelay={ms}|{ms},apad=whole_dur={total:.3f}[v];"
            f"[v]asplit=2[vmix][vkey];"
            f"[1:a]{fmt_stereo},atrim=0:{total:.3f},asetpts=PTS-STARTPTS,volume={music_volume},"
            f"afade=t=in:d=1.5,afade=t=out:st={max(0.0, total - 4):.3f}:d=4[m];"
            f"[m][vkey]sidechaincompress=threshold=0.015:ratio=10:attack=15:release=600[duck];"
            f"[vmix][duck]amix=inputs=2:duration=first:normalize=0,{loudnorm},aresample=44100[out]"
        )
        meta_index = 2
    else:
        graph = f"[0:a]{fmt_stereo},{loudnorm},aresample=44100[out]"
        meta_index = 1
    args += ["-i", str(meta), "-filter_complex", graph, "-map", "[out]",
             "-map_metadata", str(meta_index), "-map_chapters", str(meta_index),
             "-metadata", f"title={title}", "-metadata", f"artist={artist}",
             "-metadata", f"album={artist}", "-metadata", "genre=Podcast",
             "-metadata", f"language={lang.iso639_2}",
             *CODECS[fmt], str(out_path)]
    try:
        run_ffmpeg(args)
    finally:
        meta.unlink(missing_ok=True)
    return offset


# --------------------------------------------------------------------------
# Subtitles
# --------------------------------------------------------------------------
def _ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(path: Path, timeline: Timeline, offset: float) -> None:
    rows = []
    for i, cue in enumerate(timeline.cues, 1):
        rows += [str(i), f"{_ts(cue.start + offset)} --> {_ts(cue.end + offset)}",
                 f"{cue.speaker}: {cue.text}", ""]
    path.write_text("\n".join(rows), encoding="utf-8")
