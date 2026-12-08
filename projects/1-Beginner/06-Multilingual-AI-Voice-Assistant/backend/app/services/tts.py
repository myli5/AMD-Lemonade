"""Speech synthesis: Coqui XTTS-v2 on PyTorch (ROCm or CPU), plus a synthetic voice for demos."""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass

import numpy as np

from ..audio import float_to_wav_bytes
from ..config import Settings, resolve_device
from ..languages import to_xtts_language

log = logging.getLogger(__name__)


@dataclass
class TTSResult:
    wav: bytes
    sample_rate: int
    seconds: float
    engine: str = ""


def clean_for_speech(text: str) -> str:
    """Strip markdown and other things that sound bad when read aloud."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[*_`#>|~]+", " ", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


class XTTSEngine:
    name = "xtts"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = resolve_device(settings.device)
        self._tts = None
        self._lock = threading.Lock()

    def load(self):
        if self._tts is None:
            with self._lock:
                if self._tts is None:
                    os.environ.setdefault("COQUI_TOS_AGREED", "1")
                    from TTS.api import TTS  # noqa: PLC0415  (coqui-tts)

                    log.info("Loading XTTS '%s' on %s", self.settings.xtts_model, self.device)
                    self._tts = TTS(self.settings.xtts_model).to(self.device)
        return self._tts

    def synthesize(self, text: str, language: str) -> TTSResult:
        tts = self.load()
        kwargs = {"text": clean_for_speech(text), "language": to_xtts_language(language)}
        if self.settings.xtts_speaker_wav:
            kwargs["speaker_wav"] = self.settings.xtts_speaker_wav  # voice cloning
        else:
            kwargs["speaker"] = self.settings.xtts_speaker
        with self._lock:  # the model is not thread-safe
            samples = np.asarray(tts.tts(**kwargs), dtype=np.float32)
        sr = int(getattr(tts.synthesizer, "output_sample_rate", 24000))
        return TTSResult(float_to_wav_bytes(samples, sr), sr, len(samples) / sr, self.name)


# One natural-sounding Piper voice per supported language (https://huggingface.co/rhasspy/piper-voices).
PIPER_VOICES: dict[str, str] = {
    "en": "en_US-amy-medium",
    "es": "es_ES-davefx-medium",
    "fr": "fr_FR-siwis-medium",
    "de": "de_DE-thorsten-medium",
    "it": "it_IT-paola-medium",
    "pt": "pt_BR-faber-medium",
    "pl": "pl_PL-gosia-medium",
    "tr": "tr_TR-dfki-medium",
    "ru": "ru_RU-irina-medium",
    "nl": "nl_NL-pim-medium",
    "cs": "cs_CZ-jirka-medium",
    "ar": "ar_JO-kareem-medium",
    "zh": "zh_CN-huayan-medium",
    "ja": "ja_JP-hi_fi_captain-medium",
    "hu": "hu_HU-anna-medium",
    "ko": "ko_KR-kss-medium",
    "hi": "hi_IN-priyamvada-medium",
}


class PiperTTS:
    """Lightweight, fully local multilingual TTS (ONNX, runs in real time on CPU).

    Voices (~60 MB each) are downloaded on first use into PIPER_VOICES_DIR.
    """

    name = "piper"

    def __init__(self, voices_dir: str, voices: dict[str, str] | None = None):
        self.voices_dir = voices_dir
        self.voices = PIPER_VOICES | (voices or {})
        self._loaded: dict[str, object] = {}
        self._lock = threading.Lock()

    def _voice(self, voice_name: str):
        with self._lock:
            if voice_name not in self._loaded:
                from piper_tts import PiperVoice  # noqa: PLC0415
                from piper_tts.download_voices import download_voice  # noqa: PLC0415

                from pathlib import Path  # noqa: PLC0415

                folder = Path(self.voices_dir)
                model = folder / f"{voice_name}.onnx"
                if not model.exists():
                    folder.mkdir(parents=True, exist_ok=True)
                    log.info("Downloading Piper voice %s", voice_name)
                    download_voice(voice_name, folder)
                self._loaded[voice_name] = PiperVoice.load(model)
            return self._loaded[voice_name]

    def load(self):
        return self._voice(self.voices["en"])

    def synthesize(self, text: str, language: str, voice: str | None = None) -> TTSResult:
        from ..languages import normalize  # noqa: PLC0415

        piper = self._voice(voice or self.voices.get(normalize(language) or "en", self.voices["en"]))
        chunks = list(piper.synthesize(clean_for_speech(text)))
        if not chunks:
            raise ValueError("Piper produced no audio")
        sr = chunks[0].sample_rate
        samples = np.concatenate([c.audio_int16_array for c in chunks]).astype(np.float32) / 32768.0
        return TTSResult(float_to_wav_bytes(samples, sr), sr, len(samples) / sr, self.name)


class MockTTS:
    """Generates a soft, speech-like melody whose rhythm follows the text. No models needed."""

    name = "mock"
    sample_rate = 22050

    def load(self):
        return None

    def synthesize(self, text: str, language: str) -> TTSResult:
        sr = self.sample_rate
        cleaned = clean_for_speech(text)
        words = cleaned.split()
        if len(cleaned) > 8 * max(len(words), 1):  # CJK/Thai etc. have no spaces: use 2-char "syllables"
            words = [cleaned[i : i + 2] for i in range(0, len(cleaned), 2)]
        words = words[:120] or ["..."]
        base = 180.0 + (sum(map(ord, language or "en")) % 5) * 15  # per-language "voice"
        chunks: list[np.ndarray] = []
        for i, word in enumerate(words):
            dur = min(0.09 + 0.035 * len(word), 0.45)
            t = np.arange(int(sr * dur)) / sr
            pitch = base * (1 + 0.12 * np.sin(i * 1.7)) * (1 - 0.15 * t / dur)  # falling intonation
            phase = 2 * np.pi * np.cumsum(pitch) / sr
            tone = 0.6 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)
            env = np.sin(np.pi * t / dur) ** 0.6
            chunks.append(0.3 * tone * env)
            pause = 0.18 if word.endswith((".", "!", "?", "。", "？", "！")) else 0.05
            chunks.append(np.zeros(int(sr * pause)))
        samples = np.concatenate(chunks).astype(np.float32)
        return TTSResult(float_to_wav_bytes(samples, sr), sr, len(samples) / sr, self.name)


def build_tts(settings: Settings):
    if settings.tts_engine == "xtts":
        return XTTSEngine(settings)
    if settings.tts_engine == "piper":
        return PiperTTS(settings.piper_voices_dir)
    return MockTTS()
