"""Speech recognition: OpenAI Whisper on PyTorch (ROCm or CPU), plus a mock for demos."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from dataclasses import dataclass

from ..audio import wav_duration
from ..config import Settings, resolve_device
from ..languages import detect_language, normalize

log = logging.getLogger(__name__)


@dataclass
class ASRResult:
    text: str
    language: str
    audio_seconds: float | None = None
    engine: str = ""


class WhisperASR:
    name = "whisper"

    def __init__(self, settings: Settings):
        self.model_name = settings.whisper_model
        self.device = resolve_device(settings.device)
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    import whisper  # noqa: PLC0415  (openai-whisper)

                    log.info("Loading Whisper '%s' on %s", self.model_name, self.device)
                    self._model = whisper.load_model(self.model_name, device=self.device)
        return self._model

    def transcribe(self, audio: bytes, language: str | None = None, hint: str | None = None) -> ASRResult:
        model = self.load()
        # Whisper decodes any container ffmpeg understands (wav, webm, mp3, ogg, m4a ...).
        fd, path = tempfile.mkstemp(suffix=".audio")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(audio)
            result = model.transcribe(
                path,
                language=normalize(language),
                fp16=self.device == "cuda",
                task="transcribe",
            )
        finally:
            os.unlink(path)

        text = (result.get("text") or "").strip()
        lang = normalize(result.get("language")) or detect_language(text)
        segments = result.get("segments") or []
        seconds = segments[-1]["end"] if segments else wav_duration(audio)
        return ASRResult(text=text, language=lang, audio_seconds=seconds, engine=self.name)


class MockASR:
    """Demo engine: returns the provided transcript hint (or a canned phrase)."""

    name = "mock"

    def load(self):
        return None

    def transcribe(self, audio: bytes, language: str | None = None, hint: str | None = None) -> ASRResult:
        text = (hint or "").strip() or "Hello! What can you do for me?"
        lang = normalize(language) or detect_language(text)
        return ASRResult(text=text, language=lang, audio_seconds=wav_duration(audio), engine=self.name)


def build_asr(settings: Settings):
    if settings.asr_engine == "whisper":
        return WhisperASR(settings)
    return MockASR()
