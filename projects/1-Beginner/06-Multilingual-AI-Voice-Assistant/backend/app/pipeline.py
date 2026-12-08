"""The voice pipeline: speech -> text -> LLM -> speech, with metrics and graceful fallback."""

from __future__ import annotations

import base64
import logging
import threading
import time
import uuid
from collections import OrderedDict

from . import metrics as m
from .config import Settings
from .languages import detect_language, language_name, normalize
from .schemas import AssistantResponse, Timings
from .services.asr import ASRResult, MockASR, build_asr
from .services.llm import LLMResult, MockLLM, build_llm
from .services.tts import MockTTS, TTSResult, build_tts

log = logging.getLogger(__name__)

MAX_SESSIONS = 500


class Assistant:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.asr = build_asr(settings)
        self.llm = build_llm(settings)
        self.tts = build_tts(settings)
        self._mock = {"asr": MockASR(), "llm": MockLLM(), "tts": MockTTS()}
        self._sessions: OrderedDict[str, list[dict]] = OrderedDict()
        self._lock = threading.Lock()
        m.BUILD.info(
            {
                "demo_mode": str(settings.demo_mode).lower(),
                "asr": self.asr.name,
                "llm": self.llm.name,
                "tts": self.tts.name,
                "llm_model": settings.lemonade_model if self.llm.name == "lemonade" else "mock-llm",
                "whisper_model": settings.whisper_model,
            }
        )

    # ------------------------------------------------------------------ helpers
    def engines(self) -> dict[str, str]:
        return {"asr": self.asr.name, "llm": self.llm.name, "tts": self.tts.name}

    def warmup(self) -> None:
        for engine in (self.asr, self.tts):
            try:
                engine.load()
            except Exception as exc:  # noqa: BLE001
                log.warning("Warm-up of %s failed: %s", engine.name, exc)

    def _run(self, stage: str, engine, call, degraded: list[str]):
        """Time a stage; on failure optionally retry on the mock engine."""
        start = time.perf_counter()
        try:
            result = call(engine)
            used = engine.name
        except Exception as exc:  # noqa: BLE001
            if not self.settings.fallback_to_mock or engine.name == "mock":
                raise
            log.warning("%s engine '%s' failed (%s); using mock", stage, engine.name, exc)
            m.FALLBACKS.labels(stage).inc()
            degraded.append(f"{stage}: {type(exc).__name__}: {exc}"[:300])
            start = time.perf_counter()
            result = call(self._mock[stage])
            used = "mock"
        elapsed = time.perf_counter() - start
        m.STAGE_LATENCY.labels(stage, used).observe(elapsed)
        return result, elapsed * 1000

    def _history(self, session_id: str) -> list[dict]:
        with self._lock:
            hist = self._sessions.setdefault(session_id, [])
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
            m.ACTIVE_SESSIONS.set(len(self._sessions))
            return hist

    def reset(self, session_id: str) -> bool:
        with self._lock:
            existed = self._sessions.pop(session_id, None) is not None
            m.ACTIVE_SESSIONS.set(len(self._sessions))
            return existed

    # ------------------------------------------------------------------ stages
    def transcribe(self, audio: bytes, language: str | None, hint: str | None, degraded: list[str]):
        asr: ASRResult
        asr, ms = self._run("asr", self.asr, lambda e: e.transcribe(audio, language, hint), degraded)
        if asr.audio_seconds:
            m.AUDIO_IN.observe(asr.audio_seconds)
        return asr, ms

    def synthesize(self, text: str, language: str, degraded: list[str]):
        tts: TTSResult
        tts, ms = self._run("tts", self.tts, lambda e: e.synthesize(text, language), degraded)
        m.AUDIO_OUT.observe(tts.seconds)
        if tts.seconds > 0:
            m.TTS_RTF.set((ms / 1000) / tts.seconds)
        return tts, ms

    def respond(
        self,
        text: str,
        *,
        session_id: str | None = None,
        language: str | None = None,
        speak: bool = True,
        asr_ms: float | None = None,
        degraded: list[str] | None = None,
        started: float | None = None,
    ) -> AssistantResponse:
        started = started or time.perf_counter()
        degraded = degraded if degraded is not None else []
        session_id = session_id or uuid.uuid4().hex
        lang = normalize(language) or detect_language(text)
        m.LANGUAGE.labels(lang).inc()

        history = self._history(session_id)
        system = self.settings.system_prompt.format(language_name=language_name(lang))
        turns = history[-self.settings.max_history_turns * 2 :]
        messages = [{"role": "system", "content": system}, *turns, {"role": "user", "content": text}]

        llm: LLMResult
        llm, llm_ms = self._run("llm", self.llm, lambda e: e.chat(messages, lang), degraded)
        m.LLM_TOKENS.labels("prompt").inc(llm.prompt_tokens)
        m.LLM_TOKENS.labels("completion").inc(llm.completion_tokens)
        if llm_ms > 0 and llm.completion_tokens:
            m.LLM_TOKENS_PER_SECOND.set(llm.completion_tokens / (llm_ms / 1000))

        with self._lock:
            history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": llm.text}])

        audio_b64, audio_seconds, tts_ms, tts_engine = None, None, None, self.tts.name
        if speak and llm.text:
            tts, tts_ms = self.synthesize(llm.text, lang, degraded)
            audio_b64 = base64.b64encode(tts.wav).decode()
            audio_seconds = round(tts.seconds, 2)
            tts_engine = tts.engine

        total_ms = (time.perf_counter() - started) * 1000
        m.STAGE_LATENCY.labels("total", "pipeline").observe(total_ms / 1000)
        engines = self.engines() | {"llm": llm.engine, "tts": tts_engine}
        return AssistantResponse(
            session_id=session_id,
            transcript=text,
            language=lang,
            language_name=language_name(lang),
            response_text=llm.text,
            audio_base64=audio_b64,
            audio_seconds=audio_seconds,
            model=llm.model,
            engines=engines,
            degraded=degraded,
            timings=Timings(
                asr_ms=None if asr_ms is None else round(asr_ms, 1),
                llm_ms=round(llm_ms, 1),
                tts_ms=None if tts_ms is None else round(tts_ms, 1),
                total_ms=round(total_ms, 1),
            ),
        )

    def voice(
        self,
        audio: bytes,
        *,
        session_id: str | None = None,
        language: str | None = None,
        speak: bool = True,
        hint: str | None = None,
    ) -> AssistantResponse:
        started = time.perf_counter()
        degraded: list[str] = []
        asr, asr_ms = self.transcribe(audio, language, hint, degraded)
        if not asr.text:
            raise ValueError("No speech detected in the audio.")
        resp = self.respond(
            asr.text,
            session_id=session_id,
            language=asr.language,
            speak=speak,
            asr_ms=asr_ms,
            degraded=degraded,
            started=started,
        )
        resp.engines["asr"] = asr.engine
        return resp
