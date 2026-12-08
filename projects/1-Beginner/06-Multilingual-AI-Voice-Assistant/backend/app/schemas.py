from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = None
    language: str | None = Field(None, description="Force a language code; auto-detected if omitted")
    speak: bool = True


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    language: str = "en"


class Timings(BaseModel):
    asr_ms: float | None = None
    llm_ms: float
    tts_ms: float | None = None
    total_ms: float


class AssistantResponse(BaseModel):
    session_id: str
    transcript: str
    language: str
    language_name: str
    response_text: str
    audio_base64: str | None = None
    audio_seconds: float | None = None
    model: str
    engines: dict[str, str]
    degraded: list[str] = []
    timings: Timings


class TranscriptionResponse(BaseModel):
    text: str
    language: str
    language_name: str
    audio_seconds: float | None
    engine: str
    asr_ms: float
