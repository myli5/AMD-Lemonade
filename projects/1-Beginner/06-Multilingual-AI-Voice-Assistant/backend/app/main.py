"""FastAPI orchestration service for the AMD Multilingual Voice Intelligence Assistant.

Run:  uvicorn app.main:app --host 0.0.0.0 --port 8080   (from the backend/ folder)
Docs: http://localhost:8080/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool

from . import __version__
from . import metrics as m
from .config import get_settings
from .languages import LANGUAGES, language_name, normalize
from .pipeline import Assistant
from .schemas import AssistantResponse, ChatRequest, SynthesizeRequest, TranscriptionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voice-assistant")

MAX_AUDIO_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.assistant = Assistant(settings)
    log.info("Engines: %s (demo_mode=%s)", app.state.assistant.engines(), settings.demo_mode)
    if settings.warmup:
        app.state.assistant.warmup()
    m.update_gpu_metrics()
    yield


app = FastAPI(
    title="AMD Multilingual Voice Intelligence Assistant",
    version=__version__,
    description="Local speech-to-speech assistant: Whisper + Lemonade Server + XTTS-v2.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def count_requests(request: Request, call_next):
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")
    if path != "/metrics":
        m.REQUESTS.labels(path, str(response.status_code)).inc()
    return response


def _assistant(request: Request) -> Assistant:
    return request.app.state.assistant


async def _read_audio(audio: UploadFile) -> bytes:
    data = await audio.read()
    if not data:
        raise HTTPException(400, "Empty audio upload.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "Audio file too large (max 25 MB).")
    return data


@app.get("/health")
def health(request: Request):
    a = _assistant(request)
    s = a.settings
    return {
        "status": "ok",
        "version": __version__,
        "demo_mode": s.demo_mode,
        "engines": a.engines(),
        "lemonade": a.llm.health(),
        "llm_model": s.lemonade_model if a.llm.name == "lemonade" else "mock-llm",
        "whisper_model": s.whisper_model if a.asr.name == "whisper" else None,
        "gpu": m.update_gpu_metrics(),
    }


@app.get("/languages")
def languages():
    return [{"code": c, "name": n} for c, n in LANGUAGES.items()]


@app.post("/v1/voice", response_model=AssistantResponse)
async def voice(
    request: Request,
    audio: UploadFile = File(..., description="Recorded question (wav, webm, mp3, ogg, m4a ...)"),
    session_id: str | None = Form(None),
    language: str | None = Form(None, description="Optional language code; Whisper auto-detects otherwise"),
    speak: bool = Form(True),
    transcript_hint: str | None = Form(None, description="Demo mode only: text the mock ASR should 'hear'"),
):
    data = await _read_audio(audio)
    a = _assistant(request)
    try:
        return await run_in_threadpool(
            a.voice, data, session_id=session_id, language=language, speak=speak, hint=transcript_hint
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        log.exception("voice pipeline failed")
        raise HTTPException(502, f"Pipeline error: {exc}") from exc


@app.post("/v1/chat", response_model=AssistantResponse)
def chat(body: ChatRequest, request: Request):
    try:
        return _assistant(request).respond(
            body.text, session_id=body.session_id, language=body.language, speak=body.speak
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("chat pipeline failed")
        raise HTTPException(502, f"Pipeline error: {exc}") from exc


@app.post("/v1/transcribe", response_model=TranscriptionResponse)
async def transcribe(
    request: Request,
    audio: UploadFile = File(...),
    language: str | None = Form(None),
    transcript_hint: str | None = Form(None),
):
    data = await _read_audio(audio)
    result, ms = await run_in_threadpool(_assistant(request).transcribe, data, language, transcript_hint, [])
    return TranscriptionResponse(
        text=result.text,
        language=result.language,
        language_name=language_name(result.language),
        audio_seconds=result.audio_seconds,
        engine=result.engine,
        asr_ms=round(ms, 1),
    )


@app.post("/v1/synthesize", responses={200: {"content": {"audio/wav": {}}}})
def synthesize(body: SynthesizeRequest, request: Request):
    lang = normalize(body.language)
    if not lang:
        raise HTTPException(400, f"Unsupported language '{body.language}'. See /languages.")
    result, ms = _assistant(request).synthesize(body.text, lang, [])
    return Response(
        content=result.wav,
        media_type="audio/wav",
        headers={"X-TTS-Engine": result.engine, "X-TTS-Ms": f"{ms:.1f}"},
    )


@app.delete("/v1/sessions/{session_id}")
def reset_session(session_id: str, request: Request):
    return {"session_id": session_id, "cleared": _assistant(request).reset(session_id)}


@app.get("/metrics")
def metrics():
    m.update_gpu_metrics()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/")
def root():
    return {"name": app.title, "docs": "/docs", "health": "/health", "metrics": "/metrics"}


# Convenience for `python -m app.main`
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8080)
