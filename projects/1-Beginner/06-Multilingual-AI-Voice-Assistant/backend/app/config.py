"""Runtime configuration, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

DEFAULT_SYSTEM_PROMPT = (
    "You are a friendly, knowledgeable multilingual voice assistant running fully "
    "locally on AMD hardware. Always reply in {language_name}, the language the user "
    "spoke. Your answer will be read aloud, so keep it short (2-4 sentences), "
    "conversational, and never use markdown, lists, code blocks, emojis or URLs."
)


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


@dataclass(frozen=True)
class Settings:
    demo_mode: bool
    asr_engine: str  # whisper | mock
    llm_engine: str  # lemonade | mock
    tts_engine: str  # xtts | piper | mock
    fallback_to_mock: bool
    warmup: bool

    device: str  # auto | cuda | cpu   (ROCm builds of PyTorch expose the GPU as "cuda")

    whisper_model: str

    lemonade_base_url: str
    lemonade_model: str
    lemonade_api_key: str
    llm_temperature: float
    llm_max_tokens: int
    llm_timeout: float
    system_prompt: str

    xtts_model: str
    xtts_speaker: str
    xtts_speaker_wav: str | None
    piper_voices_dir: str

    max_history_turns: int
    cors_origins: tuple[str, ...]


@lru_cache
def get_settings() -> Settings:
    demo = _bool("DEMO_MODE", False)
    return Settings(
        demo_mode=demo,
        # DEMO_MODE makes every engine default to its mock; an explicit *_ENGINE still wins,
        # e.g. DEMO_MODE=true TTS_ENGINE=piper gives demo answers spoken by real voices.
        asr_engine=_str("ASR_ENGINE", "mock" if demo else "whisper").lower(),
        llm_engine=_str("LLM_ENGINE", "mock" if demo else "lemonade").lower(),
        tts_engine=_str("TTS_ENGINE", "mock" if demo else "xtts").lower(),
        fallback_to_mock=_bool("FALLBACK_TO_MOCK", True),
        warmup=_bool("WARMUP", False),
        device=_str("DEVICE", "auto").lower(),
        whisper_model=_str("WHISPER_MODEL", "small"),
        lemonade_base_url=_str("LEMONADE_BASE_URL", "http://localhost:8000/api/v1").rstrip("/"),
        lemonade_model=_str("LEMONADE_MODEL", "Qwen3-4B-Instruct-2507-GGUF"),
        lemonade_api_key=_str("LEMONADE_API_KEY", "lemonade"),
        llm_temperature=float(_str("LLM_TEMPERATURE", "0.6")),
        llm_max_tokens=int(_str("LLM_MAX_TOKENS", "256")),
        llm_timeout=float(_str("LLM_TIMEOUT", "120")),
        system_prompt=_str("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        xtts_model=_str("XTTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2"),
        xtts_speaker=_str("XTTS_SPEAKER", "Ana Florence"),
        xtts_speaker_wav=os.getenv("XTTS_SPEAKER_WAV") or None,
        piper_voices_dir=_str("PIPER_VOICES_DIR", os.path.join(os.getcwd(), "models", "piper")),
        max_history_turns=int(_str("MAX_HISTORY_TURNS", "6")),
        cors_origins=tuple(o.strip() for o in _str("CORS_ORIGINS", "*").split(",")),
    )


def resolve_device(preference: str) -> str:
    """Pick the torch device. ROCm PyTorch reports AMD GPUs through torch.cuda."""
    if preference in {"cpu", "cuda"}:
        return preference
    try:
        import torch  # noqa: PLC0415

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # torch not installed (demo / CPU image)
        return "cpu"
