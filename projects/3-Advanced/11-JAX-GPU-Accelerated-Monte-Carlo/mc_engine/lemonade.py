"""Client for a local AMD Lemonade Server (OpenAI-compatible API).

Lemonade runs LLMs and TTS models locally on AMD hardware (ROCm / Vulkan GPU,
Ryzen AI NPU, or CPU). This engine uses it for two jobs:

* an "AI risk analyst" that turns raw simulation numbers into plain language
* text-to-speech (Kokoro) for the narrated demo video

Nothing leaves the machine. Configure with environment variables:
    LEMONADE_BASE_URL   default http://127.0.0.1:13305/api/v1
    LEMONADE_MODEL      default Qwen3-4B-Instruct-2507-GGUF
    LEMONADE_TTS_MODEL  default kokoro-v1
    LEMONADE_TTS_VOICE  default am_michael
"""
from __future__ import annotations

import json
import os
import re

import requests

BASE_URL = os.environ.get("LEMONADE_BASE_URL", "http://127.0.0.1:13305/api/v1").rstrip("/")
CHAT_MODEL = os.environ.get("LEMONADE_MODEL", "Qwen3-4B-Instruct-2507-GGUF")
TTS_MODEL = os.environ.get("LEMONADE_TTS_MODEL", "kokoro-v1")
TTS_VOICE = os.environ.get("LEMONADE_TTS_VOICE", "am_michael")

ANALYST_SYSTEM = (
    "You are a concise quantitative risk analyst. You receive JSON output from a "
    "GPU Monte Carlo engine. Explain what the numbers mean for a portfolio manager "
    "in plain English. Quote the key figures, note whether Monte Carlo agrees with "
    "the analytic benchmark, and give one practical takeaway. No markdown, no lists, "
    "no preamble. Maximum {words} words."
)


def available(timeout: float = 3.0) -> bool:
    try:
        return requests.get(f"{BASE_URL}/models", timeout=timeout).ok
    except requests.RequestException:
        return False


def chat(messages, model: str = CHAT_MODEL, max_tokens: int = 300,
         temperature: float = 0.3, timeout: float = 300.0) -> str:
    r = requests.post(f"{BASE_URL}/chat/completions", timeout=timeout, json={
        "model": model, "messages": messages,
        "max_tokens": max_tokens, "temperature": temperature,
    })
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def explain_results(results: dict, words: int = 90) -> str:
    """Ask the local LLM to interpret simulation results."""
    return chat([
        {"role": "system", "content": ANALYST_SYSTEM.format(words=words)},
        {"role": "user", "content": json.dumps(results, indent=1, default=float)},
    ])


def speak(text: str, out_path: str, voice: str = TTS_VOICE, model: str = TTS_MODEL,
          timeout: float = 300.0) -> str:
    """Synthesize speech with Lemonade's /audio/speech endpoint; writes an MP3."""
    r = requests.post(f"{BASE_URL}/audio/speech", timeout=timeout, json={
        "model": model, "input": text, "voice": voice, "response_format": "mp3",
    })
    r.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(r.content)
    return out_path
