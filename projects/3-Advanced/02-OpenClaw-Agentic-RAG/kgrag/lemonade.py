"""Thin client for a local Lemonade Server (OpenAI-compatible API)."""
from __future__ import annotations

import json
import os
import re

import httpx
from langchain_openai import ChatOpenAI

BASE_URL = os.getenv("LEMONADE_BASE_URL", "http://localhost:13305/api/v1")
CHAT_MODEL = os.getenv("LEMONADE_CHAT_MODEL", "Qwen3-4B-GGUF")
EMBED_MODEL = os.getenv("LEMONADE_EMBED_MODEL", "nomic-embed-text-v1-GGUF")
TTS_MODEL = os.getenv("LEMONADE_TTS_MODEL", "kokoro-v1")
API_KEY = os.getenv("LEMONADE_API_KEY", "lemonade")  # Lemonade ignores the key locally

_THINK = re.compile(r"<think>.*?</think>", re.S)


def chat_model(temperature: float = 0.1, max_tokens: int = 1024) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=BASE_URL,
        api_key=API_KEY,
        model=CHAT_MODEL,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=300,
    )


def strip_think(text: str) -> str:
    """Qwen3 emits <think>...</think> blocks; drop them."""
    return _THINK.sub("", text).replace("<think>", "").replace("</think>", "").strip()


def ask(prompt: str, system: str | None = None, max_tokens: int = 1024) -> str:
    """Single-turn completion with thinking disabled (Qwen3 '/no_think' switch)."""
    msgs = []
    if system:
        msgs.append(("system", system))
    msgs.append(("user", prompt + " /no_think"))
    out = chat_model(max_tokens=max_tokens).invoke(msgs)
    return strip_think(out.content)


def ask_json(prompt: str, system: str | None = None, max_tokens: int = 1500):
    """Ask for JSON and parse it leniently (small local models wrap JSON in prose/fences)."""
    raw = ask(prompt, system=system, max_tokens=max_tokens)
    return parse_json(raw)


def parse_json(raw: str):
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    if fence:
        raw = fence.group(1)
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = raw.find(opener), raw.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def embed(texts: list[str], kind: str = "document") -> list[list[float]]:
    """Embed with nomic-embed (which expects task prefixes)."""
    prefix = "search_query: " if kind == "query" else "search_document: "
    r = httpx.post(
        f"{BASE_URL}/embeddings",
        json={"model": EMBED_MODEL, "input": [prefix + t for t in texts]},
        timeout=300,
    )
    r.raise_for_status()
    data = sorted(r.json()["data"], key=lambda d: d["index"])
    return [d["embedding"] for d in data]


def tts(text: str, out_path: str, voice: str = "af_heart") -> str:
    """Text-to-speech via Lemonade's Kokoro model (used for the demo video narration)."""
    r = httpx.post(
        f"{BASE_URL}/audio/speech",
        json={"model": TTS_MODEL, "input": text, "voice": voice, "response_format": "wav"},
        timeout=300,
    )
    r.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(r.content)
    return out_path
