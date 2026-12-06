"""Tiny stdlib-only client for Lemonade Server's OpenAI-compatible API."""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("LEMONADE_BASE_URL", "http://localhost:13305/api/v1").rstrip("/")
CHAT_MODEL = os.environ.get("LEMONADE_CHAT_MODEL", "Qwen3-4B-GGUF")
EMBED_MODEL = os.environ.get("LEMONADE_EMBED_MODEL", "nomic-embed-text-v1-GGUF")
TTS_MODEL = os.environ.get("LEMONADE_TTS_MODEL", "kokoro-v1")
TTS_VOICE = os.environ.get("LEMONADE_TTS_VOICE", "af_heart")
IMAGE_MODEL = os.environ.get("LEMONADE_IMAGE_MODEL", "SD-Turbo-GGUF")


class LemonadeError(RuntimeError):
    pass


def _request(method: str, path: str, payload: dict | None = None, timeout: float = 300) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        raise LemonadeError(f"{method} {path} -> HTTP {e.code}: {e.read()[:300]!r}") from e
    except urllib.error.URLError as e:
        raise LemonadeError(f"Cannot reach Lemonade Server at {BASE_URL}: {e.reason}") from e


def health() -> dict:
    return json.loads(_request("GET", "/health", timeout=10))


def embed(texts: list[str]) -> list[list[float]]:
    out = json.loads(_request("POST", "/embeddings", {"model": EMBED_MODEL, "input": texts}))
    rows = sorted(out["data"], key=lambda d: d["index"])
    return [r["embedding"] for r in rows]


def chat(messages: list[dict], max_tokens: int = 800, temperature: float = 0.7) -> str:
    out = json.loads(
        _request(
            "POST",
            "/chat/completions",
            {"model": CHAT_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature},
        )
    )
    text = out["choices"][0]["message"].get("content") or ""
    # Reasoning models (Qwen3) may emit a <think> block; drop it.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def speak(text: str, out_path: Path) -> Path:
    audio = _request(
        "POST",
        "/audio/speech",
        {"model": TTS_MODEL, "input": text, "voice": TTS_VOICE, "response_format": "wav"},
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(audio)
    return out_path


def generate_image(prompt: str, out_path: Path, size: str = "512x512") -> Path:
    out = json.loads(
        _request(
            "POST",
            "/images/generations",
            {"model": IMAGE_MODEL, "prompt": prompt, "size": size, "n": 1, "response_format": "b64_json"},
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(out["data"][0]["b64_json"]))
    return out_path
