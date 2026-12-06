"""Minimal client for Lemonade Server's OpenAI-compatible API (stdlib only)."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

DEFAULT_PORTS = (13305, 8000)


class LemonadeError(RuntimeError):
    pass


class Lemonade:
    def __init__(self, base_url: str | None = None, timeout: float = 900):
        self.timeout = timeout
        url = base_url or os.environ.get("LEMONADE_BASE_URL") or self._discover()
        self.base_url = url.rstrip("/")
        self._models: list[dict] | None = None

    # -- plumbing ---------------------------------------------------------
    @staticmethod
    def _discover() -> str:
        for port in DEFAULT_PORTS:
            url = f"http://localhost:{port}/api/v1"
            try:
                with urllib.request.urlopen(f"{url}/models", timeout=10) as r:
                    if r.status == 200:
                        return url
            except Exception:
                continue
        raise LemonadeError(
            "Could not reach Lemonade Server on ports "
            f"{', '.join(map(str, DEFAULT_PORTS))}. Start it (`lemonade-server serve`) "
            "or pass --base-url / set LEMONADE_BASE_URL."
        )

    def _request(self, path: str, payload: dict | None = None) -> bytes:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            raise LemonadeError(f"{path} -> HTTP {e.code}: {body}") from None
        except urllib.error.URLError as e:
            raise LemonadeError(f"{path} -> {e.reason}") from None

    # -- models -----------------------------------------------------------
    def models(self) -> list[dict]:
        if self._models is None:
            data = json.loads(self._request("/models"))
            self._models = [m for m in data.get("data", []) if m.get("downloaded", True)]
        return self._models

    def pick_model(self, label: str) -> str:
        for m in self.models():
            if label in (m.get("labels") or []):
                return m["id"]
        raise LemonadeError(
            f"No downloaded Lemonade model with label '{label}'. "
            f"Install one, e.g. `lemonade-server pull {'kokoro-v1' if label == 'tts' else 'Qwen3-4B-GGUF'}`."
        )

    # -- endpoints --------------------------------------------------------
    def chat(self, messages: list[dict], model: str, temperature: float = 0.8,
             max_tokens: int = 2048) -> str:
        raw = self._request("/chat/completions", {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        })
        content = json.loads(raw)["choices"][0]["message"].get("content") or ""
        # Strip reasoning blocks emitted by "thinking" models.
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
        content = re.sub(r"^.*?</think>", "", content, flags=re.S)  # unopened tag
        return content.strip()

    def transcribe(self, audio: bytes, filename: str, model: str, language: str | None = None) -> str:
        """OpenAI-style /audio/transcriptions (multipart upload)."""
        boundary = f"----podcastgen{os.urandom(8).hex()}"
        fields = {"model": model, "response_format": "json"}
        if language:
            fields["language"] = language
        body = b""
        for k, v in fields.items():
            body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").encode()
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
                 f"Content-Type: audio/wav\r\n\r\n").encode() + audio + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.base_url}/audio/transcriptions", data=body, method="POST",
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            raise LemonadeError(f"/audio/transcriptions -> HTTP {e.code}: "
                                f"{e.read().decode('utf-8', 'replace')[:500]}") from None
        try:
            return json.loads(raw).get("text", "").strip()
        except json.JSONDecodeError:
            return raw.strip()

    def speech(self, text: str, voice: str, model: str, speed: float = 1.0) -> bytes:
        audio = self._request("/audio/speech", {
            "model": model,
            "input": text,
            "voice": voice,
            "speed": speed,
            "response_format": "wav",
        })
        if len(audio) < 100:
            raise LemonadeError(f"TTS returned no audio for voice {voice!r}: {text[:60]!r}")
        return audio
