"""Thin HTTP client for Lemonade Server's REST API (OpenAI-compatible + model management)."""
from __future__ import annotations

import os

import requests

DEFAULT_BASE_URL = os.environ.get("LEMONADE_BASE_URL", "http://localhost:13305/api/v1")


class LemonadeError(RuntimeError):
    pass


class LemonadeClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, timeout: float = 600.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    # -- plumbing -----------------------------------------------------------------
    def _get(self, path: str):
        r = self.session.get(f"{self.base}{path}", timeout=30)
        if not r.ok:
            raise LemonadeError(f"GET {path} -> {r.status_code}: {r.text[:300]}")
        return r.json()

    def _post(self, path: str, payload: dict, raw: bool = False):
        r = self.session.post(f"{self.base}{path}", json=payload, timeout=self.timeout)
        if not r.ok:
            raise LemonadeError(f"POST {path} -> {r.status_code}: {r.text[:300]}")
        return r.content if raw else r.json()

    # -- server / model management ---------------------------------------------------
    def health(self) -> dict:
        return self._get("/health")

    def models(self) -> list[dict]:
        return self._get("/models")["data"]

    def loaded_models(self) -> dict[str, dict]:
        return {m["model_name"]: m for m in self.health().get("all_models_loaded", [])}

    def load(self, model: str) -> dict:
        return self._post("/load", {"model_name": model})

    def unload(self, model: str) -> dict:
        return self._post("/unload", {"model_name": model})

    # -- inference ---------------------------------------------------------------------
    def chat(self, model: str, messages: list[dict], **kw) -> dict:
        return self._post("/chat/completions", {"model": model, "messages": messages, "stream": False, **kw})

    def embed(self, model: str, inputs: list[str]) -> dict:
        return self._post("/embeddings", {"model": model, "input": inputs})

    def rerank(self, model: str, query: str, documents: list[str]) -> dict:
        return self._post("/reranking", {"model": model, "query": query, "documents": documents})

    def image(self, model: str, prompt: str, size: str = "512x512") -> dict:
        return self._post("/images/generations",
                          {"model": model, "prompt": prompt, "size": size, "response_format": "b64_json"})

    def speech(self, text: str, model: str = "kokoro-v1", voice: str = "af_heart", fmt: str = "wav") -> bytes:
        return self._post("/audio/speech",
                          {"model": model, "input": text, "voice": voice, "response_format": fmt}, raw=True)
