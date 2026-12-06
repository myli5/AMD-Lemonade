"""Minimal client for Lemonade Server's HTTP API (OpenAI-compatible + model management)."""
from __future__ import annotations

import os
import time

import requests

from .utils import log


class LemonadeError(RuntimeError):
    pass


class LemonadeClient:
    # Current Lemonade serves /v1/...; older releases served /api/v1/... (default port 8000).
    PREFIXES = ("/v1", "/api/v1")

    def __init__(self, base_url: str = "http://localhost:13305", api_key: str | None = None,
                 timeout: int = 600, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        key = api_key or os.environ.get("LEMONADE_API_KEY")
        if key:
            self.session.headers["Authorization"] = f"Bearer {key}"
        self._prefix: str | None = None

    # ------------------------------------------------------------ plumbing
    @property
    def prefix(self) -> str:
        if self._prefix is None:
            for p in self.PREFIXES:
                try:
                    r = self.session.get(f"{self.base_url}{p}/health", timeout=5)
                    if r.ok:
                        self._prefix = p
                        break
                except requests.RequestException:
                    continue
            if self._prefix is None:
                raise LemonadeError(
                    f"Lemonade Server is not reachable at {self.base_url}. Start it (e.g. `lemonade-server serve`) "
                    "or fix lemonade.base_url.")
        return self._prefix

    def _url(self, path: str) -> str:
        return f"{self.base_url}{self.prefix}{path}"

    def _request(self, method: str, path: str, **kw):
        r = self.session.request(method, self._url(path), timeout=kw.pop("timeout", self.timeout), **kw)
        if not r.ok:
            raise LemonadeError(f"{method} {path} -> HTTP {r.status_code}: {r.text[:500]}")
        return r.json() if r.content else {}

    # ------------------------------------------------------------ API
    def health(self) -> dict:
        return self._request("GET", "/health", timeout=10)

    def health_summary(self) -> str:
        h = self.health()
        return f"status={h.get('status')} version={h.get('version', '?')} loaded={h.get('model_loaded')}"

    def list_models(self) -> list[dict]:
        return self._request("GET", "/models").get("data", [])

    def model_ids(self) -> set[str]:
        return {m.get("id") for m in self.list_models()}

    def has_model(self, name: str) -> bool:
        """/models lists user models without their 'user.' prefix, while other endpoints accept both."""
        ids = self.model_ids()
        return name in ids or (name.startswith("user.") and name[len("user."):] in ids)

    def register(self, payload: dict) -> dict:
        """Register a model without downloading (POST /models/register)."""
        return self._request("POST", "/models/register", json=payload)

    def pull(self, payload: dict) -> dict:
        return self._request("POST", "/pull", json={**payload, "stream": False})

    def load(self, model_name: str, **options) -> dict:
        return self._request("POST", "/load", json={"model_name": model_name,
                                                     **{k: v for k, v in options.items() if v is not None}})

    def unload(self, model_name: str | None = None) -> dict:
        return self._request("POST", "/unload", json={"model_name": model_name} if model_name else {})

    def delete(self, model_name: str) -> dict:
        return self._request("POST", "/delete", json={"model_name": model_name})

    def chat(self, model: str, messages: list[dict], max_tokens: int = 128,
             temperature: float = 0.0, **extra) -> dict:
        """Returns {'text', 'latency_s', 'completion_tokens', 'raw'}."""
        body = {"model": model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": False, **extra}
        t0 = time.perf_counter()
        data = self._request("POST", "/chat/completions", json=body)
        latency = time.perf_counter() - t0
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        usage = data.get("usage") or {}
        return {"text": text, "reasoning": message.get("reasoning_content") or "", "latency_s": latency,
                "completion_tokens": usage.get("completion_tokens"), "raw": data}

    def wait_for_model(self, model_id: str, timeout: float = 60, poll: float = 2) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.has_model(model_id):
                return True
            time.sleep(poll)
        log.warning("Model %s did not appear in /models within %.0fs", model_id, timeout)
        return False
