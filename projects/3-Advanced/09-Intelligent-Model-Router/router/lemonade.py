"""Thin async client for Lemonade Server's OpenAI-compatible API."""

from __future__ import annotations

import time
from typing import Any, AsyncIterator

import httpx

from .config import LemonadeSettings


class LemonadeError(Exception):
    def __init__(self, message: str, status_code: int | None = None, body: str | None = None,
                 unreachable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.unreachable = unreachable  # server down: trying another model won't help


def _transport_error(exc: httpx.HTTPError) -> LemonadeError:
    return LemonadeError(f"request to Lemonade failed: {exc!r}",
                         unreachable=isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)))


class LemonadeClient:
    def __init__(self, settings: LemonadeSettings, transport: httpx.AsyncBaseTransport | None = None,
                 model_cache_seconds: float = 30):
        self._client = httpx.AsyncClient(
            base_url=settings.base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {settings.api_key}"},
            timeout=httpx.Timeout(settings.timeout_seconds, connect=5),
            transport=transport,
        )
        self._cache_ttl = model_cache_seconds
        self._models: set[str] | None = None
        self._models_at = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        r = await self._client.get("health", timeout=5)
        r.raise_for_status()
        return r.json()

    async def list_models(self, force: bool = False) -> set[str]:
        """Model ids Lemonade reports as installed (cached briefly)."""
        if not force and self._models is not None and time.monotonic() - self._models_at < self._cache_ttl:
            return self._models
        r = await self._client.get("models", timeout=10)
        r.raise_for_status()
        self._models = {m["id"] for m in r.json().get("data", [])}
        self._models_at = time.monotonic()
        return self._models

    async def chat(self, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        kwargs = {"timeout": timeout} if timeout else {}
        try:
            r = await self._client.post("chat/completions", json=payload, **kwargs)
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from exc
        if r.status_code >= 400:
            raise LemonadeError(f"Lemonade returned {r.status_code}", r.status_code, r.text)
        return r.json()

    async def open_stream(self, payload: dict[str, Any]) -> httpx.Response:
        """Start a streaming completion. Raises before any bytes are sent to the caller if the
        upstream rejects the request, so the router can still fall back to another model."""
        req = self._client.build_request("POST", "chat/completions", json=payload)
        try:
            resp = await self._client.send(req, stream=True)
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from exc
        if resp.status_code >= 400:
            try:
                body = (await resp.aread()).decode(errors="replace")
            except (httpx.HTTPError, httpx.StreamError):
                body = ""
            finally:
                await resp.aclose()
            raise LemonadeError(f"Lemonade returned {resp.status_code}", resp.status_code, body)
        return resp


async def iter_stream(resp: httpx.Response) -> AsyncIterator[bytes]:
    try:
        # aiter_bytes (not aiter_raw): decode any Content-Encoding, since upstream headers aren't forwarded.
        async for chunk in resp.aiter_bytes():
            yield chunk
    finally:
        await resp.aclose()
