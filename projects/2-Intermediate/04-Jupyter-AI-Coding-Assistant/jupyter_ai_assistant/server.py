"""FastAPI assistant service.

POST /v1/assist   build a structured prompt, call the LLM, return explanation + proposed code
GET  /health      backend status and Lemonade reachability
GET  /metrics     Prometheus metrics

The service never executes code. Execution happens only in the notebook kernel,
after the user approves it.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics
from .config import Settings, get_settings
from .executor import scan_code
from .llm import LemonadeBackend, LLMBackend, MockBackend, probe_lemonade
from .prompts import build_messages, extract_code, strip_code
from .schemas import AssistRequest, AssistResponse, HealthResponse

log = logging.getLogger(__name__)

REPROBE_SECONDS = 30.0


class BackendManager:
    """Chooses the LLM backend. In "auto" mode it re-probes Lemonade periodically,
    so starting Lemonade after the API switches from mock to the real model."""

    def __init__(self, settings: Settings, backend: LLMBackend | None = None):
        self.settings = settings
        self._fixed = backend
        self._current: LLMBackend | None = backend
        self._last_probe = 0.0
        self._lock = threading.Lock()

    def get(self) -> LLMBackend:
        if self._fixed is not None:
            return self._fixed
        mode = self.settings.backend
        if mode == "mock":
            return self._cached(MockBackend)
        if mode == "lemonade":
            return self._cached(lambda: LemonadeBackend(self.settings))
        with self._lock:
            stale = time.monotonic() - self._last_probe > REPROBE_SECONDS
            if self._current is None or (stale and self._current.name == "mock"):
                up, _ = probe_lemonade(self.settings)
                metrics.LEMONADE_UP.set(1 if up else 0)
                self._last_probe = time.monotonic()
                self._current = LemonadeBackend(self.settings) if up else MockBackend()
                log.info("auto backend -> %s", self._current.name)
            return self._current

    def note_probe(self, up: bool) -> None:
        """Reuse a probe made elsewhere (e.g. /health) so auto mode doesn't probe twice."""
        if self._fixed is not None or self.settings.backend != "auto":
            return
        with self._lock:
            self._last_probe = time.monotonic()
            if up and (self._current is None or self._current.name == "mock"):
                self._current = LemonadeBackend(self.settings)
            elif not up and self._current is None:
                self._current = MockBackend()

    def _cached(self, factory) -> LLMBackend:
        if self._current is None:
            self._current = factory()
        return self._current


def create_app(settings: Settings | None = None, backend: LLMBackend | None = None) -> FastAPI:
    settings = settings or get_settings()
    manager = BackendManager(settings, backend)
    app = FastAPI(title="Jupyter AI Assistant API", version="0.1.0")
    app.state.settings = settings
    app.state.backends = manager

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        up, models = probe_lemonade(settings)
        metrics.LEMONADE_UP.set(1 if up else 0)
        manager.note_probe(up)
        backend = manager.get()
        return HealthResponse(
            status="ok", backend=backend.name,
            model=getattr(backend, "model", None) if backend.name == "mock" else settings.model,
            lemonade_url=settings.lemonade_base_url, lemonade_reachable=up, available_models=models,
        )

    @app.post("/v1/assist", response_model=AssistResponse)
    async def assist(req: AssistRequest) -> AssistResponse:
        backend = manager.get()
        messages = build_messages(req, settings.max_context_chars)
        metrics.IN_FLIGHT.inc()
        try:
            completion = await run_in_threadpool(backend.complete, messages, req)
        except Exception as exc:  # noqa: BLE001
            metrics.REQUESTS.labels(req.action.value, backend.name, "error").inc()
            log.exception("LLM call failed")
            raise HTTPException(status_code=502, detail=f"LLM backend '{backend.name}' failed: {exc}") from exc
        finally:
            metrics.IN_FLIGHT.dec()

        metrics.REQUESTS.labels(req.action.value, completion.backend, "ok").inc()
        metrics.LATENCY.labels(req.action.value, completion.backend).observe(completion.latency_ms / 1000)
        metrics.TOKENS.labels("prompt", completion.backend).inc(completion.usage.prompt_tokens)
        metrics.TOKENS.labels("completion", completion.backend).inc(completion.usage.completion_tokens)
        if completion.latency_ms > 0 and completion.usage.completion_tokens:
            metrics.TOKENS_PER_SECOND.labels(completion.backend).set(
                completion.usage.completion_tokens / (completion.latency_ms / 1000))

        code = extract_code(completion.text)
        warnings = scan_code(code) if code else []
        return AssistResponse(
            id=uuid.uuid4().hex[:8], action=req.action,
            explanation=strip_code(completion.text, code), code=code, raw=completion.text,
            model=completion.model, backend=completion.backend, usage=completion.usage,
            latency_ms=round(completion.latency_ms, 1), warnings=warnings,
        )

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(metrics.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


# --------------------------------------------------------------------------- running

_bg_server = None


def start_in_background(host: str | None = None, port: int | None = None, wait: float = 10.0) -> str:
    """Start the API in a daemon thread (handy inside a notebook). Returns the base URL.

    Does nothing if something already answers /health on that port.
    """
    global _bg_server
    import httpx
    import uvicorn

    s = get_settings()
    host, port = host or s.api_host, port or s.api_port
    url = f"http://{host}:{port}"
    try:
        if httpx.get(f"{url}/health", timeout=3).status_code == 200:
            return url
    except httpx.HTTPError:
        pass

    config = uvicorn.Config(create_app(s), host=host, port=port, log_level="warning")
    _bg_server = uvicorn.Server(config)
    threading.Thread(target=_bg_server.run, daemon=True, name="assistant-api").start()
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if _bg_server.started:
            return url
        time.sleep(0.05)
    raise RuntimeError(f"Assistant API did not start on {url}")


def main() -> None:
    import argparse

    import uvicorn

    s = get_settings()
    p = argparse.ArgumentParser(description="Run the Jupyter AI Assistant API")
    p.add_argument("--host", default=s.api_host)
    p.add_argument("--port", type=int, default=s.api_port)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(s), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
