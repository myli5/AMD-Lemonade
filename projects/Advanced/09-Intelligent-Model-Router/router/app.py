"""FastAPI app exposing an OpenAI-compatible endpoint that routes to Lemonade models."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from . import __version__
from .classifier import Classification, classify
from .config import Settings, load_settings
from .lemonade import LemonadeClient, LemonadeError, iter_stream
from .routing import Candidate, Stats, candidate_models

log = logging.getLogger("router")

AUTO_MODELS = {"", "auto", "router", "router/auto"}


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")  # pass every other OpenAI field through untouched
    model: str | None = "auto"
    messages: list[dict[str, Any]]
    stream: bool = False


class RouteRequest(BaseModel):
    messages: list[dict[str, Any]]


def create_app(settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = LemonadeClient(settings.lemonade, transport=transport,
                                          model_cache_seconds=settings.routing.model_cache_seconds)
        app.state.stats = Stats()
        yield
        await app.state.client.aclose()

    app = FastAPI(title="Intelligent Model Router", version=__version__, lifespan=lifespan,
                  description="Routes chat requests to local Lemonade models based on task complexity.")

    # ------------------------------------------------------------------ helpers

    def client(request: Request) -> LemonadeClient:
        return request.app.state.client

    async def llm_grader_for(c: LemonadeClient):
        """Grader using the first installed `grader_models` entry, else the cheapest available model;
        None if no model is reachable."""
        model = None
        if settings.classifier.grader_models:
            try:
                installed = await c.list_models()
                model = next((m for m in settings.classifier.grader_models if m in installed), None)
            except Exception:
                pass
        if model is None:
            cands = await candidate_models(settings.tier_names[0], settings, c)
            if not cands:
                return None
            model = cands[0].model

        async def grade(prompt: str) -> str:
            data = await c.chat(
                {**settings.model_options.get(model, {}),
                 "model": model, "temperature": 0, "max_tokens": 64, "stream": False,
                 "messages": [{"role": "user", "content": prompt + "\n/no_think"}]},
                timeout=settings.classifier.llm_timeout_seconds,
            )
            return data["choices"][0]["message"].get("content") or ""

        return grade

    async def resolve(body: ChatRequest, tier_header: str | None, c: LemonadeClient) -> tuple[Classification, list[Candidate]]:
        requested = (body.model or "").strip()
        forced = tier_header or (requested.removeprefix("router/") if requested.removeprefix("router/") in settings.tiers else None)

        if forced:
            if forced not in settings.tiers:
                raise HTTPException(400, f"unknown tier '{forced}'; choose one of {settings.tier_names}")
            cls = Classification(tier=forced, score=settings.tiers[forced].max_score, method="override",
                                 reasons=["tier forced by client"])
            return cls, await candidate_models(forced, settings, c)

        if requested.lower() not in AUTO_MODELS:
            # Explicit model name: pass straight through, no routing.
            cls = Classification(tier="passthrough", score=0, method="passthrough",
                                 reasons=[f"client requested model '{requested}'"])
            return cls, [Candidate("passthrough", requested)]

        grader = None
        if settings.classifier.mode != "heuristic":
            grader = await llm_grader_for(c)
        cls = await classify(body.messages, settings, grader)
        return cls, await candidate_models(cls.tier, settings, c)

    def no_candidates(cls: Classification) -> HTTPException:
        wanted = sorted({m for t in settings.tiers.values() for m in t.models})
        return HTTPException(503, {
            "error": "no configured model is available in Lemonade",
            "tier": cls.tier,
            "configured_models": wanted,
            "hint": "install one with `lemonade pull <model>` or edit config.yaml",
        })

    def route_headers(cls: Classification, cand: Candidate, attempts: int) -> dict[str, str]:
        return {
            "X-Router-Tier": cls.tier,
            "X-Router-Model": cand.model,
            "X-Router-Served-Tier": cand.tier,
            "X-Router-Score": f"{cls.score:.3f}",
            "X-Router-Method": cls.method,
            "X-Router-Attempts": str(attempts),
        }

    # ------------------------------------------------------------------ endpoints

    @app.get("/health")
    async def health(request: Request):
        try:
            upstream = await client(request).health()
            return {"status": "ok", "lemonade": upstream}
        except Exception as exc:
            return JSONResponse({"status": "degraded", "lemonade_error": repr(exc)}, status_code=503)

    @app.get("/stats")
    async def stats(request: Request):
        return request.app.state.stats.snapshot()

    @app.get("/v1/models")
    async def models(request: Request):
        try:
            installed = sorted(await client(request).list_models(force=True))
        except Exception:
            installed = []
        now = int(time.time())
        virtual = [{"id": n, "object": "model", "created": now, "owned_by": "router"}
                   for n in ["auto", *(f"router/{t}" for t in settings.tier_names)]]
        real = [{"id": m, "object": "model", "created": now, "owned_by": "lemonade"} for m in installed]
        return {"object": "list", "data": virtual + real}

    @app.get("/v1/tiers")
    async def tiers(request: Request):
        try:
            installed = await client(request).list_models()
        except Exception:
            installed = None
        return {
            name: {
                "description": t.description,
                "max_score": t.max_score,
                "models": [{"id": m, "available": None if installed is None else m in installed} for m in t.models],
            }
            for name, t in settings.tiers.items()
        }

    @app.post("/v1/route")
    async def route(body: RouteRequest, request: Request):
        """Dry run: show how a conversation would be routed without generating anything."""
        c = client(request)
        grader = await llm_grader_for(c) if settings.classifier.mode != "heuristic" else None
        cls = await classify(body.messages, settings, grader)
        cands = await candidate_models(cls.tier, settings, c)
        return {**cls.as_dict(), "candidates": [{"tier": x.tier, "model": x.model} for x in cands]}

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, request: Request,
                               x_router_tier: str | None = Header(default=None)):
        c = client(request)
        st: Stats = request.app.state.stats
        cls, cands = await resolve(body, x_router_tier, c)
        if not cands:
            await st.record(cls.tier, None, cls.method, 0, False, error=True)
            raise no_candidates(cls)

        base = body.model_dump(exclude_none=True)
        errors: list[dict[str, Any]] = []
        unreachable = False
        for attempt, cand in enumerate(cands, start=1):
            payload = {**settings.model_options.get(cand.model, {}), **base, "model": cand.model}
            # A fallback is a retry, or being served by another tier's model (e.g. the tier's own aren't installed).
            fell_back = attempt > 1 or cand.tier != cls.tier
            t0 = time.perf_counter()
            try:
                if body.stream:
                    resp = await c.open_stream(payload)
                    await st.record(cls.tier, cand.model, cls.method, (time.perf_counter() - t0) * 1000, fell_back)
                    return StreamingResponse(iter_stream(resp), media_type="text/event-stream",
                                             headers=route_headers(cls, cand, attempt))
                data = await c.chat(payload)
            except LemonadeError as exc:
                log.warning("model %s failed (%s); trying next candidate", cand.model, exc)
                errors.append({"model": cand.model, "error": str(exc), "detail": (exc.body or "")[:500]})
                if exc.unreachable:
                    unreachable = True
                    break
                continue

            await st.record(cls.tier, cand.model, cls.method, (time.perf_counter() - t0) * 1000, fell_back)
            data["x_router"] = {**cls.as_dict(), "model": cand.model, "served_tier": cand.tier, "attempts": attempt}
            return JSONResponse(data, headers=route_headers(cls, cand, attempt))

        await st.record(cls.tier, None, cls.method, 0, len(errors) > 1, error=True)
        msg = (f"Lemonade is unreachable at {settings.lemonade.base_url} (is Lemonade Server running? check with `lemonade status`)"
               if unreachable else "all candidate models failed")
        raise HTTPException(502, {"error": msg, "routing": cls.as_dict(), "attempts": errors})

    return app
