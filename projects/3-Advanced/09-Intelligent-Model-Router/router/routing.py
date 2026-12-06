"""Turns a classification into an ordered list of candidate models, and records stats."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field

from .config import Settings
from .lemonade import LemonadeClient


@dataclass
class Candidate:
    tier: str
    model: str


async def candidate_models(tier: str, settings: Settings, client: LemonadeClient) -> list[Candidate]:
    """Models to try, in order: the tier's own models, then (optionally) higher tiers, then lower.

    Going up first means a request is never silently answered by a weaker model when a
    stronger one is available; going down afterwards keeps the service answering at all.
    """
    names = settings.tier_names
    idx = names.index(tier)
    order = [tier]
    if settings.routing.fallback_across_tiers:
        order += names[idx + 1:] + list(reversed(names[:idx]))

    available: set[str] | None = None
    if settings.routing.check_availability:
        try:
            available = await client.list_models()
        except Exception:
            available = None  # can't tell; try configured names blindly

    seen: set[str] = set()
    out: list[Candidate] = []
    for t in order:
        for m in settings.tiers[t].models:
            if m in seen or (available is not None and m not in available):
                continue
            seen.add(m)
            out.append(Candidate(t, m))
    return out


@dataclass
class Stats:
    started: float = field(default_factory=time.time)
    requests: int = 0
    errors: int = 0
    fallbacks: int = 0
    by_tier: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    by_model: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    by_method: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    latency_ms_total: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def record(self, tier: str, model: str | None, method: str, latency_ms: float,
                     fell_back: bool, error: bool = False) -> None:
        async with self._lock:
            self.requests += 1
            self.by_tier[tier] += 1
            self.by_method[method] += 1
            if fell_back:
                self.fallbacks += 1
            if error or model is None:
                self.errors += 1
                return
            self.by_model[model] += 1
            self.latency_ms_total[model] += latency_ms

    def snapshot(self) -> dict:
        return {
            "uptime_seconds": round(time.time() - self.started, 1),
            "requests": self.requests,
            "errors": self.errors,
            "fallbacks": self.fallbacks,
            "by_tier": dict(self.by_tier),
            "by_classifier_method": dict(self.by_method),
            "by_model": {
                m: {"requests": n, "avg_latency_ms": round(self.latency_ms_total[m] / n, 1)}
                for m, n in self.by_model.items()
            },
        }
