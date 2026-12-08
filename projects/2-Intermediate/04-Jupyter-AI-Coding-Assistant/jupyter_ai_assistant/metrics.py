"""Prometheus metrics exported by the assistant API at /metrics."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

REQUESTS = Counter(
    "assistant_requests_total", "Assist requests by action, backend and outcome",
    ["action", "backend", "status"], registry=REGISTRY,
)
LATENCY = Histogram(
    "assistant_llm_latency_seconds", "End-to-end LLM latency",
    ["action", "backend"], registry=REGISTRY,
    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300),
)
TOKENS = Counter(
    "assistant_tokens_total", "Tokens processed", ["kind", "backend"], registry=REGISTRY,
)
TOKENS_PER_SECOND = Gauge(
    "assistant_completion_tokens_per_second", "Completion throughput of the most recent request",
    ["backend"], registry=REGISTRY,
)
IN_FLIGHT = Gauge("assistant_requests_in_flight", "Requests currently being generated", registry=REGISTRY)
LEMONADE_UP = Gauge("assistant_lemonade_up", "1 if Lemonade Server answered the last probe", registry=REGISTRY)
