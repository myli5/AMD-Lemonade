"""Small latency-statistics helper (no numpy dependency so tests stay light)."""

from __future__ import annotations

import math


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def latency_stats(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {}
    vals = sorted(values_ms)
    n = len(vals)
    mean = sum(vals) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in vals) / n)
    return {
        "n": n,
        "mean_ms": mean,
        "std_ms": std,
        "min_ms": vals[0],
        "p50_ms": percentile(vals, 50),
        "p90_ms": percentile(vals, 90),
        "p99_ms": percentile(vals, 99),
        "max_ms": vals[-1],
    }
