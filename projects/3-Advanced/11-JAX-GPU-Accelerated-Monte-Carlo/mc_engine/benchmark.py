"""Throughput benchmark: vectorised NumPy vs JIT-compiled JAX (on whatever device JAX sees)."""
from __future__ import annotations

import time

import jax
import numpy as np

from .models import price_european

PARAMS = dict(s0=100.0, k=105.0, r=0.03, sigma=0.2, T=1.0)


def numpy_european(n_paths: int, seed: int = 0, batch: int = 1 << 20) -> float:
    rng = np.random.default_rng(seed)
    p = PARAMS
    drift = (p["r"] - 0.5 * p["sigma"] ** 2) * p["T"]
    vol = p["sigma"] * np.sqrt(p["T"])
    total, done = 0.0, 0
    while done < n_paths:
        n = min(batch, n_paths - done) // 2
        z = rng.standard_normal(n, dtype=np.float32)
        a = np.maximum(p["s0"] * np.exp(drift + vol * z) - p["k"], 0.0)
        b = np.maximum(p["s0"] * np.exp(drift - vol * z) - p["k"], 0.0)
        total += float(np.sum(0.5 * (a + b)))
        done += 2 * n
    return np.exp(-p["r"] * p["T"]) * total / (done / 2)


def jax_european(n_paths: int, seed: int = 0) -> float:
    res = price_european(jax.random.key(seed), **PARAMS, n_paths=n_paths)
    return float(res.price.block_until_ready())


def _time(fn, n, repeats=3):
    fn(n)  # warm-up: JIT compile / page in
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(n)
        best = min(best, time.perf_counter() - t0)
    return best


def run(sizes=(1 << 20, 1 << 22, 1 << 24, 1 << 26), repeats=3, verbose=True):
    rows = []
    for n in sizes:
        t_np = _time(numpy_european, n, repeats)
        t_jx = _time(jax_european, n, repeats)
        row = dict(n_paths=n, numpy_s=t_np, jax_s=t_jx,
                   numpy_mpaths_s=n / t_np / 1e6, jax_mpaths_s=n / t_jx / 1e6,
                   speedup=t_np / t_jx)
        rows.append(row)
        if verbose:
            print(f"{n:>12,d} paths | NumPy {t_np*1e3:9.1f} ms | JAX {t_jx*1e3:9.1f} ms"
                  f" | {row['speedup']:5.2f}x")
    return rows


if __name__ == "__main__":
    run()
