"""Command line: `python -m mc_engine [all|pi|european|greeks|asian|var|bench|explain]`."""
from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp

from . import backend, lemonade
from .models import (black_scholes, bs_greeks, estimate_pi, mc_greeks, portfolio_losses,
                     price_asian, price_european, var_cvar)

OPT = dict(s0=100.0, k=105.0, r=0.03, sigma=0.2, T=1.0)
PORT = dict(
    names=["Equities", "Bonds", "Gold", "Crypto"],
    values=[4.0e6, 3.0e6, 1.5e6, 0.5e6],
    mu=[0.07, 0.03, 0.04, 0.15],
    vol=[0.18, 0.06, 0.15, 0.65],
    corr=[[1.0, -0.2, 0.05, 0.4],
          [-0.2, 1.0, 0.25, -0.1],
          [0.05, 0.25, 1.0, 0.1],
          [0.4, -0.1, 0.1, 1.0]],
    horizon_days=10,
)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    return out, time.perf_counter() - t0


def run_all(n_paths: int = 1 << 24, seed: int = 0) -> dict:
    key = jax.random.key(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    out = {"backend": backend.detect().as_dict()}

    pi, t = timed(lambda: estimate_pi(k1, n_paths))
    out["pi"] = {"estimate": float(pi), "samples": n_paths, "seconds_incl_jit": t}

    res, t = timed(lambda: price_european(k2, **OPT, n_paths=n_paths))
    bs = float(black_scholes(**OPT))
    out["european_call"] = {**OPT, "mc_price": float(res.price), "stderr": float(res.stderr),
                            "black_scholes": bs, "abs_error": abs(float(res.price) - bs),
                            "paths": res.n_paths, "seconds_incl_jit": t}

    g, t = timed(lambda: mc_greeks(k3, **OPT))
    ga = bs_greeks(**OPT)
    out["greeks"] = {n: {"autodiff_mc": float(g[n]), "analytic": float(ga[n])} for n in g}
    out["greeks"]["seconds_incl_jit"] = t

    a, t = timed(lambda: price_asian(k4, **OPT, n_steps=252, n_paths=1 << 20))
    out["asian_call"] = {"mc_price": float(a.price), "stderr": float(a.stderr),
                         "paths": a.n_paths, "steps": 252, "seconds_incl_jit": t}

    arr = {k: jnp.asarray(v) for k, v in PORT.items() if k not in ("names", "horizon_days")}
    losses, t = timed(lambda: portfolio_losses(k5, arr["values"], arr["mu"], arr["vol"],
                                               arr["corr"], PORT["horizon_days"], 1 << 22))
    var, cvar = var_cvar(losses, 0.99)
    out["portfolio_var"] = {"assets": dict(zip(PORT["names"], PORT["values"])),
                            "horizon_days": PORT["horizon_days"], "paths": 1 << 22,
                            "VaR_99": float(var), "CVaR_99": float(cvar), "seconds_incl_jit": t}
    return out


def main():
    ap = argparse.ArgumentParser(prog="mc_engine")
    ap.add_argument("cmd", nargs="?", default="all",
                    choices=["all", "backend", "bench", "explain"])
    ap.add_argument("--paths", type=int, default=1 << 24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="write results to this file")
    args = ap.parse_args()

    if args.cmd == "backend":
        print(backend.detect().label())
        return
    if args.cmd == "bench":
        from .benchmark import run
        run()
        return

    results = run_all(args.paths, args.seed)
    print(json.dumps(results, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
    if args.cmd == "explain":
        if not lemonade.available():
            raise SystemExit(f"Lemonade Server not reachable at {lemonade.BASE_URL}")
        print("\n--- Lemonade AI analyst ---")
        print(lemonade.explain_results(results))


if __name__ == "__main__":
    main()
