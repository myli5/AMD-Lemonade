"""Build the narrated demo video.

Pipeline
  1. Run the JAX Monte Carlo engine for real (whatever device JAX finds: ROCm GPU or CPU).
  2. Send the results JSON to a local Lemonade Server LLM -> "AI analyst" commentary.
  3. Write per-scene narration (numbers come from step 1, scene 10 is the LLM's own words).
  4. Synthesize every narration line with Lemonade's Kokoro TTS (/audio/speech).
  5. Render animated matplotlib scenes, time each one to its voice track, encode with
     ffmpeg, then concatenate into demo/output/demo.mp4 (+ .srt subtitles, script, JSON).

Usage:  python demo/make_video.py [--quick] [--voice am_michael]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import FancyBboxPatch       # noqa: E402

import jax                                          # noqa: E402
import jax.numpy as jnp                             # noqa: E402
import numpy as np                                  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_engine import backend, benchmark, lemonade  # noqa: E402
from mc_engine.__main__ import OPT, PORT, run_all   # noqa: E402
from mc_engine.models import black_scholes, gbm_paths, portfolio_losses, price_european  # noqa: E402

OUT = ROOT / "demo" / "output"
# Layout is authored on a 12.8 x 7.2 in figure; output resolution only changes the DPI.
FIG_W, FIG_H, FPS = 12.8, 7.2, 24
RESOLUTIONS = {"720p": 100, "1080p": 150, "4k": 300}
DPI = RESOLUTIONS["4k"]
W, H = round(FIG_W * DPI), round(FIG_H * DPI)

# Dark-mode chart tokens (validated categorical palette, dark steps).
BG, PANEL = "#191919", "#222222"
TXT, TXT2, GRID = "#efefef", "#9c9c9c", "#383838"
BLUE, ORANGE, AQUA, VIOLET = "#338ced", "#e76624", "#00a888", "#9887ef"
CRIT, WARN = "#dc3c3d", "#fbb315"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TXT, "axes.labelcolor": TXT2, "axes.edgecolor": GRID,
    "xtick.color": TXT2, "ytick.color": TXT2, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def millions(n):
    return f"{n / 1e6:.1f} million" if n >= 1e6 else f"{n:,}"


def money(x):
    return f"${x / 1e3:,.0f}K" if abs(x) < 1e6 else f"${x / 1e6:,.2f}M"


# --------------------------------------------------------------------------- #
# 1. Simulation data
# --------------------------------------------------------------------------- #
def compute(quick: bool) -> dict:
    n = 1 << (22 if quick else 24)
    log(f"running engine with {n:,} paths ...")
    res = run_all(n)

    key = jax.random.key(42)
    # convergence study
    conv = []
    for i, e in enumerate(range(8, 23 if quick else 25)):
        r = price_european(jax.random.fold_in(key, i), **OPT, n_paths=1 << e)
        conv.append((1 << e, float(r.price), float(r.stderr)))
    res["convergence"] = conv
    # paths for the fan chart + terminal distribution
    fan = np.asarray(gbm_paths(jax.random.fold_in(key, 100), OPT["s0"], OPT["r"],
                               OPT["sigma"], OPT["T"], 252, 120))
    term = np.asarray(gbm_paths(jax.random.fold_in(key, 101), OPT["s0"], OPT["r"],
                                OPT["sigma"], OPT["T"], 1, 400_000)[:, -1])
    # points for the pi scatter
    pts = np.asarray(jax.random.uniform(jax.random.fold_in(key, 102), (6000, 2)))
    # VaR loss histogram (bin on device, ship only counts)
    arr = {k: jnp.asarray(v) for k, v in PORT.items() if k not in ("names", "horizon_days")}
    losses = portfolio_losses(jax.random.fold_in(key, 103), arr["values"], arr["mu"],
                              arr["vol"], arr["corr"], PORT["horizon_days"], 1 << 22)
    lo, hi = float(jnp.quantile(losses, 0.0005)), float(jnp.quantile(losses, 0.9995))
    counts, edges = jnp.histogram(losses, bins=110, range=(lo, hi))
    log("benchmarking NumPy vs JAX ...")
    sizes = (1 << 20, 1 << 22, 1 << 24) if quick else (1 << 20, 1 << 22, 1 << 24, 1 << 26)
    res["benchmark"] = benchmark.run(sizes=sizes, repeats=2 if quick else 3)
    viz = dict(fan=fan, term=term, pts=pts, hist=(np.asarray(counts), np.asarray(edges)))
    return res, viz


# --------------------------------------------------------------------------- #
# 2. Scene renderers: draw(fig, p) where p in [0, 1] is animation progress
# --------------------------------------------------------------------------- #
def chrome(fig, title, idx, total, subtitle=None):
    fig.text(0.04, 0.925, title, fontsize=26, weight="bold", color=TXT)
    if subtitle:
        fig.text(0.04, 0.88, subtitle, fontsize=14, color=TXT2)
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.06, 0.06], color=GRID, lw=1))
    fig.text(0.04, 0.03, "GPU-Accelerated Monte Carlo  ·  JAX + Lemonade + AMD ROCm",
             fontsize=11, color=TXT2)
    fig.text(0.96, 0.03, f"{idx}/{total}", fontsize=11, color=TXT2, ha="right")


def ease(p):
    p = min(max(p, 0.0), 1.0)
    return 1 - (1 - p) ** 3


def scene_title(fig, p, ctx):
    a = ease(p * 2)
    fig.text(0.5, 0.60, "GPU-Accelerated", fontsize=46, weight="bold", ha="center", alpha=a)
    fig.text(0.5, 0.50, "Monte Carlo Simulation Engine", fontsize=46, weight="bold",
             ha="center", alpha=a)
    b = ease(p * 2 - 0.5)
    for x, (label, col) in zip((0.335, 0.5, 0.69),
                               (("JAX", BLUE), ("Lemonade", WARN), ("AMD ROCm", CRIT))):
        fig.text(x, 0.36, label, fontsize=24, ha="center", color=TXT, alpha=b,
                 bbox=dict(boxstyle="round,pad=0.6", fc=PANEL, ec=col, lw=2, alpha=b))
    fig.text(0.5, 0.20, "jit · vmap · grad on XLA   ·   local LLM + TTS   ·   open GPU stack",
             fontsize=15, color=TXT2, ha="center", alpha=b)


def scene_arch(fig, p, ctx):
    chrome(fig, "Architecture", *ctx["idx"], "One Python codebase, compiled for the AMD GPU")
    boxes = [
        (0.06, 0.62, "Model code (Python)", "pricing · paths · VaR", BLUE),
        (0.06, 0.44, "JAX transforms", "jit · vmap · grad · lax.scan", BLUE),
        (0.06, 0.26, "XLA compiler", "fused kernels, no Python loop", BLUE),
        (0.40, 0.26, "ROCm / HIP runtime", "AMD open GPU stack", CRIT),
        (0.40, 0.44, "AMD GPU", "Radeon · Instinct · Ryzen AI Max", CRIT),
        (0.72, 0.44, "Lemonade Server", "local, OpenAI-compatible API", WARN),
        (0.72, 0.62, "Qwen3-4B LLM", "AI risk analyst", WARN),
        (0.72, 0.26, "Kokoro TTS", "this narration", WARN),
    ]
    n_show = p * (len(boxes) + 1.5)
    for i, (x, y, t1, t2, col) in enumerate(boxes):
        a = ease(n_show - i)
        if a <= 0:
            continue
        fig.add_artist(FancyBboxPatch((x, y), 0.24, 0.13, boxstyle="round,pad=0.008,rounding_size=0.015",
                                      transform=fig.transFigure, fc=PANEL, ec=col, lw=2, alpha=a))
        fig.text(x + 0.12, y + 0.08, t1, ha="center", fontsize=15, weight="bold", alpha=a)
        fig.text(x + 0.12, y + 0.035, t2, ha="center", fontsize=11.5, color=TXT2, alpha=a)
    arrows = [((0.18, 0.62), (0.18, 0.575)), ((0.18, 0.44), (0.18, 0.395)),
              ((0.30, 0.325), (0.40, 0.325)), ((0.52, 0.39), (0.52, 0.44)),
              ((0.64, 0.505), (0.72, 0.505)), ((0.84, 0.57), (0.84, 0.62)),
              ((0.84, 0.44), (0.84, 0.39))]
    for i, (s, e) in enumerate(arrows):
        if n_show - i - 1 > 0:
            fig.add_artist(plt.matplotlib.patches.FancyArrowPatch(
                s, e, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                color=TXT2, lw=1.6, alpha=ease(n_show - i - 1)))
    if p > 0.85:
        fig.text(0.68, 0.585, "results JSON", fontsize=10, color=TXT2, ha="center",
                 alpha=ease((p - 0.85) * 6))


def scene_backend(fig, p, ctx):
    b = ctx["res"]["backend"]
    chrome(fig, "Device detection", *ctx["idx"], "mc_engine.backend.detect()")
    rows = [("Active backend", b["platform"].upper()), ("Device", b["device_kind"]),
            ("Device count", str(b["device_count"])), ("JAX version", b["jax_version"]),
            ("Host GPU", ctx["host_gpu"])]
    for i, (k, v) in enumerate(rows):
        a = ease(p * 4 - i * 0.5)
        fig.text(0.08, 0.72 - i * 0.085, k, fontsize=18, color=TXT2, alpha=a)
        fig.text(0.36, 0.72 - i * 0.085, v, fontsize=18, weight="bold", alpha=a,
                 family="DejaVu Sans Mono")
    a = ease(p * 3 - 2)
    note = ("Running on the AMD ROCm GPU backend." if b["is_rocm"] else
            "JAX's ROCm wheels are Linux-only, so this Windows recording uses XLA's CPU backend.\n"
            "The identical code runs on the AMD GPU via the rocm/jax Docker image or WSL2:\n"
            "  docker compose -f docker/docker-compose.yml run mc")
    fig.text(0.08, 0.17, note, fontsize=14, color=TXT, alpha=a, linespacing=1.6,
             family="DejaVu Sans Mono",
             bbox=dict(boxstyle="round,pad=0.8", fc=PANEL, ec=GRID, alpha=a))


def scene_pi(fig, p, ctx):
    pts = ctx["viz"]["pts"]
    r = ctx["res"]["pi"]
    chrome(fig, "Warm-up: estimating π", *ctx["idx"],
           "Random points in the unit square; the fraction inside the quarter circle → π/4")
    ax = fig.add_axes([0.06, 0.1, 0.42, 0.72])
    n = max(1, int(ease(p) * len(pts)))
    xy = pts[:n]
    inside = (xy ** 2).sum(1) <= 1
    ax.scatter(*xy[inside].T, s=4, c=BLUE, lw=0)
    ax.scatter(*xy[~inside].T, s=4, c="#6b6b6b", lw=0)
    t = np.linspace(0, np.pi / 2, 200)
    ax.plot(np.cos(t), np.sin(t), color=TXT, lw=2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    est = 4 * inside.mean()
    fig.text(0.56, 0.68, f"Live estimate from the {n:,} points shown", fontsize=15, color=TXT2)
    fig.text(0.56, 0.59, f"{est:.4f}", fontsize=30, family="DejaVu Sans Mono")
    if p > 0.7:
        a = ease((p - 0.7) * 4)
        fig.text(0.56, 0.45, "Engine estimate (lax.scan batches)", fontsize=15, color=TXT2, alpha=a)
        fig.text(0.56, 0.36, f"{r['estimate']:.6f}", fontsize=34, weight="bold", alpha=a,
                 family="DejaVu Sans Mono")
        fig.text(0.56, 0.29, f"{r['samples']:,} samples   ·   error {abs(r['estimate'] - math.pi):.1e}",
                 fontsize=14, color=TXT2, alpha=a)


def scene_paths(fig, p, ctx):
    fan, term = ctx["viz"]["fan"], ctx["viz"]["term"]
    chrome(fig, "Geometric Brownian motion paths", *ctx["idx"],
           f"S₀ = {OPT['s0']:.0f}, σ = {OPT['sigma']:.0%}, r = {OPT['r']:.0%}, 252 daily steps, generated with jax.random")
    ax = fig.add_axes([0.07, 0.16, 0.62, 0.64])
    steps = max(2, int(ease(p) * fan.shape[1]))
    x = np.arange(fan.shape[1]) / 252
    ax.plot(x[:steps], fan[:, :steps].T, color=BLUE, lw=0.8, alpha=0.35)
    ax.plot(x[:steps], fan[:, :steps].mean(0), color=ORANGE, lw=2.5, label="mean of paths")
    ax.axhline(OPT["k"], color=TXT2, lw=1, ls="--")
    ax.text(0.01, OPT["k"] + 1.5, f"strike K = {OPT['k']:.0f}", color=TXT2, fontsize=12)
    ax.set_xlim(0, 1); ax.set_ylim(40, 200)
    ax.set_xlabel("time (years)"); ax.set_ylabel("asset price"); ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=False)
    ax2 = fig.add_axes([0.72, 0.16, 0.24, 0.64], sharey=ax)
    cnt, edges = np.histogram(term, bins=80, range=(40, 200))
    g = ease(p * 1.4 - 0.4)
    ax2.barh(edges[:-1], cnt * g, height=np.diff(edges) * 0.85, align="edge", color=BLUE)
    ax2.set_xlim(0, cnt.max() * 1.05); ax2.set_xticks([])
    ax2.tick_params(labelleft=False); ax2.spines["left"].set_visible(False)
    ax2.set_title("terminal distribution\n400,000 paths", fontsize=12, color=TXT2)


def scene_convergence(fig, p, ctx):
    conv = np.array(ctx["res"]["convergence"])
    bs = ctx["res"]["european_call"]["black_scholes"]
    chrome(fig, "European call: Monte Carlo → Black-Scholes", *ctx["idx"],
           "Antithetic variates, exact terminal sampling, 95% confidence band")
    ax = fig.add_axes([0.08, 0.17, 0.58, 0.62])
    k = max(1, int(math.ceil(ease(p) * len(conv))))
    n, pr, se = conv[:k].T
    ax.fill_between(n, pr - 1.96 * se, pr + 1.96 * se, color=ORANGE, alpha=0.25, lw=0)
    ax.plot(n, pr, color=ORANGE, lw=2, marker="o", ms=8, mec=BG, mew=2, label="Monte Carlo (JAX)")
    ax.axhline(bs, color=BLUE, lw=2, ls="--", label=f"Black-Scholes {bs:.4f}")
    ax.set_xscale("log", base=2); ax.set_xlim(conv[0, 0] / 1.5, conv[-1, 0] * 1.5)
    span = max(abs(conv[:3, 1] - bs).max() + 2 * conv[0, 2], 0.3)
    ax.set_ylim(bs - span, bs + span)
    ax.set_xlabel("number of paths"); ax.set_ylabel("option price"); ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=False)
    e = ctx["res"]["european_call"]
    a = ease(p * 2 - 1)
    lines = [("paths", f"{e['paths']:,}"), ("MC price", f"{e['mc_price']:.4f}"),
             ("std. error", f"{e['stderr']:.4f}"), ("Black-Scholes", f"{e['black_scholes']:.4f}"),
             ("|error|", f"{e['abs_error']:.4f}"),
             ("error / s.e.", f"{e['abs_error'] / e['stderr']:.1f}σ")]
    for i, (lab, v) in enumerate(lines):
        fig.text(0.71, 0.72 - i * 0.075, lab, fontsize=15, color=TXT2, alpha=a)
        fig.text(0.95, 0.72 - i * 0.075, v, fontsize=17, ha="right", alpha=a,
                 family="DejaVu Sans Mono", weight="bold")


def scene_greeks(fig, p, ctx):
    g = ctx["res"]["greeks"]
    chrome(fig, "Greeks by automatic differentiation", *ctx["idx"],
           "jax.grad through the whole simulation - pathwise estimator, no bump-and-reprice")
    code = ("price = lambda s0, sigma, r: mc_price(key, s0, K, r, sigma, T)\n"
            "delta, vega, rho = jax.grad(price, argnums=(0, 1, 2))(s0, sigma, r)")
    fig.text(0.06, 0.70, code, family="DejaVu Sans Mono", fontsize=14, color=TXT, linespacing=1.7,
             bbox=dict(boxstyle="round,pad=0.8", fc=PANEL, ec=GRID))
    cols = [0.08, 0.32, 0.55, 0.78]
    heads = ["Greek", "JAX autodiff MC", "Analytic (BS)", "Relative error"]
    for x, h in zip(cols, heads):
        fig.text(x, 0.52, h, fontsize=15, color=TXT2, weight="bold")
    fig.add_artist(plt.Line2D([0.07, 0.94], [0.50, 0.50], color=GRID, lw=1))
    for i, name in enumerate(["delta", "vega", "rho"]):
        a = ease(p * 4 - 0.5 - i * 0.6)
        mc, an = g[name]["autodiff_mc"], g[name]["analytic"]
        y = 0.41 - i * 0.1
        vals = [name.capitalize(), f"{mc:.4f}", f"{an:.4f}", f"{abs(mc - an) / abs(an):.3%}"]
        for x, v in zip(cols, vals):
            fig.text(x, y, v, fontsize=20, alpha=a,
                     family="DejaVu Sans Mono" if x > 0.1 else "DejaVu Sans")


def scene_var(fig, p, ctx):
    counts, edges = ctx["viz"]["hist"]
    v = ctx["res"]["portfolio_var"]
    chrome(fig, "Portfolio risk: 10-day Value-at-Risk", *ctx["idx"],
           "4 correlated assets (Cholesky), 4.2 million scenarios, losses binned on-device")
    ax = fig.add_axes([0.07, 0.17, 0.6, 0.62])
    c = (edges[:-1] + edges[1:]) / 2 / 1e3
    g = ease(p * 1.5)
    tail = c >= v["VaR_99"] / 1e3
    ax.bar(c[~tail], counts[~tail] * g, width=np.diff(edges)[0] / 1e3 * 0.8, color=BLUE)
    ax.bar(c[tail], counts[tail] * g, width=np.diff(edges)[0] / 1e3 * 0.8, color=CRIT)
    ax.set_ylim(0, counts.max() * 1.1); ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("10-day loss ($ thousands)   ←  gains  |  losses  →")
    if p > 0.5:
        a = ease((p - 0.5) * 4)
        for val, lab, ls in ((v["VaR_99"], "VaR 99%", "-"), (v["CVaR_99"], "CVaR 99%", ":")):
            ax.axvline(val / 1e3, color=TXT, lw=1.6, ls=ls, alpha=a)
            ax.text(val / 1e3 + (edges[-1] - edges[0]) / 1e3 * 0.012, counts.max() * (0.62 if ls == "-" else 0.42), f"{lab}\n{money(val)}",
                    fontsize=12, color=TXT, alpha=a, bbox=dict(fc=BG, ec="none", pad=2))
    a = ease(p * 2 - 0.3)
    fig.text(0.71, 0.75, "Portfolio  ($9.0M)", fontsize=15, color=TXT2, alpha=a)
    for i, (name, val) in enumerate(v["assets"].items()):
        fig.text(0.71, 0.69 - i * 0.05, name, fontsize=14, alpha=a)
        fig.text(0.95, 0.69 - i * 0.05, money(val), fontsize=14, ha="right", alpha=a,
                 family="DejaVu Sans Mono")
    a2 = ease(p * 2 - 0.9)
    for i, (lab, val) in enumerate((("99% VaR", money(v["VaR_99"])),
                                    ("99% CVaR", money(v["CVaR_99"])),
                                    ("Asian call price", f"{ctx['res']['asian_call']['mc_price']:.4f}"))):
        fig.text(0.71, 0.42 - i * 0.07, lab, fontsize=14, color=TXT2, alpha=a2)
        fig.text(0.95, 0.42 - i * 0.07, val, fontsize=17, ha="right", weight="bold",
                 alpha=a2, family="DejaVu Sans Mono")
    fig.text(0.71, 0.13, "red bars = worst 1% of scenarios", fontsize=12, color=TXT2, alpha=a2)


def scene_bench(fig, p, ctx):
    rows = ctx["res"]["benchmark"]
    b = ctx["res"]["backend"]
    chrome(fig, "Throughput: NumPy vs JAX", *ctx["idx"],
           f"European call, same algorithm, best of 3 runs after warm-up · JAX device: {b['platform'].upper()}")
    ax = fig.add_axes([0.08, 0.16, 0.86, 0.62])
    x = np.arange(len(rows)); w = 0.36; g = ease(p * 1.3)
    npv = np.array([r["numpy_mpaths_s"] for r in rows]); jxv = np.array([r["jax_mpaths_s"] for r in rows])
    ax.bar(x - w / 2 - 0.01, npv * g, w, color=ORANGE, label="NumPy (vectorised)")
    ax.bar(x + w / 2 + 0.01, jxv * g, w, color=BLUE, label="JAX jit + lax.scan")
    ax.set_xticks(x, [f"{r['n_paths'] / 1e6:.1f}M paths" for r in rows])
    ax.set_ylabel("million paths / second"); ax.grid(axis="y")
    ax.set_ylim(0, jxv.max() * 1.25)
    ax.legend(loc="upper left", frameon=False, ncols=2)
    if p > 0.6:
        a = ease((p - 0.6) * 4)
        for xi, r in zip(x, rows):
            ax.text(xi + w / 2, r["jax_mpaths_s"] * 1.03, f"{r['speedup']:.1f}×", ha="center",
                    fontsize=15, weight="bold", alpha=a)


def scene_analyst(fig, p, ctx):
    chrome(fig, "Lemonade AI risk analyst", *ctx["idx"],
           f"{lemonade.CHAT_MODEL} on Lemonade Server - runs locally, results never leave the machine")
    text = ctx["analysis"]
    n = int(ease(p * 1.15) * len(text)) if p < 1 else len(text)
    wrapped = "\n".join(textwrap.fill(par, 82) for par in text[:n].split("\n"))
    fig.text(0.06, 0.80, wrapped + ("▌" if p < 0.95 else ""), fontsize=17, va="top", parse_math=False,
             linespacing=1.55, color=TXT)
    fig.text(0.06, 0.10, "POST /api/v1/chat/completions  ←  engine results JSON",
             family="DejaVu Sans Mono", fontsize=12, color=TXT2)


def scene_outro(fig, p, ctx):
    chrome(fig, "Run it yourself", *ctx["idx"])
    cmds = [("pip install -e .", "CPU / any XLA backend"),
            ("docker compose -f docker/docker-compose.yml run mc", "AMD ROCm GPU"),
            ("python -m mc_engine all", "every model, JSON out"),
            ("python -m mc_engine explain", "+ Lemonade AI analyst"),
            ("python -m mc_engine bench", "NumPy vs JAX"),
            ("python demo/make_video.py", "rebuild this video")]
    cmds = [f"{c:<52}# {note}" for c, note in cmds]
    for i, c in enumerate(cmds):
        a = ease(p * 3 - i * 0.3)
        fig.text(0.06, 0.74 - i * 0.075, "$ " + c, family="DejaVu Sans Mono", fontsize=14, alpha=a,
                 parse_math=False)
    a = ease(p * 2 - 1)
    fig.text(0.5, 0.17, "JAX  ·  Lemonade  ·  AMD ROCm", fontsize=26, weight="bold",
             ha="center", alpha=a)


# --------------------------------------------------------------------------- #
# 3. Narration
# --------------------------------------------------------------------------- #
def narration(res, analysis):
    b, e, g = res["backend"], res["european_call"], res["greeks"]
    v, bench = res["portfolio_var"], res["benchmark"]
    big = bench[-1]
    dev = ("an AMD GPU through Rock M" if b["is_rocm"] else
           "the CPU, because JAX's Rock M build is Linux only. "
           "The exact same code runs on the AMD GPU inside the Rock M JAX Docker container or under WSL")
    return [
        ("title", scene_title, 0.6,
         "This is a GPU accelerated Monte Carlo simulation engine, built on JAX, "
         "AMD's Lemonade Server, and the Rock M open GPU software stack."),
        ("arch", scene_arch, 0.9,
         "The models are plain Python. JAX traces them, and its jit, vmap and grad transforms hand "
         "the program to the XLA compiler, which fuses it into a few kernels for the Rock M and HIP "
         "runtime on an AMD GPU. The results go to Lemonade Server, which runs a local language "
         "model as an AI risk analyst and the Kokoro voice you are hearing now."),
        ("backend", scene_backend, 0.6,
         f"First, the engine checks which device JAX can see. This recording ran on {dev}."),
        ("pi", scene_pi, 0.85,
         "A warm-up. Throw random points at a square and count how many land inside the quarter "
         f"circle. Streaming {millions(res['pi']['samples'])} samples through batched scans gives "
         f"pi to within {abs(res['pi']['estimate'] - math.pi):.1e}."),
        ("paths", scene_paths, 0.8,
         "Now finance. Each line is one simulated stock price, following geometric Brownian motion "
         "with twenty percent volatility over 252 trading days. On the right is the terminal "
         "price distribution from four hundred thousand paths."),
        ("convergence", scene_convergence, 0.85,
         "Pricing a European call with antithetic variates, the Monte Carlo estimate converges onto "
         f"the Black-Scholes value as paths increase. With {millions(e['paths'])} paths the price is "
         f"{e['mc_price']:.3f} against an exact {e['black_scholes']:.3f}, within "
         f"{e['abs_error'] / e['stderr']:.1f} standard errors."),
        ("greeks", scene_greeks, 0.7,
         "Because the whole simulation is differentiable, jax dot grad gives the Greeks directly. "
         f"Delta, vega and rho all match the analytic values to within "
         f"{max(abs(g[n]['autodiff_mc'] - g[n]['analytic']) / g[n]['analytic'] for n in ('delta', 'vega', 'rho')):.2%}, "
         "with no bump and reprice."),
        ("var", scene_var, 0.8,
         "For risk, four correlated assets are simulated together using a Cholesky factor. Over a "
         f"ten day horizon, the ninety-nine percent value at risk is about {v['VaR_99'] / 1e3:,.0f} "
         f"thousand dollars, and the expected shortfall beyond it is {v['CVaR_99'] / 1e3:,.0f} thousand. "
         f"The same engine prices a path-dependent Asian option at {res['asian_call']['mc_price']:.2f}."),
        ("bench", scene_bench, 0.75,
         f"Speed. Against vectorised NumPy on the same hardware, the compiled JAX kernel processes "
         f"{big['jax_mpaths_s']:,.0f} million paths per second, {big['speedup']:.1f} times faster at "
         f"{millions(big['n_paths'])} paths. On a Rock M GPU, that gap widens further."),
        ("analyst", scene_analyst, 0.9, analysis),
        ("outro", scene_outro, 0.6,
         "One Python codebase, compiled by JAX for AMD GPUs, explained and narrated locally by "
         "Lemonade. Everything you saw is reproducible from the repository."),
    ]


def display_text(s):
    return s.replace("Rock M", "ROCm")


# --------------------------------------------------------------------------- #
# 4. Audio + video plumbing
# --------------------------------------------------------------------------- #
# Spoken-only respellings: Kokoro spells out all-caps words letter by letter.
PRONOUNCE = [(re.compile(r"(?<![\w-])jax(?![\w-])", re.I), "Jacks")]


def spoken(text):
    for pat, say in PRONOUNCE:
        text = pat.sub(say, text)
    return text


def tts(text, path, voice):
    text = spoken(text)
    try:
        lemonade.speak(text, str(path), voice=voice)
        return "lemonade-kokoro"
    except Exception as exc:  # fall back so the build never dies on TTS
        log(f"Lemonade TTS failed ({exc}); falling back to edge-tts")
        import asyncio
        import edge_tts
        asyncio.run(edge_tts.Communicate(text, "en-US-GuyNeural").save(str(path)))
        return "edge-tts"


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def render_segment(draw, ctx, audio, seconds, anim_frac, path):
    n_anim = max(1, int(seconds * anim_frac * FPS))
    hold = seconds - n_anim / FPS
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
           "-i", str(audio),
           "-vf", f"tpad=stop_mode=clone:stop_duration={hold:.3f},format=yuv420p",
           "-af", "loudnorm=I=-16:TP=-1.5:LRA=11,apad", "-t", f"{seconds:.3f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-r", str(FPS),
           "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
    for i in range(n_anim):
        fig.clf()
        draw(fig, i / max(1, n_anim - 1), ctx)
        fig.canvas.draw()
        proc.stdin.write(fig.canvas.buffer_rgba().tobytes())
    plt.close(fig)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


def srt_time(t):
    h, rem = divmod(t, 3600); m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def build_srt(cues):
    """cues: (start, end, text). Split each narration into sentence-sized captions."""
    out, k = [], 1
    for start, end, text in cues:
        parts = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        total = sum(len(s) for s in parts) or 1
        t = start
        for s in parts:
            d = (end - start) * len(s) / total
            out.append(f"{k}\n{srt_time(t)} --> {srt_time(t + d)}\n{textwrap.fill(s, 70)}\n")
            t += d; k += 1
    return "\n".join(out)


def host_gpu():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-c",
                              "(Get-CimInstance Win32_VideoController).Name"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip().splitlines()[0]
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer paths, faster build")
    ap.add_argument("--voice", default=lemonade.TTS_VOICE)
    ap.add_argument("--resolution", choices=RESOLUTIONS, default="4k",
                    help="output size: 720p (1280x720), 1080p, 4k (3840x2160)")
    args = ap.parse_args()
    global DPI, W, H
    DPI = RESOLUTIONS[args.resolution]
    W, H = round(FIG_W * DPI), round(FIG_H * DPI)
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH")
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / "_work"
    work.mkdir(exist_ok=True)

    res, viz = compute(args.quick)
    if not lemonade.available():
        raise SystemExit(f"Lemonade Server not reachable at {lemonade.BASE_URL} - start it first")
    log(f"asking {lemonade.CHAT_MODEL} for analysis ...")
    llm_in = {k: res[k] for k in ("backend", "european_call", "greeks", "asian_call",
                                  "portfolio_var")}
    llm_in["benchmark_largest_run"] = {
        "note": "the SAME Monte Carlo algorithm implemented twice: vectorised NumPy vs JAX jit",
        **res["benchmark"][-1]}
    llm_in["note"] = ("portfolio_var: 10-day horizon, USD, 4 correlated assets worth $9M total; "
                      "greeks are computed with jax.grad through the simulation")
    analysis = lemonade.explain_results(llm_in, words=85)
    analysis = re.sub(r"\s+", " ", analysis.replace("*", "")).strip()
    log("analysis: " + analysis)

    scenes = narration(res, analysis)
    ctx = dict(res=res, viz=viz, analysis=analysis, host_gpu=host_gpu())
    segs, cues, t0, script, tts_engines = [], [], 0.0, [], set()
    for i, (name, draw, frac, text) in enumerate(scenes, 1):
        audio = work / f"{i:02d}_{name}.mp3"
        tts_engines.add(tts(text, audio, args.voice))
        seconds = duration(audio) + 0.8
        ctx["idx"] = (i, len(scenes))
        seg = work / f"{i:02d}_{name}.mp4"
        log(f"scene {i:2d}/{len(scenes)} {name:12s} {seconds:5.1f}s")
        render_segment(draw, ctx, audio, seconds, frac, seg)
        segs.append(seg)
        cues.append((t0 + 0.2, t0 + seconds - 0.6, display_text(text)))
        script.append(f"## {i}. {name}  ({srt_time(t0)[:8]})\n\n{display_text(text)}\n")
        t0 += seconds

    (work / "concat.txt").write_text("".join(f"file '{s.as_posix()}'\n" for s in segs))
    srt = OUT / "demo.srt"
    srt.write_text(build_srt(cues), encoding="utf-8")
    final = OUT / "demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(work / "concat.txt"), "-i", str(srt),
                    "-map", "0", "-map", "1", "-c", "copy", "-c:s", "mov_text",
                    "-metadata:s:s:0", "language=eng", "-movflags", "+faststart", str(final)],
                   check=True)
    (OUT / "narration_script.md").write_text(
        "# Demo narration script\n\n" + "\n".join(script), encoding="utf-8")
    res_out = {k: v for k, v in res.items()}
    res_out["lemonade_analysis"] = analysis
    res_out["tts_engine"] = sorted(tts_engines)
    (OUT / "results.json").write_text(json.dumps(res_out, indent=2), encoding="utf-8")
    log(f"done: {final}  ({t0:.0f}s, TTS: {', '.join(sorted(tts_engines))})")


if __name__ == "__main__":
    main()
