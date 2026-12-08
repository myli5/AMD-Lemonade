"""Monte Carlo kernels written in pure JAX.

Every kernel is `jax.jit`-compiled through XLA, so the same code runs on an AMD
GPU via ROCm/HIP, on any other XLA GPU backend, or on CPU. Large path counts are
streamed through `lax.scan` in fixed-size batches, so device memory stays flat
no matter how many paths you ask for.
"""
from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.stats import norm


class MCResult(NamedTuple):
    price: jax.Array
    stderr: jax.Array
    n_paths: int

    def ci95(self):
        p, s = float(self.price), float(self.stderr)
        return p - 1.96 * s, p + 1.96 * s


def _plan(n_paths: int, batch: int) -> tuple[int, int]:
    """Round the path count to whole, even-sized batches (even for antithetics)."""
    batch = max(2, min(batch, n_paths))
    batch += batch % 2
    n_batches = max(1, math.ceil(n_paths / batch))
    return n_batches, batch


# --------------------------------------------------------------------------- #
# Warm-up: estimate pi
# --------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=("n_batches", "batch"))
def _pi(key, n_batches: int, batch: int):
    def body(hits, k):
        xy = jax.random.uniform(k, (batch, 2))
        return hits + jnp.sum(jnp.sum(xy * xy, axis=1) <= 1.0, dtype=jnp.int32), None

    hits, _ = lax.scan(body, jnp.int32(0), jax.random.split(key, n_batches))
    return 4.0 * hits / (n_batches * batch)


def estimate_pi(key, n_samples: int, batch: int = 1 << 22) -> float:
    nb, b = _plan(n_samples, batch)
    return float(_pi(key, nb, b))


# --------------------------------------------------------------------------- #
# Geometric Brownian motion paths (for plots and path-dependent payoffs)
# --------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=("n_paths", "n_steps"))
def gbm_paths(key, s0, mu, sigma, T, n_steps: int, n_paths: int):
    """Return an (n_paths, n_steps + 1) array of GBM price paths."""
    dt = T / n_steps
    z = jax.random.normal(key, (n_paths, n_steps))
    log_inc = (mu - 0.5 * sigma**2) * dt + sigma * jnp.sqrt(dt) * z
    log_path = jnp.concatenate([jnp.zeros((n_paths, 1)), jnp.cumsum(log_inc, axis=1)], axis=1)
    return s0 * jnp.exp(log_path)


# --------------------------------------------------------------------------- #
# European option: exact terminal sampling + antithetic variates
# --------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=("n_batches", "batch", "is_call"))
def _european(key, s0, k, r, sigma, T, n_batches: int, batch: int, is_call: bool):
    half = batch // 2
    drift = (r - 0.5 * sigma**2) * T
    vol = sigma * jnp.sqrt(T)

    def payoff(z):
        st = s0 * jnp.exp(drift + vol * z)
        return jnp.maximum(st - k, 0.0) if is_call else jnp.maximum(k - st, 0.0)

    def body(carry, kk):
        z = jax.random.normal(kk, (half,))
        pair = 0.5 * (payoff(z) + payoff(-z))        # antithetic pair average
        s1, s2 = carry
        return (s1 + jnp.mean(pair), s2 + jnp.mean(pair * pair)), None

    (s1, s2), _ = lax.scan(body, (jnp.zeros(()), jnp.zeros(())), jax.random.split(key, n_batches))
    m1, m2 = s1 / n_batches, s2 / n_batches
    n_pairs = n_batches * half
    disc = jnp.exp(-r * T)
    stderr = disc * jnp.sqrt(jnp.maximum(m2 - m1 * m1, 0.0) / n_pairs)
    return disc * m1, stderr


def price_european(key, s0, k, r, sigma, T, n_paths: int, is_call: bool = True,
                   batch: int = 1 << 20) -> MCResult:
    nb, b = _plan(n_paths, batch)
    price, se = _european(key, s0, k, r, sigma, T, nb, b, is_call)
    return MCResult(price, se, nb * b)


def black_scholes(s0, k, r, sigma, T, is_call: bool = True):
    d1 = (jnp.log(s0 / k) + (r + 0.5 * sigma**2) * T) / (sigma * jnp.sqrt(T))
    d2 = d1 - sigma * jnp.sqrt(T)
    if is_call:
        return s0 * norm.cdf(d1) - k * jnp.exp(-r * T) * norm.cdf(d2)
    return k * jnp.exp(-r * T) * norm.cdf(-d2) - s0 * norm.cdf(-d1)


def bs_greeks(s0, k, r, sigma, T):
    """Analytic call delta / vega / rho, for checking the autodiff Greeks."""
    d1 = (jnp.log(s0 / k) + (r + 0.5 * sigma**2) * T) / (sigma * jnp.sqrt(T))
    d2 = d1 - sigma * jnp.sqrt(T)
    return {
        "delta": norm.cdf(d1),
        "vega": s0 * norm.pdf(d1) * jnp.sqrt(T),
        "rho": k * T * jnp.exp(-r * T) * norm.cdf(d2),
    }


def mc_greeks(key, s0, k, r, sigma, T, n_paths: int = 1 << 22, batch: int = 1 << 20):
    """Pathwise Greeks: differentiate *through the simulation* with jax.grad.

    The same random numbers are reused for every partial derivative, which is the
    pathwise (infinitesimal perturbation) estimator - no finite-difference bumps.
    """
    nb, b = _plan(n_paths, batch)

    def price(s0_, sigma_, r_):
        return _european(key, s0_, k, r_, sigma_, T, nb, b, True)[0]

    d_s, d_sigma, d_r = jax.grad(price, argnums=(0, 1, 2))(s0, sigma, r)
    return {"delta": d_s, "vega": d_sigma, "rho": d_r}


# --------------------------------------------------------------------------- #
# Asian (arithmetic-average) call: path dependent, full time stepping
# --------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=("n_batches", "batch", "n_steps"))
def _asian(key, s0, k, r, sigma, T, n_steps: int, n_batches: int, batch: int):
    def body(carry, kk):
        paths = gbm_paths(kk, s0, r, sigma, T, n_steps, batch)
        avg = jnp.mean(paths[:, 1:], axis=1)
        pay = jnp.maximum(avg - k, 0.0)
        s1, s2 = carry
        return (s1 + jnp.mean(pay), s2 + jnp.mean(pay * pay)), None

    (s1, s2), _ = lax.scan(body, (jnp.zeros(()), jnp.zeros(())), jax.random.split(key, n_batches))
    m1, m2 = s1 / n_batches, s2 / n_batches
    disc = jnp.exp(-r * T)
    return disc * m1, disc * jnp.sqrt(jnp.maximum(m2 - m1 * m1, 0.0) / (n_batches * batch))


def price_asian(key, s0, k, r, sigma, T, n_steps: int = 252, n_paths: int = 1 << 20,
                batch: int = 1 << 15) -> MCResult:
    nb, b = _plan(n_paths, batch)
    price, se = _asian(key, s0, k, r, sigma, T, n_steps, nb, b)
    return MCResult(price, se, nb * b)


# --------------------------------------------------------------------------- #
# Portfolio Value-at-Risk with correlated assets (Cholesky)
# --------------------------------------------------------------------------- #
@partial(jax.jit, static_argnames=("n_paths",))
def portfolio_losses(key, values, mu, vol, corr, horizon_days, n_paths: int):
    """Simulate P&L losses of a multi-asset portfolio over `horizon_days`."""
    t = horizon_days / 252.0
    chol = jnp.linalg.cholesky(corr)
    z = jax.random.normal(key, (n_paths, values.shape[0])) @ chol.T
    growth = jnp.exp((mu - 0.5 * vol**2) * t + vol * jnp.sqrt(t) * z)
    pnl = (growth - 1.0) @ values
    return -pnl  # positive number = loss


def var_cvar(losses, alpha: float = 0.99):
    var = jnp.quantile(losses, alpha)
    cvar = jnp.mean(losses, where=losses >= var)
    return var, cvar
