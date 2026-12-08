import math

import jax
import jax.numpy as jnp
import pytest

from mc_engine import (black_scholes, bs_greeks, estimate_pi, gbm_paths, mc_greeks,
                       portfolio_losses, price_asian, price_european, var_cvar)

OPT = dict(s0=100.0, k=105.0, r=0.03, sigma=0.2, T=1.0)


def key(i=0):
    return jax.random.key(i)


def test_pi():
    assert abs(estimate_pi(key(), 1 << 22) - math.pi) < 5e-3


@pytest.mark.parametrize("is_call", [True, False])
def test_european_matches_black_scholes(is_call):
    res = price_european(key(1), **OPT, n_paths=1 << 22, is_call=is_call)
    bs = float(black_scholes(**OPT, is_call=is_call))
    assert abs(float(res.price) - bs) < 4 * float(res.stderr) + 1e-3


def test_put_call_parity():
    c = price_european(key(2), **OPT, n_paths=1 << 22, is_call=True)
    p = price_european(key(2), **OPT, n_paths=1 << 22, is_call=False)
    parity = OPT["s0"] - OPT["k"] * math.exp(-OPT["r"] * OPT["T"])
    assert abs(float(c.price - p.price) - parity) < 0.05


def test_autodiff_greeks():
    g = mc_greeks(key(3), **OPT, n_paths=1 << 22)
    a = bs_greeks(**OPT)
    assert abs(float(g["delta"] - a["delta"])) < 5e-3
    assert abs(float(g["vega"] - a["vega"])) / float(a["vega"]) < 0.01
    assert abs(float(g["rho"] - a["rho"])) / float(a["rho"]) < 0.01


def test_gbm_shape_and_martingale():
    p = gbm_paths(key(4), 100.0, 0.0, 0.2, 1.0, 50, 200_000)
    assert p.shape == (200_000, 51)
    assert abs(float(p[:, -1].mean()) - 100.0) < 0.3


def test_asian_cheaper_than_european():
    a = price_asian(key(5), **OPT, n_steps=64, n_paths=1 << 17)
    assert 0 < float(a.price) < float(black_scholes(**OPT))


def test_var_cvar_ordering():
    v = jnp.array([1e6, 1e6]); mu = jnp.array([0.05, 0.05]); vol = jnp.array([0.2, 0.2])
    corr = jnp.eye(2)
    losses = portfolio_losses(key(6), v, mu, vol, corr, 10, 1 << 20)
    var, cvar = var_cvar(losses, 0.99)
    # Delta-normal approximation: VaR ≈ 2.326·σ_p − expected gain (lognormal skew trims ~2%).
    t = 10 / 252
    expected = 2.326 * 0.2 * math.sqrt(t) * 1e6 * math.sqrt(2) - 0.05 * t * 2e6
    assert abs(float(var) - expected) / expected < 0.05
    assert float(cvar) > float(var)
