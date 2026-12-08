"""GPU-accelerated Monte Carlo simulation engine (JAX + Lemonade + AMD ROCm)."""
from .backend import detect
from .models import (MCResult, black_scholes, bs_greeks, estimate_pi, gbm_paths,
                     mc_greeks, portfolio_losses, price_asian, price_european, var_cvar)

__all__ = ["detect", "MCResult", "black_scholes", "bs_greeks", "estimate_pi", "gbm_paths",
           "mc_greeks", "portfolio_losses", "price_asian", "price_european", "var_cvar"]
__version__ = "0.1.0"
