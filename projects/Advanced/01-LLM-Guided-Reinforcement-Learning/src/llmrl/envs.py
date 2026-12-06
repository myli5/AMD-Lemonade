"""Gymnasium environments plus the feature catalogue the LLM designs rewards from.

Each environment reports per-step *features* in ``info["features"]``. The LLM
never writes reward code; it only picks weights for these named features, which
keeps proposals safe to execute and easy to approve. ``RewardShapingWrapper``
turns the weights into the training reward.

True task KPIs (what the objective is judged on) are computed separately from
the same features by ``EnvSpec.kpis`` and are independent of the shaped reward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces


# --------------------------------------------------------------------------
# Thermostat: heat a house through a winter day under time-of-use pricing.
# --------------------------------------------------------------------------

STEP_HOURS = 0.25  # 15-minute control steps
STEPS_PER_DAY = 96
SETPOINT = 21.0
BAND = 1.0
FROST_LIMIT = 15.0
HEATER_KW = (0.0, 3.0, 6.0)  # off / low / high
OCCUPIED_HOURS = [(6.0, 9.0), (17.0, 23.0)]
PEAK_HOURS = (16.0, 21.0)
PRICE_OFF_PEAK = 0.12
PRICE_PEAK = 0.45


def _occupied(hour: float) -> bool:
    return any(a <= hour % 24 < b for a, b in OCCUPIED_HOURS)


def _price(hour: float) -> float:
    return PRICE_PEAK if PEAK_HOURS[0] <= hour % 24 < PEAK_HOURS[1] else PRICE_OFF_PEAK


class ThermostatEnv(gym.Env):
    """A one-day building heating task.

    The policy chooses heater power every 15 minutes. Occupants want 21±1 °C
    while home; the house must never drop below 15 °C; electricity is ~4x more
    expensive between 16:00 and 21:00, so a good policy pre-heats before the
    peak and coasts through it. Outdoor temperature and the house's thermal
    properties are randomised per episode.
    """

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        self.action_space = spaces.Discrete(len(HEATER_KW))
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(9,), dtype=np.float32)
        self._rng = np.random.default_rng()

    def _obs(self) -> np.ndarray:
        h = self.t * STEP_HOURS
        ang = 2 * math.pi * h / 24
        return np.array(
            [
                (self.temp - SETPOINT) / 5.0,
                (self._outdoor(h) - 5.0) / 10.0,
                math.sin(ang),
                math.cos(ang),
                float(_occupied(h)),
                float(_occupied(h + 1.0) or _occupied(h + 2.0)),
                _price(h) / PRICE_PEAK,
                float(_price(h + 1.5) == PRICE_PEAK),
                self.prev_action / 2.0,
            ],
            dtype=np.float32,
        )

    def _outdoor(self, hour: float) -> float:
        return self.out_mean + self.out_amp * math.sin(2 * math.pi * (hour - 9.0) / 24)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        r = self._rng
        self.t = 0
        self.out_mean = float(r.uniform(-4.0, 8.0))
        self.out_amp = float(r.uniform(2.0, 6.0))
        self.loss_rate = float(r.uniform(0.04, 0.08))  # 1/h toward outdoor temp
        self.capacity = float(r.uniform(2.0, 3.0))  # kWh per degC (thermal mass)
        self.temp = float(r.uniform(17.0, 21.0))
        self.prev_action = 0
        return self._obs(), {}

    def step(self, action: int):
        action = int(action)
        h = self.t * STEP_HOURS
        occupied = _occupied(h)
        price = _price(h)
        kw = HEATER_KW[action]

        out = self._outdoor(h)
        self.temp += self.loss_rate * (out - self.temp) * STEP_HOURS
        self.temp += kw * STEP_HOURS / self.capacity
        self.temp += float(self._rng.normal(0.0, 0.05))

        energy = kw * STEP_HOURS
        deviation = abs(self.temp - SETPOINT)
        features = {
            "comfort_violation": float(occupied) * max(0.0, deviation - BAND),
            "in_comfort_band": float(occupied and deviation <= BAND),
            "energy_kwh": energy,
            "energy_cost": energy * price,
            "frost_violation": max(0.0, FROST_LIMIT - self.temp),
            "switching": float(action != self.prev_action),
        }
        stats = {"occupied": float(occupied), "temp": self.temp}

        self.prev_action = action
        self.t += 1
        terminated = self.t >= STEPS_PER_DAY  # fixed horizon: the day ends
        # Default reward (replaced by RewardShapingWrapper during training).
        reward = -features["energy_cost"] - features["comfort_violation"]
        return self._obs(), reward, terminated, False, {"features": features, "stats": stats}


def thermostat_kpis(sums: dict[str, float], length: int) -> dict[str, float]:
    occupied = max(sums.get("occupied", 0.0), 1.0)
    return {
        "comfort_rate": sums["in_comfort_band"] / occupied,
        "comfort_violation_degree_hours": sums["comfort_violation"] * STEP_HOURS,
        "energy_cost": sums["energy_cost"],
        "energy_kwh": sums["energy_kwh"],
        "frost_degree_hours": sums["frost_violation"] * STEP_HOURS,
        "switches": sums["switching"],
    }


def thermostat_baseline(obs: np.ndarray) -> int:
    """Classic hysteresis thermostat that holds 21 °C around the clock."""
    temp = obs[0] * 5.0 + SETPOINT
    if temp < SETPOINT - 0.5:
        return 2
    if temp < SETPOINT + 0.3:
        return 1
    return 0


# --------------------------------------------------------------------------
# CartPole with extra shaping features (second, quick environment).
# --------------------------------------------------------------------------


class CartPoleFeatures(gym.Wrapper):
    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._prev = None

    def reset(self, **kw):
        self._prev = None
        return self.env.reset(**kw)

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        x, _, theta, _ = obs
        info = dict(info)
        info["features"] = {
            "alive": 1.0,
            "pole_angle": float(abs(theta)),
            "cart_offset": float(abs(x)),
            "action_change": float(self._prev is not None and int(action) != self._prev),
        }
        info["stats"] = {}
        self._prev = int(action)
        return obs, reward, term, trunc, info


def cartpole_kpis(sums: dict[str, float], length: int) -> dict[str, float]:
    n = max(length, 1)
    return {
        "episode_length": float(length),
        "mean_abs_cart_offset": sums["cart_offset"] / n,
        "mean_abs_pole_angle": sums["pole_angle"] / n,
        "action_change_rate": sums["action_change"] / n,
    }


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


@dataclass
class EnvSpec:
    env_id: str
    description: str
    make: Callable[[], gym.Env]
    features: dict[str, str]  # rewardable feature -> meaning
    kpis_doc: dict[str, str]
    kpis: Callable[[dict[str, float], int], dict[str, float]]
    default_objective: dict[str, Any]
    # kpi -> {feature: +1 reward it / -1 penalise it} to move that KPI the right way.
    kpi_drivers: dict[str, dict[str, int]]
    baseline: Callable[[np.ndarray], int] | None = None

    def catalog(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "description": self.description,
            "rewardable_features": self.features,
            "kpis": self.kpis_doc,
            "kpi_drivers": self.kpi_drivers,
        }


ENVS: dict[str, EnvSpec] = {
    "Thermostat-v0": EnvSpec(
        env_id="Thermostat-v0",
        description=ThermostatEnv.__doc__.strip(),
        make=ThermostatEnv,
        features={
            "comfort_violation": "degC outside the 21±1 band while occupied (per 15-min step, >=0)",
            "in_comfort_band": "1 if occupied and inside the comfort band, else 0",
            "energy_kwh": "energy used this step in kWh (0, 0.75 or 1.5)",
            "energy_cost": "energy cost this step in $ (peak price 0.45/kWh 16-21h, else 0.12)",
            "frost_violation": "degC below the 15 degC frost limit (>=0)",
            "switching": "1 if the heater setting changed this step",
        },
        kpis_doc={
            "comfort_rate": "fraction of occupied steps inside the comfort band (higher is better)",
            "comfort_violation_degree_hours": "integrated discomfort while occupied",
            "energy_cost": "daily electricity cost in $",
            "energy_kwh": "daily energy in kWh",
            "frost_degree_hours": "integrated time below 15 degC",
            "switches": "heater setting changes per day",
        },
        kpis=thermostat_kpis,
        default_objective={
            "description": (
                "Keep occupants comfortable when they are home while cutting the daily "
                "heating bill, especially during the evening price peak. Never let the "
                "house freeze, and avoid short-cycling the heater."
            ),
            "targets": {
                "comfort_rate": {"min": 0.9},
                "energy_cost": {"max": 12.8},
                "frost_degree_hours": {"max": 0.1},
                "switches": {"max": 20},
            },
        },
        kpi_drivers={
            "comfort_rate": {"in_comfort_band": +1, "comfort_violation": -1},
            "comfort_violation_degree_hours": {"comfort_violation": -1},
            "energy_cost": {"energy_cost": -1},
            "energy_kwh": {"energy_kwh": -1},
            "frost_degree_hours": {"frost_violation": -1},
            "switches": {"switching": -1},
        },
        baseline=thermostat_baseline,
    ),
    "CartPole-v1": EnvSpec(
        env_id="CartPole-v1",
        description="Balance a pole on a cart; episodes end on fall, track exit, or 500 steps.",
        make=lambda: CartPoleFeatures(gym.make("CartPole-v1")),
        features={
            "alive": "1 every step the pole is still up",
            "pole_angle": "|pole angle| in radians",
            "cart_offset": "|cart position| from track centre",
            "action_change": "1 if the push direction changed this step",
        },
        kpis_doc={
            "episode_length": "steps survived (max 500)",
            "mean_abs_cart_offset": "average distance from track centre",
            "mean_abs_pole_angle": "average |pole angle|",
            "action_change_rate": "fraction of steps where the push direction flipped",
        },
        kpis=cartpole_kpis,
        default_objective={
            "description": "Balance the pole for the full episode while staying near the track centre.",
            "targets": {
                "episode_length": {"min": 475},
                "mean_abs_cart_offset": {"max": 0.5},
            },
        },
        kpi_drivers={
            "episode_length": {"alive": +1, "pole_angle": -1},
            "mean_abs_cart_offset": {"cart_offset": -1},
            "mean_abs_pole_angle": {"pole_angle": -1},
            "action_change_rate": {"action_change": -1},
        },
    ),
}


def get_spec(env_id: str) -> EnvSpec:
    if env_id not in ENVS:
        raise KeyError(f"Unknown env {env_id!r}; available: {sorted(ENVS)}")
    return ENVS[env_id]


class RewardShapingWrapper(gym.Wrapper):
    """Replace the env reward with ``sum(w_i * feature_i)``."""

    def __init__(self, env: gym.Env, weights: dict[str, float]) -> None:
        super().__init__(env)
        self.weights = dict(weights)

    def step(self, action):
        obs, env_reward, term, trunc, info = self.env.step(action)
        feats = info["features"]
        reward = sum(w * feats[k] for k, w in self.weights.items() if k in feats)
        info["env_reward"] = env_reward
        return obs, float(reward), term, trunc, info
