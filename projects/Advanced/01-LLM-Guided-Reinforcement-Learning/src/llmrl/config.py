"""Plain-data configuration objects shared by every component.

Everything here is JSON-serialisable so it can travel through LangGraph state,
MLflow params/artifacts, CLI arguments and LLM prompts unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class Objective:
    """What the operator wants. Targets are evaluated on *true* task KPIs,
    never on the shaped training reward."""

    env_id: str
    description: str
    # kpi name -> {"max": value} or {"min": value}
    targets: dict[str, dict[str, float]] = field(default_factory=dict)

    def check(self, kpis: dict[str, float]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, bound in self.targets.items():
            value = kpis.get(name)
            ok = value is not None
            if ok and "max" in bound:
                ok = value <= bound["max"]
            if ok and "min" in bound:
                ok = value >= bound["min"]
            out[name] = {"value": value, "target": bound, "met": bool(ok)}
        return out

    def all_met(self, kpis: dict[str, float]) -> bool:
        return all(v["met"] for v in self.check(kpis).values())


@dataclass
class TrainConfig:
    """PPO hyperparameters. Only the fields in ``TUNABLE`` may be changed by
    the LLM, and only inside the listed bounds (see ``llmrl.approval``)."""

    total_timesteps: int = 150_000
    n_envs: int = 8
    n_steps: int = 128
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    n_minibatches: int = 4
    hidden_size: int = 64
    seed: int = 0

    TUNABLE = {
        "learning_rate": (1e-5, 3e-3),
        "ent_coef": (0.0, 0.1),
        "gamma": (0.9, 0.999),
        "total_timesteps": (5_000, 500_000),
        "clip_coef": (0.05, 0.4),
    }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class RewardSpec:
    """Reward = sum(weight * feature) over the env's rewardable features."""

    weights: dict[str, float]
    rationale: str = ""


@dataclass
class ExperimentConfig:
    objective: Objective
    reward: RewardSpec
    train: TrainConfig = field(default_factory=TrainConfig)
    iteration: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentConfig":
        return cls(
            objective=Objective(**d["objective"]),
            reward=RewardSpec(**d["reward"]),
            train=TrainConfig.from_dict(d.get("train")),
            iteration=d.get("iteration", 0),
        )
