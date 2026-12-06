"""Guardrails between what the LLM proposes and what is allowed to run.

Every proposal passes through ``review`` before training. It drops unknown
features, clamps weights and PPO overrides to safe ranges, enforces the
compute budget, and records each change so the approver (auto-policy, a
human at the terminal, or the OpenClaw user in chat) sees exactly what will
execute.
"""

from __future__ import annotations

from typing import Any

from .config import ExperimentConfig, Objective, RewardSpec, TrainConfig

WEIGHT_LIMIT = 10.0


def review(
    proposal: dict[str, Any],
    objective: Objective,
    catalog: dict[str, Any],
    base_train: TrainConfig,
    iteration: int,
    max_timesteps: int,
) -> dict[str, Any]:
    """Return {"config": ExperimentConfig dict | None, "issues": [...], "ok": bool}."""
    issues: list[str] = []
    allowed = catalog["rewardable_features"]

    weights: dict[str, float] = {}
    for name, w in (proposal.get("reward_weights") or {}).items():
        if name not in allowed:
            issues.append(f"dropped unknown feature {name!r}")
            continue
        try:
            w = float(w)
        except (TypeError, ValueError):
            issues.append(f"dropped non-numeric weight for {name!r}")
            continue
        if abs(w) > WEIGHT_LIMIT:
            issues.append(f"clamped {name} weight {w} to ±{WEIGHT_LIMIT}")
            w = max(-WEIGHT_LIMIT, min(WEIGHT_LIMIT, w))
        weights[name] = w
    if not any(weights.values()):
        issues.append("rejected: reward has no non-zero weights")
        return {"config": None, "issues": issues, "ok": False}

    train = TrainConfig(**{k: v for k, v in vars(base_train).items()})
    for key, value in (proposal.get("train_overrides") or {}).items():
        if key not in TrainConfig.TUNABLE:
            issues.append(f"ignored non-tunable PPO setting {key!r}")
            continue
        lo, hi = TrainConfig.TUNABLE[key]
        if key == "total_timesteps":
            hi = min(hi, max_timesteps)
        try:
            v = float(value)
        except (TypeError, ValueError):
            issues.append(f"ignored non-numeric {key}")
            continue
        clamped = max(lo, min(hi, v))
        if clamped != v:
            issues.append(f"clamped {key} {v} to [{lo}, {hi}]")
        setattr(train, key, int(clamped) if key == "total_timesteps" else clamped)
    train.seed = base_train.seed + iteration  # fresh seed per experiment

    cfg = ExperimentConfig(
        objective=objective,
        reward=RewardSpec(weights=weights, rationale=str(proposal.get("rationale", ""))),
        train=train,
        iteration=iteration,
    )
    return {"config": cfg.to_dict(), "issues": issues, "ok": True}


def diff(prev: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """Human-readable change set between two ExperimentConfig dicts."""
    if prev is None:
        return {"reward_weights": new["reward"]["weights"], "ppo": {}}
    pw, nw = prev["reward"]["weights"], new["reward"]["weights"]
    changes = {k: {"from": pw.get(k), "to": nw.get(k)} for k in sorted(set(pw) | set(nw)) if pw.get(k) != nw.get(k)}
    ppo = {
        k: {"from": prev["train"][k], "to": new["train"][k]}
        for k in TrainConfig.TUNABLE
        if prev["train"][k] != new["train"][k]
    }
    return {"reward_weights": changes, "ppo": ppo}
