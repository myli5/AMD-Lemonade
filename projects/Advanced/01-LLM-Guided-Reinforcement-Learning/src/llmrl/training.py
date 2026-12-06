"""The RL training tool: build the shaped env, run PPO, evaluate true KPIs."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .config import ExperimentConfig
from .envs import RewardShapingWrapper, get_spec
from .ppo import train_ppo
from . import tracking

EVAL_SEED_BASE = 10_000  # held-out seeds, never used for training


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def evaluate_policy(env_id: str, policy: Callable[[np.ndarray], int], episodes: int = 20) -> dict[str, float]:
    """Run a policy on held-out seeds and average the env's true task KPIs."""
    spec = get_spec(env_id)
    rows = []
    for ep in range(episodes):
        env = spec.make()
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        sums: dict[str, float] = {}
        length, done = 0, False
        while not done:
            obs, _, term, trunc, info = env.step(policy(obs))
            for k, v in {**info["features"], **info.get("stats", {})}.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            length += 1
            done = term or trunc
        rows.append(spec.kpis(sums, length))
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


@lru_cache(maxsize=None)
def baseline_kpis(env_id: str) -> dict[str, float] | None:
    spec = get_spec(env_id)
    return evaluate_policy(env_id, spec.baseline) if spec.baseline else None


def run_experiment(
    cfg: ExperimentConfig,
    out_dir: Path,
    parent_run_id: str | None = None,
    eval_episodes: int = 20,
) -> dict[str, Any]:
    """Train PPO on the shaped reward, evaluate, log everything to MLflow."""
    spec = get_spec(cfg.objective.env_id)
    weights = {k: float(v) for k, v in cfg.reward.weights.items() if k in spec.features}
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_env():
        return RewardShapingWrapper(spec.make(), weights)

    run_name = f"iter-{cfg.iteration}"
    with tracking.child_run(run_name, parent_run_id) as run:
        tracking.log_params(
            {
                "env_id": spec.env_id,
                "iteration": cfg.iteration,
                **{f"reward.{k}": v for k, v in weights.items()},
                **{f"ppo.{k}": v for k, v in vars(cfg.train).items()},
            }
        )
        tracking.log_text(cfg.reward.rationale, "reward_rationale.txt")

        n_updates = max(1, cfg.train.total_timesteps // (cfg.train.n_envs * cfg.train.n_steps))

        def on_update(i: int, row: dict[str, float]) -> None:
            tracking.log_metrics({f"train/{k}": v for k, v in row.items()}, step=int(row["timesteps"]))
            if i == 1 or i % max(1, n_updates // 5) == 0 or i == n_updates:
                _log(
                    f"  [PPO] update {i}/{n_updates}  steps={int(row['timesteps'])}  "
                    f"shaped_return={row['shaped_return']:.2f}  entropy={row['entropy']:.3f}  kl={row['approx_kl']:.4f}"
                )

        _log(f"[train] iteration {cfg.iteration}: PPO on {spec.env_id}, {cfg.train.total_timesteps} steps, weights={weights}")
        result = train_ppo(make_env, cfg.train, on_update)
        model = result.model
        model.eval()

        kpis = evaluate_policy(spec.env_id, model.greedy, eval_episodes)
        targets = cfg.objective.check(kpis)
        tracking.log_metrics({f"eval/{k}": v for k, v in kpis.items()})
        tracking.log_metrics({"eval/targets_met": float(sum(t["met"] for t in targets.values()))})

        policy_path = out_dir / "policy.pt"
        torch.save(model.state_dict(), policy_path)
        report = {
            "iteration": cfg.iteration,
            "mlflow_run_id": run.info.run_id if run else None,
            "config": cfg.to_dict(),
            "kpis": kpis,
            "targets": targets,
            "all_targets_met": all(t["met"] for t in targets.values()),
            "baseline_kpis": baseline_kpis(spec.env_id),
            "training": {
                "seconds": round(result.seconds, 1),
                "final": result.history[-1],
                "first": result.history[0],
            },
            "policy_path": str(policy_path),
        }
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        tracking.log_artifact(policy_path)
        tracking.log_artifact(out_dir / "report.json")
        _log(f"[eval] iteration {cfg.iteration}: " + ", ".join(f"{k}={v:.3f}" for k, v in kpis.items()))
        return report
