"""End-to-end demo: an LLM-guided PPO campaign on the Thermostat task.

    python demo/run_demo.py                 # auto-approval, Lemonade if running else heuristic
    python demo/run_demo.py --interactive   # you approve / edit / reject every experiment
    python demo/run_demo.py --quick         # tiny budget, for a smoke test

This script stands in for OpenClaw's side of the conversation: it makes the
same tool calls the OpenClaw skill makes (see openclaw/skills/llm-guided-rl),
just from Python instead of from a chat.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:///" + (ROOT / "mlflow.db").as_posix())
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", line_buffering=True)

from llmrl.config import Objective  # noqa: E402
from llmrl.envs import get_spec  # noqa: E402
from llmrl.workflow import resume_campaign, start_campaign  # noqa: E402

BANNER = r"""
 ┌──────────────────────────────────────────────────────────────────────────┐
 │  LLM-guided RL                                                           │
 │   OpenClaw (orchestration) ─► llmrl tool ─► LangGraph experiment loop    │
 │     design   : Lemonade LLM proposes reward weights                      │
 │     approve  : guardrails + approver                                     │
 │     train    : PPO (PyTorch) learns in a Gymnasium env  ◄─ gradients here │
 │     analyze  : Lemonade LLM interprets KPIs, proposes the next config    │
 │   MLflow records every run, proposal and analysis                        │
 └──────────────────────────────────────────────────────────────────────────┘
"""


def ask_human(pending: dict) -> dict:
    print("\n" + "=" * 78)
    print(f"APPROVAL NEEDED - experiment {pending['iteration']}")
    print(f"Rationale: {pending['rationale']}")
    print("Changes:", json.dumps(pending["changes"], indent=2))
    if pending["guardrail_notes"]:
        print("Guardrails:", pending["guardrail_notes"])
    while True:
        a = input("[a]pprove  [e]dit  [r]eject > ").strip().lower()
        if a in ("a", ""):
            return {"action": "approve"}
        if a == "r":
            return {"action": "reject", "reason": input("reason > ") or "rejected"}
        if a == "e":
            raw = input('weights JSON, e.g. {"energy_cost": -3} > ')
            try:
                return {"action": "edit", "reward_weights": json.loads(raw)}
            except json.JSONDecodeError:
                print("not valid JSON, try again")


def plot_day(summary: dict, out: Path) -> Path | None:
    """Temperature/heater trace of the best PPO policy vs the rule-based baseline."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    import numpy as np
    import torch

    from llmrl.envs import OCCUPIED_HOURS, PEAK_HOURS, STEP_HOURS, ThermostatEnv, thermostat_baseline
    from llmrl.ppo import ActorCritic

    env = ThermostatEnv()
    model = ActorCritic(env.observation_space.shape[0], env.action_space.n)
    model.load_state_dict(torch.load(summary["best_policy"]))
    model.eval()

    def rollout(policy):
        obs, _ = env.reset(seed=10_007)
        temps, acts, cost = [], [], 0.0
        for _ in range(96):
            a = policy(obs)
            obs, _, done, _, info = env.step(a)
            temps.append(info["stats"]["temp"])
            acts.append(a)
            cost += info["features"]["energy_cost"]
            if done:
                break
        return np.array(temps), np.array(acts), cost

    hours = np.arange(96) * STEP_HOURS
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[3, 1])
    for a, b in OCCUPIED_HOURS:
        ax1.axvspan(a, b, color="#2a9d8f", alpha=0.08)
    ax1.axvspan(*PEAK_HOURS, color="#e76f51", alpha=0.10)
    ax1.axhspan(20, 22, color="#888", alpha=0.12)
    for name, pol, color in (("rule-based baseline", thermostat_baseline, "#888888"), ("PPO (best)", model.greedy, "#1d4ed8")):
        t, a, c = rollout(pol)
        ax1.plot(hours, t, color=color, lw=2, label=f"{name}  (${c:.2f})")
        ax2.step(hours, a, color=color, where="post", lw=1.5)
    ax1.set_ylabel("indoor °C")
    ax1.legend(loc="lower right")
    ax1.set_title("One held-out winter day · green = occupied · red = peak price · grey band = comfort")
    ax2.set_yticks([0, 1, 2], ["off", "low", "high"])
    ax2.set_xlabel("hour of day")
    fig.tight_layout()
    path = out / "day_trace.png"
    fig.savefig(path, dpi=120)
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--interactive", action="store_true", help="approve each experiment yourself")
    p.add_argument("--quick", action="store_true", help="tiny budget smoke run")
    p.add_argument("--reasoner", default="auto", choices=["auto", "lemonade", "heuristic"])
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--timesteps", type=int, default=150_000)
    p.add_argument("--root", default=str(ROOT / "runs"))
    args = p.parse_args()
    if args.quick:
        args.iterations, args.timesteps = 2, 8_000

    print(BANNER)
    spec = get_spec("Thermostat-v0")
    objective = Objective(env_id=spec.env_id, **spec.default_objective)
    print("1. OpenClaw receives the optimisation objective:")
    print(f"   \"{objective.description}\"")
    print(f"   targets: {json.dumps(objective.targets)}")
    print("   -> tool call: llmrl campaign --env Thermostat-v0 "
          f"--approval {'human' if args.interactive else 'auto'} --max-iterations {args.iterations}\n")

    status = start_campaign(
        objective,
        reasoner=args.reasoner,
        approval_mode="human" if args.interactive else "auto",
        max_iterations=args.iterations,
        timesteps=args.timesteps,
        root=args.root,
    )
    while status["status"] == "awaiting_approval":
        decision = ask_human(status["pending_approval"])
        status = resume_campaign(status["campaign_id"], decision, root=args.root)

    out = Path(status["out_dir"])
    report = (out / "report.md").read_text(encoding="utf-8")
    print("\n" + report)
    summary = status["summary"] or {}
    if summary.get("best_policy") and spec.env_id == "Thermostat-v0":
        png = plot_day(summary, out)
        if png:
            print(f"Day trace plot: {png}")
    print(f"Campaign folder: {out}")
    print("Explore runs:    mlflow ui --backend-store-uri sqlite:///mlflow.db   (then open http://127.0.0.1:5000)")


if __name__ == "__main__":
    main()
