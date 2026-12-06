"""``llmrl`` - the tool surface OpenClaw (or any agent / human) calls.

Every command prints a single JSON document on stdout; progress logs go to
stderr. That makes each command a clean, machine-readable agent tool.

    llmrl envs                                   # what can be optimised
    llmrl campaign --env Thermostat-v0 ...       # run the LangGraph loop
    llmrl resume <campaign_id> --approve         # answer an approval request
    llmrl status <campaign_id>                   # inspect a campaign
    llmrl train --config cfg.json                # one PPO run (the raw RL tool)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ExperimentConfig, Objective
from .envs import ENVS, get_spec


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _objective(args) -> Objective:
    spec = get_spec(args.env)
    d = dict(spec.default_objective)
    if args.objective:
        d["description"] = args.objective
    if args.targets:
        d["targets"] = json.loads(args.targets)
    return Objective(env_id=spec.env_id, **d)


def cmd_envs(args) -> None:
    _print({k: {**s.catalog(), "default_objective": s.default_objective} for k, s in ENVS.items()})


def cmd_campaign(args) -> None:
    from .workflow import start_campaign

    _print(
        start_campaign(
            _objective(args),
            reasoner=args.reasoner,
            approval_mode=args.approval,
            max_iterations=args.max_iterations,
            timesteps=args.timesteps,
            root=args.root,
            seed=args.seed,
            campaign_id=args.campaign_id,
        )
    )


def cmd_resume(args) -> None:
    from .workflow import resume_campaign

    if args.reject is not None:
        decision = {"action": "reject", "reason": args.reject or "rejected by approver"}
    elif args.edit:
        decision = {"action": "edit", **json.loads(args.edit)}
    else:
        decision = {"action": "approve"}
    decision["by"] = args.by
    _print(resume_campaign(args.campaign_id, decision, root=args.root))


def cmd_status(args) -> None:
    from .workflow import campaign_status

    _print(campaign_status(args.campaign_id, root=args.root))


def cmd_train(args) -> None:
    from . import tracking
    from .training import run_experiment

    cfg = ExperimentConfig.from_dict(json.loads(Path(args.config).read_text()))
    tracking.setup()
    report = run_experiment(cfg, Path(args.out))
    _print({k: report[k] for k in ("iteration", "kpis", "targets", "all_targets_met", "policy_path", "mlflow_run_id")})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="llmrl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("envs", help="list environments, rewardable features and KPIs").set_defaults(fn=cmd_envs)

    c = sub.add_parser("campaign", help="start an LLM-guided PPO campaign")
    c.add_argument("--env", default="Thermostat-v0", choices=sorted(ENVS))
    c.add_argument("--objective", help="natural-language objective (defaults to the env's)")
    c.add_argument("--targets", help='JSON KPI targets, e.g. \'{"energy_cost": {"max": 12}}\'')
    c.add_argument("--reasoner", default="auto", choices=["auto", "lemonade", "heuristic"])
    c.add_argument("--approval", default="auto", choices=["auto", "human"],
                   help="human = pause before every experiment for approve/edit/reject")
    c.add_argument("--max-iterations", type=int, default=4)
    c.add_argument("--timesteps", type=int, default=150_000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--campaign-id")
    c.add_argument("--root", default="runs")
    c.set_defaults(fn=cmd_campaign)

    r = sub.add_parser("resume", help="answer a pending approval")
    r.add_argument("campaign_id")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--approve", action="store_true")
    g.add_argument("--reject", nargs="?", const="", metavar="REASON")
    g.add_argument("--edit", metavar="JSON", help='{"reward_weights": {...}, "train_overrides": {...}}')
    r.add_argument("--by", default="human")
    r.add_argument("--root", default="runs")
    r.set_defaults(fn=cmd_resume)

    s = sub.add_parser("status", help="show campaign status")
    s.add_argument("campaign_id")
    s.add_argument("--root", default="runs")
    s.set_defaults(fn=cmd_status)

    t = sub.add_parser("train", help="run one PPO experiment from an ExperimentConfig JSON")
    t.add_argument("--config", required=True)
    t.add_argument("--out", default="runs/manual")
    t.set_defaults(fn=cmd_train)

    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    try:
        args.fn(args)
    except KeyError as e:
        _print({"error": str(e)})
        sys.exit(2)


if __name__ == "__main__":
    main()
