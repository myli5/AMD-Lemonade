---
name: llm-guided-rl
description: Run LLM-guided reinforcement-learning campaigns. A local LLM (Lemonade) designs reward functions and interprets results, PPO trains the policy, MLflow tracks everything. Use when the user gives an optimisation objective for a simulated control task (e.g. heating a building, balancing a pole), or asks to approve, edit, reject or inspect an RL experiment.
metadata: {"openclaw": {"requires": {"bins": ["llmrl"]}}}
---

# LLM-guided RL experiments

You orchestrate experiments through the `llmrl` command-line tool. Every command
prints one JSON document on stdout (progress goes to stderr). Run commands from
the project folder so they share `runs/` and `mlflow.db`.

**Division of labour - say this to the user if they ask:** PPO learns the policy
and does every gradient update. The LLM only proposes reward weights and
explains results. You (OpenClaw) carry the objective, run tools, and relay
approvals. Nothing trains until a proposal is approved.

## 1. See what can be optimised

```bash
llmrl envs
```

Each environment lists `rewardable_features` (what a reward may weight),
`kpis` (what the objective is judged on) and a `default_objective`.

## 2. Start a campaign from the user's objective

Map the user's request to an environment and KPI targets, then:

```bash
llmrl campaign --env Thermostat-v0 \
  --objective "<the user's objective in their words>" \
  --targets '{"comfort_rate": {"min": 0.9}, "energy_cost": {"max": 12.8}}' \
  --approval human --max-iterations 4
```

- Use `--approval human` whenever the user is present, so they approve each
  experiment. Use `--approval auto` only if they ask you to run unattended.
- Omit `--targets` to use the environment's default targets.
- Each experiment takes roughly 20-60 s of CPU time.

## 3. Relay approval requests

When the result has `"status": "awaiting_approval"`, show the user
`pending_approval.rationale`, `pending_approval.changes` (the reward/PPO diff),
`pending_approval.last_kpis` and any `guardrail_notes`, then ask them to
approve, edit or reject. Answer with one of:

```bash
llmrl resume <campaign_id> --approve
llmrl resume <campaign_id> --edit '{"reward_weights": {"energy_cost": -4}}'
llmrl resume <campaign_id> --reject "too aggressive on cost"
```

Repeat until `status` is `completed` or `stopped`. Never approve on the user's
behalf when the campaign was started with `--approval human`.

## 4. Report the outcome

From the final JSON, report `summary.stop_reason`, `summary.best_iteration`,
`summary.best_kpis` against the targets and against `summary.baseline_kpis`,
and `summary.final_analysis.diagnosis`. Point to `<out_dir>/report.md` and,
for the thermostat, `<out_dir>/day_trace.png` if the demo produced one. The
MLflow UI (`mlflow ui --backend-store-uri sqlite:///mlflow.db`) shows every run.

## Other commands

```bash
llmrl status <campaign_id>          # where a campaign is, what is pending
llmrl train --config cfg.json       # one PPO run from an ExperimentConfig JSON
```
