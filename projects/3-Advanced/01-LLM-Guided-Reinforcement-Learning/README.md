# LLM-guided reinforcement learning

An agentic AI + RL demo: **the LLM designs the experiments, PPO learns the policy.**

```
 user objective
      │
      ▼
 ┌──────────┐  llmrl CLI (JSON tool)   ┌──────────────────── LangGraph experiment loop ────────────────────┐
 │ OpenClaw │ ───────────────────────► │ design ─► approve ─► train ─► analyze ─┬─► finalize               │
 │  agent   │ ◄── awaiting_approval ── │  (LLM)    (guard-    (PPO)    (LLM)    │      (best policy,        │
 └──────────┘ ─── resume --approve ──► │            rails +              ▲      │       report)             │
                                       │            human)               └──────┘ continue                  │
                                       └───────┬──────────────────────┬──────────────────────────────────────┘
                                               │                      │
                              Lemonade Server (local LLM)     Gymnasium env + PyTorch PPO
                                               │                      │
                                               └────── MLflow: params, curves, KPIs, LLM proposals ──────┘
```

| Component | Responsibility | Where |
|---|---|---|
| **OpenClaw** | Agent orchestration: takes the objective in chat, calls the tool, relays approvals | `openclaw/skills/llm-guided-rl/SKILL.md` |
| **Lemonade** | LLM reasoning: proposes reward functions, interprets results | `src/llmrl/reasoning.py` |
| **Gymnasium** | RL environments (`Thermostat-v0`, `CartPole-v1`) | `src/llmrl/envs.py` |
| **PPO** | Policy optimisation (clipped surrogate, GAE, value clipping) | `src/llmrl/ppo.py` |
| **PyTorch** | Actor-critic network and gradient updates | `src/llmrl/ppo.py` |
| **LangGraph** | Experiment workflow, approval interrupts, SQLite checkpoints | `src/llmrl/workflow.py` |
| **MLflow** | Experiment tracking: one parent run per campaign, one child run per experiment | `src/llmrl/tracking.py` |

**Important distinction:** the LLM never performs gradient updates and never acts in the
environment. It picks weights for a fixed catalogue of named reward features and explains
results; `approval.py` clamps and filters whatever it proposes; PPO does all the learning.

## The workflow

1. **OpenClaw receives an optimisation objective** - e.g. *"keep occupants comfortable while
   cutting the heating bill during the evening price peak"*, plus KPI targets.
2. **Lemonade proposes a reward function** as weights over the env's features
   (`comfort_violation`, `energy_cost`, `switching`, ...).
3. **OpenClaw invokes the RL training tool** (`llmrl campaign` / `llmrl resume`).
4. **PPO trains the policy** on the shaped reward (8 parallel envs, ~20 s for 150k steps on CPU).
5. **Evaluation metrics are collected** on held-out days with the *true* KPIs, never the shaped reward.
6. **Lemonade analyses the results** against the targets and the history of earlier runs.
7. **OpenClaw launches the next experiment** once the change is approved (by the user, or by
   the auto-policy), until all targets are met or the iteration budget runs out.

## The demo task: `Thermostat-v0`

Heat a house through a randomised winter day in 15-minute steps (off / low / high). Occupants
want 21 ± 1 °C when home (06-09 h, 17-23 h); the house must stay above 15 °C; electricity costs
almost 4× more between 16:00 and 21:00. A rule-based thermostat holds comfort perfectly but
costs ~$13.24/day and switches 36 times. The default targets ask for:

| KPI | target | rule-based baseline |
|---|---|---|
| `comfort_rate` | ≥ 0.90 | 1.00 |
| `energy_cost` | ≤ $12.80 | $13.24 |
| `frost_degree_hours` | ≤ 0.1 | 0.0 |
| `switches` | ≤ 20 | 36.5 |

The reward weights decide which trade-off PPO finds, so this is a real reward-design problem.
A good policy learns to **pre-heat before the price peak and coast through it** (see
`runs/<campaign>/day_trace.png`).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -e ".[dev,demo]"

.\.venv\Scripts\python demo\run_demo.py                 # Lemonade if running, else heuristic stand-in
.\.venv\Scripts\python demo\run_demo.py --interactive   # you approve/edit/reject each experiment
.\.venv\Scripts\python -m pytest -q                     # 6 tests, a few seconds

.\.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

### Demo video

`demo/llm_guided_rl_demo.mp4` (1080p, narrated) walks through a real Lemonade campaign. Rebuild
it from any campaign:

```powershell
.\.venv\Scripts\python -m pip install imageio-ffmpeg
.\.venv\Scripts\python demo\make_video.py                      # newest Lemonade campaign that met all targets
.\.venv\Scripts\python demo\make_video.py --campaign runs\<id>  # a specific one (needs >= 2 experiments)
.\.venv\Scripts\python demo\make_video.py --preview            # PNG stills only, for layout checks
```

Every number, curve, proposal and diagnosis comes from the campaign's files, its MLflow
runs, and fresh rollouts of its saved policy. Narration uses Lemonade's `kokoro-v1` TTS model;
without it the video renders silent, with subtitles.

Each campaign writes `runs/<campaign_id>/`: `report.md`, `summary.json`, `llm/*.json`
(every proposal and analysis), `iter-N/policy.pt` + `report.json`, and `day_trace.png`.

### Lemonade (the LLM)

Install [Lemonade Server](https://lemonade-server.ai), pull an instruct model, and start it:

```powershell
lemonade-server pull Qwen3-4B-Instruct-2507-GGUF
lemonade-server serve
```

`llmrl` finds it on `localhost:13305` or `localhost:8000` and prefers an instruct chat model.
Override with `LEMONADE_BASE_URL` and `LEMONADE_MODEL`. With `--reasoner auto` (default) the
demo falls back to `HeuristicReasoner`, a transparent rule-based stand-in that follows the
same interface; everything it writes is tagged `[heuristic stand-in for the LLM]`.
`--reasoner lemonade` requires the server. If the model returns invalid JSON twice, that one
step falls back to the heuristic and the log says so.

### OpenClaw (the orchestrator)

Install the skill into your OpenClaw workspace and make sure `llmrl` is on its PATH (activate
the venv, or `pip install -e .` into the Python OpenClaw uses):

```powershell
openclaw skills install .\openclaw\skills\llm-guided-rl
openclaw skills check
```

Then ask your agent something like *"Use llm-guided-rl to find a thermostat policy that keeps
us comfortable but costs under $12.50 a day. Ask me before each experiment."* The skill tells
the agent to start the campaign with `--approval human`, show you each pending change, and
answer with `llmrl resume <id> --approve | --edit '{...}' | --reject "why"`.

## The `llmrl` tool

All commands print one JSON document on stdout; logs go to stderr.

```text
llmrl envs                                         features, KPIs, default objectives
llmrl campaign --env Thermostat-v0 [--objective TEXT] [--targets JSON]
               [--reasoner auto|lemonade|heuristic] [--approval auto|human]
               [--max-iterations 4] [--timesteps 150000]
llmrl resume <id> --approve | --edit JSON | --reject [REASON]
llmrl status <id>
llmrl train --config experiment.json               one PPO run, no LLM
```

With `--approval human` the LangGraph `approve` node calls `interrupt()`; state is checkpointed
in `runs/checkpoints.sqlite`, so the campaign can be resumed from a later, separate process,
which is how a chat agent drives it.

## Guardrails

`approval.review` runs on every proposal before anything trains:

- only catalogue features; weights clamped to ±10; an all-zero reward is rejected
- PPO overrides only for `learning_rate`, `ent_coef`, `gamma`, `clip_coef`, `total_timesteps`,
  each clamped to a range, with a hard cap on timesteps per experiment
- a fresh seed per experiment; evaluation on held-out seeds
- the stop decision (targets met / budget exhausted) is deterministic; the LLM's
  "stop" recommendation is advisory

## Layout

```
src/llmrl/
  config.py      Objective, RewardSpec, TrainConfig, ExperimentConfig
  envs.py        Thermostat-v0, CartPole features, RewardShapingWrapper, KPI functions
  ppo.py         PPO + actor-critic in PyTorch
  training.py    RL training tool: train, evaluate, log to MLflow
  reasoning.py   LemonadeReasoner, HeuristicReasoner, prompts
  approval.py    guardrails and config diffs
  workflow.py    LangGraph graph, start/resume/status
  tracking.py    MLflow helpers
  cli.py         the llmrl command
openclaw/skills/llm-guided-rl/SKILL.md
demo/run_demo.py
tests/test_smoke.py
```

## Adding an environment

Register an `EnvSpec` in `envs.py`: a `make()` whose `step` puts per-step `features` (and any
extra `stats`) in `info`, a description of each feature and KPI, a `kpis(sums, length)`
function, a default objective, and `kpi_drivers` (which features push each KPI which way;
the heuristic uses them and the LLM sees them).
