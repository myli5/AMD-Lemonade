"""The experiment workflow as a LangGraph state machine.

    design ──► approve ──► train (PPO) ──► analyze ──┐
                 ▲    │                               │
                 │    └──► finalize ◄── stop ─────────┤
                 └──────────── continue ──────────────┘

* design   - the LLM proposes the first reward function
* approve  - guardrails + approval gate (auto policy, or a human via LangGraph
             ``interrupt`` so OpenClaw/the terminal can approve, edit or reject)
* train    - the RL training tool: PPO learns from the Gymnasium env
* analyze  - the LLM interprets KPIs and proposes the next configuration
* finalize - pick the best policy, write the campaign report

State is checkpointed to SQLite, so a campaign paused for approval can be
resumed later from a different process (that's how OpenClaw drives it).
"""

from __future__ import annotations

import json
import operator
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Iterator, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import approval, tracking
from .config import Objective, TrainConfig
from .envs import get_spec
from .reasoning import Reasoner, get_reasoner
from .training import baseline_kpis, run_experiment


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class CampaignState(TypedDict, total=False):
    campaign_id: str
    objective: dict
    reasoner: str
    approval_mode: str  # "auto" | "human"
    max_iterations: int
    max_timesteps: int
    base_train: dict
    out_dir: str
    mlflow_run_id: str | None
    iteration: int
    proposal: dict | None
    approved: dict | None
    last_approval: dict | None
    analysis: dict | None
    history: Annotated[list, operator.add]
    status: str
    stop_reason: str
    summary: dict | None


_REASONERS: dict[str, Reasoner] = {}


def _reasoner(kind: str) -> Reasoner:
    if kind not in _REASONERS:
        _REASONERS[kind] = get_reasoner(kind)
    return _REASONERS[kind]


def _log_llm(state: CampaignState, name: str, payload: dict) -> None:
    """Attach an LLM proposal/analysis (and raw transcript, if any) to the parent MLflow run."""
    r = _REASONERS.get(state["reasoner"])
    transcript = getattr(r, "transcript", None)
    with tracking.resume(state.get("mlflow_run_id")):
        tracking.log_dict(payload, f"llm/{name}.json")
        if transcript:
            tracking.log_dict(transcript[-1], f"llm/{name}.transcript.json")
    out = Path(state["out_dir"]) / "llm"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ nodes


def design(state: CampaignState) -> dict:
    objective = Objective(**state["objective"])
    spec = get_spec(objective.env_id)
    _log(f"[design] {state['reasoner']} reasoner is proposing the initial reward function")
    proposal = _reasoner(state["reasoner"]).propose(objective, spec.catalog(), baseline_kpis(spec.env_id))
    _log_llm(state, "proposal-iter-0", proposal)
    return {"proposal": proposal, "iteration": 0}


def approve(state: CampaignState) -> dict:
    objective = Objective(**state["objective"])
    spec = get_spec(objective.env_id)
    base = TrainConfig.from_dict(state["base_train"])
    it = state["iteration"]
    proposal = state["proposal"]
    result = approval.review(proposal, objective, spec.catalog(), base, it, state["max_timesteps"])
    prev = state["history"][-1]["report"]["config"] if state.get("history") else None

    decision = {"action": "approve", "by": "auto-policy"}
    if state["approval_mode"] == "human" and result["ok"]:
        decision = interrupt(
            {
                "iteration": it,
                "rationale": proposal.get("rationale", ""),
                "changes": approval.diff(prev, result["config"]),
                "guardrail_notes": result["issues"],
                "will_run": {
                    "reward_weights": result["config"]["reward"]["weights"],
                    "ppo": {k: result["config"]["train"][k] for k in TrainConfig.TUNABLE},
                },
                "last_kpis": state["history"][-1]["report"]["kpis"] if state.get("history") else None,
                "how_to_answer": {
                    "approve": {"action": "approve"},
                    "reject": {"action": "reject", "reason": "..."},
                    "edit": {"action": "edit", "reward_weights": {"feature": 1.0}, "train_overrides": {}},
                },
            }
        )
        decision = dict(decision or {})
        decision.setdefault("by", "human")
        if decision.get("action") == "edit":
            edited = {
                "reward_weights": {**proposal.get("reward_weights", {}), **decision.get("reward_weights", {})},
                "train_overrides": {**proposal.get("train_overrides", {}), **decision.get("train_overrides", {})},
                "rationale": proposal.get("rationale", "") + " [edited by approver]",
            }
            result = approval.review(edited, objective, spec.catalog(), base, it, state["max_timesteps"])

    record = {"iteration": it, "decision": decision.get("action"), "by": decision.get("by"), "issues": result["issues"]}
    if not result["ok"] or decision.get("action") == "reject":
        reason = decision.get("reason") or "; ".join(result["issues"]) or "rejected"
        _log(f"[approve] iteration {it} rejected: {reason}")
        return {"approved": None, "last_approval": record, "status": "stopped", "stop_reason": f"proposal rejected: {reason}"}
    _log(f"[approve] iteration {it} approved by {record['by']}" + (f" (guardrails: {result['issues']})" if result["issues"] else ""))
    return {"approved": result["config"], "last_approval": record}


def train(state: CampaignState) -> dict:
    from .config import ExperimentConfig

    cfg = ExperimentConfig.from_dict(state["approved"])
    out = Path(state["out_dir"]) / f"iter-{cfg.iteration}"
    report = run_experiment(cfg, out, parent_run_id=state.get("mlflow_run_id"))
    return {"history": [{"report": report, "approval": state.get("last_approval")}]}


def analyze(state: CampaignState) -> dict:
    objective = Objective(**state["objective"])
    spec = get_spec(objective.env_id)
    history = state["history"]
    last = history[-1]["report"]
    it = state["iteration"]
    _log(f"[analyze] {state['reasoner']} reasoner is interpreting iteration {it}")
    analysis = _reasoner(state["reasoner"]).analyze(objective, spec.catalog(), history, state["max_iterations"])
    _log_llm(state, f"analysis-iter-{it}", analysis)
    _log(f"[analyze] {analysis.get('diagnosis', '')}")

    # The stop decision is deterministic; the LLM's recommendation is advisory.
    if last["all_targets_met"]:
        return {"analysis": analysis, "status": "completed", "stop_reason": "all targets met"}
    if it + 1 >= state["max_iterations"]:
        return {"analysis": analysis, "status": "completed", "stop_reason": "iteration budget exhausted"}
    if analysis.get("recommendation") == "stop" or not analysis.get("next"):
        return {"analysis": analysis, "status": "completed", "stop_reason": "reasoner recommended stopping"}
    return {"analysis": analysis, "proposal": analysis["next"], "iteration": it + 1}


def _score(report: dict) -> tuple:
    met = sum(t["met"] for t in report["targets"].values())
    # tie-break: smallest total relative miss on unmet targets
    miss = 0.0
    for t in report["targets"].values():
        if not t["met"] and t["value"] is not None:
            b = t["target"].get("max", t["target"].get("min"))
            miss += abs(t["value"] - b) / (abs(b) + 1e-6)
    return (met, -miss)


def finalize(state: CampaignState) -> dict:
    history = state.get("history") or []
    best = max(history, key=lambda h: _score(h["report"]))["report"] if history else None
    summary = {
        "campaign_id": state["campaign_id"],
        "status": state.get("status", "completed"),
        "stop_reason": state.get("stop_reason", ""),
        "reasoner": state["reasoner"],
        "objective": state["objective"],
        "iterations_run": len(history),
        "best_iteration": best["iteration"] if best else None,
        "best_kpis": best["kpis"] if best else None,
        "best_targets": best["targets"] if best else None,
        "best_policy": best["policy_path"] if best else None,
        "best_reward_weights": best["config"]["reward"]["weights"] if best else None,
        "baseline_kpis": best["baseline_kpis"] if best else None,
        "final_analysis": state.get("analysis"),
        "mlflow_run_id": state.get("mlflow_run_id"),
    }
    out = Path(state["out_dir"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_report(state, summary), encoding="utf-8")
    with tracking.resume(state.get("mlflow_run_id")):
        if best:
            tracking.log_metrics({f"best/{k}": v for k, v in best["kpis"].items()})
        tracking.set_tags({"status": summary["status"], "stop_reason": summary["stop_reason"]})
        tracking.log_artifact(out / "report.md")
        tracking.log_artifact(out / "summary.json")
    _log(f"[finalize] {summary['stop_reason']}; best iteration = {summary['best_iteration']}")
    return {"summary": summary, "status": summary["status"]}


def render_report(state: CampaignState, summary: dict) -> str:
    obj = state["objective"]
    lines = [
        f"# Campaign {state['campaign_id']}",
        "",
        f"**Environment:** `{obj['env_id']}`  ",
        f"**Objective:** {obj['description']}  ",
        f"**Reasoner:** {state['reasoner']}  ·  **Approval:** {state['approval_mode']}  ",
        f"**Outcome:** {summary['stop_reason']} (best iteration: {summary['best_iteration']})",
        "",
    ]
    history = state.get("history") or []
    if history:
        kpi_names = list(obj["targets"])
        header = "| iter | " + " | ".join(kpi_names) + " | reward weights |"
        lines += ["## Results (held-out evaluation)", "", header, "|" + "---|" * (len(kpi_names) + 2)]
        base = history[0]["report"].get("baseline_kpis")
        if base:
            lines.append("| baseline | " + " | ".join(f"{base[k]:.3f}" for k in kpi_names) + " | rule-based thermostat |")
        target_row = []
        for k in kpi_names:
            t = obj["targets"][k]
            target_row.append(f"≤ {t['max']}" if "max" in t else f"≥ {t['min']}")
        lines.append("| target | " + " | ".join(target_row) + " | |")
        for h in history:
            r = h["report"]
            cells = [f"{r['kpis'][k]:.3f} {'✅' if r['targets'][k]['met'] else '❌'}" for k in kpi_names]
            w = ", ".join(f"{k}={v:g}" for k, v in r["config"]["reward"]["weights"].items())
            lines.append(f"| {r['iteration']} | " + " | ".join(cells) + f" | {w} |")
        lines += ["", "## Experiment log", ""]
        for h in history:
            r = h["report"]
            lines += [
                f"### Iteration {r['iteration']}",
                f"- **Reward rationale:** {r['config']['reward']['rationale']}",
                f"- **Approval:** {h.get('approval', {}).get('decision')} by {h.get('approval', {}).get('by')}"
                + (f" — guardrails: {h['approval']['issues']}" if h.get("approval", {}).get("issues") else ""),
                f"- **PPO:** {r['config']['train']['total_timesteps']} steps in {r['training']['seconds']}s, "
                f"final entropy {r['training']['final']['entropy']:.3f}",
                f"- **MLflow run:** `{r['mlflow_run_id']}`",
                "",
            ]
        if state.get("analysis"):
            lines += ["## Final analysis", "", str(state["analysis"].get("diagnosis", "")), ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ graph


def build_graph(checkpointer):
    g = StateGraph(CampaignState)
    g.add_node("design", design)
    g.add_node("approve", approve)
    g.add_node("train", train)
    g.add_node("analyze", analyze)
    g.add_node("finalize", finalize)
    g.add_edge(START, "design")
    g.add_edge("design", "approve")
    g.add_conditional_edges("approve", lambda s: "train" if s.get("approved") else "finalize", ["train", "finalize"])
    g.add_edge("train", "analyze")
    g.add_conditional_edges(
        "analyze", lambda s: "finalize" if s.get("status") in ("completed", "stopped") else "approve", ["approve", "finalize"]
    )
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


@contextmanager
def _graph(root: Path) -> Iterator[Any]:
    root.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(root / "checkpoints.sqlite")) as cp:
        yield build_graph(cp)


def _status(graph, config: dict) -> dict:
    snap = graph.get_state(config)
    values = snap.values or {}
    pending = [i.value for t in snap.tasks for i in (t.interrupts or ())]
    if pending:
        status = "awaiting_approval"
    elif not snap.next:
        status = values.get("status", "completed")
    else:
        status = "running"
    return {
        "campaign_id": values.get("campaign_id"),
        "status": status,
        "iteration": values.get("iteration"),
        "pending_approval": pending[0] if pending else None,
        "latest_kpis": values["history"][-1]["report"]["kpis"] if values.get("history") else None,
        "latest_analysis": values.get("analysis"),
        "summary": values.get("summary"),
        "out_dir": values.get("out_dir"),
        "mlflow_run_id": values.get("mlflow_run_id"),
    }


def start_campaign(
    objective: Objective,
    reasoner: str = "auto",
    approval_mode: str = "auto",
    max_iterations: int = 4,
    timesteps: int = 150_000,
    max_timesteps: int = 400_000,
    root: str | Path = "runs",
    seed: int = 0,
    campaign_id: str | None = None,
) -> dict:
    root = Path(root)
    tracking.setup()
    resolved = _reasoner(reasoner).name  # resolve "auto" once, persist the result
    _REASONERS.setdefault(resolved, _REASONERS[reasoner])
    cid = campaign_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    parent = tracking.start_parent(
        f"campaign-{cid}", tags={"env_id": objective.env_id, "reasoner": resolved, "approval": approval_mode}
    )
    with tracking.resume(parent):
        tracking.log_dict(vars(objective), "objective.json")
        tracking.log_params({"max_iterations": max_iterations, "timesteps": timesteps, "reasoner": resolved})
    state: CampaignState = {
        "campaign_id": cid,
        "objective": vars(objective),
        "reasoner": resolved,
        "approval_mode": approval_mode,
        "max_iterations": max_iterations,
        "max_timesteps": max_timesteps,
        "base_train": vars(TrainConfig(total_timesteps=timesteps, seed=seed)),
        "out_dir": str(root / cid),
        "mlflow_run_id": parent,
        "history": [],
        "status": "running",
    }
    config = {"configurable": {"thread_id": cid}}
    with _graph(root) as graph:
        graph.invoke(state, config)
        return _status(graph, config)


def resume_campaign(campaign_id: str, decision: dict, root: str | Path = "runs") -> dict:
    tracking.setup()
    config = {"configurable": {"thread_id": campaign_id}}
    with _graph(Path(root)) as graph:
        if not graph.get_state(config).values:
            raise KeyError(f"unknown campaign {campaign_id!r}")
        graph.invoke(Command(resume=decision), config)
        return _status(graph, config)


def campaign_status(campaign_id: str, root: str | Path = "runs") -> dict:
    with _graph(Path(root)) as graph:
        config = {"configurable": {"thread_id": campaign_id}}
        if not graph.get_state(config).values:
            raise KeyError(f"unknown campaign {campaign_id!r}")
        return _status(graph, config)
