"""LLM reasoning: reward design and result interpretation.

``LemonadeReasoner`` talks to a Lemonade Server (local LLM, OpenAI-compatible
API). ``HeuristicReasoner`` is a transparent rule-based stand-in with the same
interface so the demo runs without a model; it is clearly labelled as such in
every proposal it makes.

Both return the same structures:

* proposal  = {"reward_weights": {feature: w}, "train_overrides": {...}, "rationale": str}
* analysis  = {"diagnosis": str, "recommendation": "continue"|"stop", "next": proposal|None}

The reasoner proposes; ``llmrl.approval`` decides what actually runs; PPO learns.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Protocol

from .config import Objective, TrainConfig


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Reasoner(Protocol):
    name: str

    def propose(self, objective: Objective, catalog: dict[str, Any], baseline: dict | None) -> dict[str, Any]: ...

    def analyze(
        self, objective: Objective, catalog: dict[str, Any], history: list[dict[str, Any]], max_iterations: int
    ) -> dict[str, Any]: ...


def summarize_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact, prompt-friendly view of past experiments."""
    out = []
    for h in history:
        r = h["report"]
        out.append(
            {
                "iteration": r["iteration"],
                "reward_weights": r["config"]["reward"]["weights"],
                "ppo": {k: r["config"]["train"][k] for k in TrainConfig.TUNABLE},
                "kpis": {k: round(v, 4) for k, v in r["kpis"].items()},
                "targets": {k: {"value": round(v["value"], 4), "met": v["met"], **v["target"]} for k, v in r["targets"].items()},
                "training": {
                    "final_entropy": round(r["training"]["final"]["entropy"], 3),
                    "final_shaped_return": round(r["training"]["final"]["shaped_return"], 3),
                    "first_shaped_return": round(r["training"]["first"]["shaped_return"], 3),
                },
            }
        )
    return out


# --------------------------------------------------------------------------
# Heuristic stand-in
# --------------------------------------------------------------------------


class HeuristicReasoner:
    """Deterministic rules that mimic what we ask the LLM to do."""

    name = "heuristic"

    def propose(self, objective, catalog, baseline):
        weights: dict[str, float] = {}
        for kpi in objective.targets:
            for feat, sign in catalog["kpi_drivers"].get(kpi, {}).items():
                weights[feat] = float(sign)
        return {
            "reward_weights": weights,
            "train_overrides": {},
            "rationale": (
                "[heuristic stand-in for the LLM] Start neutral: every feature that drives a targeted KPI "
                "gets unit weight with the sign that moves the KPI toward its target. Let the first PPO "
                "run reveal which targets are hard before changing the balance."
            ),
        }

    def analyze(self, objective, catalog, history, max_iterations):
        last = history[-1]["report"]
        targets = last["targets"]
        unmet = {k: v for k, v in targets.items() if not v["met"]}
        if not unmet:
            return {
                "diagnosis": "[heuristic] All targets met by the greedy PPO policy on held-out days.",
                "recommendation": "stop",
                "next": None,
            }
        weights = dict(last["config"]["reward"]["weights"])
        notes = []
        for kpi, t in unmet.items():
            bound = t["target"].get("max", t["target"].get("min"))
            gap = abs(t["value"] - bound) / (abs(bound) + 1e-6)
            factor = min(3.0, 1.5 + 4.0 * gap)
            for feat, sign in catalog["kpi_drivers"].get(kpi, {}).items():
                old = weights.get(feat, 0.0)
                new = old * factor if old * sign > 0 else 0.5 * sign
                weights[feat] = round(new, 3)
                notes.append(f"{kpi}={t['value']:.3f} misses {t['target']} -> {feat}: {old} -> {weights[feat]}")
        # Targets met with plenty of slack can give a little back.
        for kpi, t in targets.items():
            if t["met"] and kpi not in unmet:
                bound = t["target"].get("max", t["target"].get("min"))
                slack = abs(t["value"] - bound) / (abs(bound) + 1e-6)
                if slack > 0.5:
                    for feat in catalog["kpi_drivers"].get(kpi, {}):
                        if all(feat not in catalog["kpi_drivers"].get(u, {}) for u in unmet):
                            weights[feat] = round(weights.get(feat, 0.0) * 0.7, 3)
                            notes.append(f"{kpi} has {slack:.0%} slack -> relax {feat} to {weights[feat]}")
        overrides = {}
        final = last["training"]["final"]
        if final["entropy"] > 0.6:
            overrides["total_timesteps"] = int(last["config"]["train"]["total_timesteps"] * 1.5)
            notes.append("policy entropy still high at the end of training -> 1.5x training budget")
        return {
            "diagnosis": "[heuristic] " + "; ".join(notes),
            "recommendation": "continue",
            "next": {
                "reward_weights": weights,
                "train_overrides": overrides,
                "rationale": "[heuristic stand-in for the LLM] Strengthen the drivers of unmet targets in proportion to the gap.",
            },
        }


# --------------------------------------------------------------------------
# Lemonade (local LLM, OpenAI-compatible)
# --------------------------------------------------------------------------

SYSTEM = """You are the experiment-design assistant in a reinforcement-learning lab.
PPO trains the policy; you never train or act in the environment yourself.
Your job: (1) design reward functions as weights over a fixed catalogue of named
features, and (2) interpret evaluation results to propose the next experiment.

Rules:
- reward = sum(weight * feature). Use only feature names from the catalogue.
- Weights must be in [-10, 10]. Penalties are negative, bonuses positive.
- Targets are judged on true task KPIs from held-out evaluation, not on the shaped reward.
- PPO normalises the reward scale, so only the RATIOS between weights matter;
  multiplying every weight by the same number changes nothing.
- Trade-offs are real: pushing one KPI often hurts another. A target met with
  lots of slack is room to spend: lower its weights to help an unmet target.
- Change a few weights at a time and say which KPI each change is meant to move.
- You may suggest PPO overrides only for: learning_rate, ent_coef, gamma, total_timesteps, clip_coef.
- Answer with ONE JSON object and nothing else."""

PROPOSE_TMPL = """Objective: {description}
Targets: {targets}

Environment catalogue:
{catalog}

Baseline (hand-written rule-based controller) KPIs: {baseline}

Design the first reward function. Respond with JSON:
{{"reward_weights": {{"<feature>": <float>, ...}},
  "train_overrides": {{}},
  "rationale": "<2-4 sentences>"}}"""

ANALYZE_TMPL = """Objective: {description}
Targets: {targets}

Environment catalogue:
{catalog}

Baseline (hand-written rule-based controller) KPIs: {baseline}

Experiments so far (latest last), iteration budget {used}/{budget}:
{history}

Analyse the latest result against the targets and earlier runs. If every target
is met, recommend "stop". Otherwise propose the next reward weights (and any PPO
overrides) that should close the remaining gaps. Respond with JSON:
{{"diagnosis": "<what happened and why, 2-5 sentences>",
  "recommendation": "continue" | "stop",
  "next": {{"reward_weights": {{...}}, "train_overrides": {{...}}, "rationale": "<why>"}} | null}}"""


def _extract_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if fence:
        return json.loads(fence.group(1))
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in LLM response")
    return json.loads(text[start : end + 1])


# Lemonade's default port moved from 8000 to 13305; try both unless told.
DEFAULT_URLS = ("http://localhost:13305/api/v1", "http://localhost:8000/api/v1")


def _list_models(base_url: str, timeout: float = 2.0) -> list[dict[str, Any]]:
    import urllib.request

    with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=timeout) as r:
        return json.loads(r.read()).get("data", [])


def find_lemonade() -> tuple[str, list[dict[str, Any]]] | None:
    """Return (base_url, models) for the first reachable Lemonade Server."""
    urls = [os.environ["LEMONADE_BASE_URL"]] if os.environ.get("LEMONADE_BASE_URL") else DEFAULT_URLS
    for url in urls:
        try:
            models = _list_models(url)
        except Exception:  # noqa: BLE001
            continue
        return url, models
    return None


def pick_chat_model(models: list[dict[str, Any]]) -> str:
    """Prefer instruct-tuned chat LLMs (clean JSON, no long reasoning traces), then larger ones."""
    chat = [m for m in models if "chat" in (m.get("labels") or ["chat"])]
    if not chat:
        raise RuntimeError("Lemonade Server has no chat model installed (try: lemonade-server pull Qwen3-4B-Instruct-2507-GGUF)")
    chat.sort(key=lambda m: ("instruct" in m["id"].lower(), "reasoning" not in (m.get("labels") or []), m.get("size") or 0), reverse=True)
    return chat[0]["id"]


class LemonadeReasoner:
    name = "lemonade"

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 600.0) -> None:
        from openai import OpenAI

        found = None if base_url else find_lemonade()
        if not base_url and not found:
            raise RuntimeError("Lemonade Server not reachable; start it or set LEMONADE_BASE_URL")
        self.base_url = base_url or found[0]
        self.client = OpenAI(base_url=self.base_url, api_key=os.environ.get("LEMONADE_API_KEY", "lemonade"), timeout=timeout)
        self.model = model or os.environ.get("LEMONADE_MODEL") or pick_chat_model(found[1] if found else _list_models(self.base_url))
        self.transcript: list[dict[str, str]] = []
        self.fallback = HeuristicReasoner()

    def _ask(self, prompt: str) -> dict[str, Any]:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        last_err: Exception | None = None
        for attempt in range(2):
            resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0.2)
            text = resp.choices[0].message.content or ""
            self.transcript.append({"prompt": prompt, "response": text})
            try:
                return _extract_json(text)
            except (ValueError, json.JSONDecodeError) as e:
                last_err = e
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "That was not valid JSON. Reply with the JSON object only."},
                ]
        raise ValueError(f"LLM did not return valid JSON: {last_err}")

    def _ctx(self, objective, catalog, baseline):
        return {
            "description": objective.description,
            "targets": json.dumps(objective.targets),
            "catalog": json.dumps(catalog, indent=1),
            "baseline": json.dumps({k: round(v, 3) for k, v in (baseline or {}).items()}),
        }

    def propose(self, objective, catalog, baseline):
        try:
            out = self._ask(PROPOSE_TMPL.format(**self._ctx(objective, catalog, baseline)))
            out.setdefault("train_overrides", {})
            out["rationale"] = f"[{self.model}] " + str(out.get("rationale", ""))
            return out
        except Exception as e:  # noqa: BLE001 - never let a bad generation kill a campaign
            _log(f"[lemonade] propose failed ({e}); using heuristic fallback")
            return self.fallback.propose(objective, catalog, baseline)

    def analyze(self, objective, catalog, history, max_iterations):
        baseline = history[-1]["report"].get("baseline_kpis")
        prompt = ANALYZE_TMPL.format(
            **self._ctx(objective, catalog, baseline),
            used=len(history),
            budget=max_iterations,
            history=json.dumps(summarize_history(history), indent=1),
        )
        try:
            out = self._ask(prompt)
            out.setdefault("recommendation", "continue")
            out["diagnosis"] = f"[{self.model}] " + str(out.get("diagnosis", ""))
            return out
        except Exception as e:  # noqa: BLE001
            _log(f"[lemonade] analyze failed ({e}); using heuristic fallback")
            return self.fallback.analyze(objective, catalog, history, max_iterations)


def get_reasoner(kind: str = "auto") -> Reasoner:
    if kind == "heuristic":
        return HeuristicReasoner()
    if kind == "lemonade":
        r = LemonadeReasoner()
        _log(f"[reasoner] Lemonade Server at {r.base_url}, model {r.model}")
        return r
    try:
        r = LemonadeReasoner()
        _log(f"[reasoner] Lemonade Server found at {r.base_url}, model {r.model}")
        return r
    except Exception as e:  # noqa: BLE001
        _log(f"[reasoner] {e}; using the heuristic stand-in (pass --reasoner lemonade to require it)")
        return HeuristicReasoner()
