import os

os.environ["LLMRL_NO_MLFLOW"] = "1"

import json  # noqa: E402

import numpy as np  # noqa: E402

from llmrl import approval  # noqa: E402
from llmrl.config import Objective, TrainConfig  # noqa: E402
from llmrl.envs import RewardShapingWrapper, get_spec  # noqa: E402
from llmrl.reasoning import HeuristicReasoner, _extract_json  # noqa: E402
from llmrl.workflow import campaign_status, resume_campaign, start_campaign  # noqa: E402


def _objective(env_id="Thermostat-v0"):
    spec = get_spec(env_id)
    return Objective(env_id=env_id, **spec.default_objective)


def test_reward_wrapper_uses_only_weighted_features():
    spec = get_spec("Thermostat-v0")
    env = RewardShapingWrapper(spec.make(), {"energy_cost": -2.0})
    env.reset(seed=1)
    _, r, _, _, info = env.step(2)
    assert np.isclose(r, -2.0 * info["features"]["energy_cost"])


def test_guardrails_drop_and_clamp():
    obj = _objective()
    proposal = {
        "reward_weights": {"energy_cost": -50, "made_up": 3, "switching": "x"},
        "train_overrides": {"learning_rate": 1.0, "n_envs": 999, "total_timesteps": 10**9},
    }
    out = approval.review(proposal, obj, get_spec(obj.env_id).catalog(), TrainConfig(), 0, max_timesteps=200_000)
    cfg = out["config"]
    assert cfg["reward"]["weights"] == {"energy_cost": -10.0}
    assert cfg["train"]["learning_rate"] == TrainConfig.TUNABLE["learning_rate"][1]
    assert cfg["train"]["n_envs"] == TrainConfig().n_envs
    assert cfg["train"]["total_timesteps"] == 200_000
    assert len(out["issues"]) == 6  # 3 weight fixes + 3 PPO override fixes


def test_guardrails_reject_empty_reward():
    obj = _objective()
    out = approval.review({"reward_weights": {}}, obj, get_spec(obj.env_id).catalog(), TrainConfig(), 0, 10**5)
    assert not out["ok"]


def test_extract_json_handles_think_and_fences():
    text = '<think>{"no": 1}</think> Sure:\n```json\n{"reward_weights": {"alive": 1}}\n```'
    assert _extract_json(text) == {"reward_weights": {"alive": 1}}


def test_heuristic_strengthens_unmet_drivers():
    obj = _objective()
    cat = get_spec(obj.env_id).catalog()
    r = HeuristicReasoner()
    first = r.propose(obj, cat, None)
    kpis = {"comfort_rate": 0.5, "energy_cost": 10.0, "frost_degree_hours": 0.0, "switches": 5}
    report = {
        "iteration": 0,
        "kpis": kpis,
        "targets": obj.check(kpis),
        "config": {"reward": {"weights": first["reward_weights"]}, "train": vars(TrainConfig())},
        "training": {"final": {"entropy": 0.2, "shaped_return": 0}, "first": {"shaped_return": 0}},
    }
    nxt = r.analyze(obj, cat, [{"report": report}], 4)["next"]["reward_weights"]
    assert nxt["in_comfort_band"] > first["reward_weights"]["in_comfort_band"]
    assert nxt["energy_cost"] == first["reward_weights"]["energy_cost"]


def test_campaign_human_approval_roundtrip(tmp_path):
    status = start_campaign(
        _objective("CartPole-v1"), reasoner="heuristic", approval_mode="human",
        max_iterations=2, timesteps=2_048, root=tmp_path, campaign_id="t",
    )
    assert status["status"] == "awaiting_approval"
    assert status["pending_approval"]["iteration"] == 0

    status = resume_campaign("t", {"action": "edit", "reward_weights": {"cart_offset": -0.5}}, root=tmp_path)
    assert status["latest_kpis"] is not None
    if status["status"] == "awaiting_approval":
        status = resume_campaign("t", {"action": "reject", "reason": "enough"}, root=tmp_path)
    assert status["status"] in ("completed", "stopped")
    assert campaign_status("t", root=tmp_path)["summary"]["iterations_run"] >= 1
    summary = json.loads((tmp_path / "t" / "summary.json").read_text(encoding="utf-8"))
    assert summary["best_reward_weights"]["cart_offset"] == -0.5
