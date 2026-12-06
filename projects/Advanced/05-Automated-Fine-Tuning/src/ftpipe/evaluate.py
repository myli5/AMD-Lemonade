"""Stage 5: evaluate the deployed model (and optionally a baseline) through Lemonade, then gate the release."""
from __future__ import annotations

import statistics

from .config import PipelineConfig
from .deploy import client_from
from .lemonade import LemonadeClient, LemonadeError
from .metrics import METRICS, score_all
from .utils import log, read_json, read_jsonl, write_json, write_jsonl


def build_cases(test_path: str) -> list[dict]:
    """Each case = conversation up to the final assistant turn + that turn as the reference."""
    cases = []
    for rec in read_jsonl(test_path):
        msgs = rec["messages"]
        last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        cases.append({"prompt": msgs[:last], "reference": msgs[last]["content"]})
    return cases


def run_model(client: LemonadeClient, model_id: str, cases: list[dict], cfg: PipelineConfig) -> dict:
    ec = cfg.evaluate
    client.load(model_id, ctx_size=cfg.lemonade.ctx_size, llamacpp_backend=cfg.lemonade.llamacpp_backend)
    preds, latencies, tps = [], [], []
    for i, case in enumerate(cases, 1):
        try:
            out = client.chat(model_id, case["prompt"], max_tokens=ec.max_tokens, temperature=ec.temperature,
                              **cfg.lemonade.chat_extra())
            text, err = out["text"], None
            latencies.append(out["latency_s"])
            if out["completion_tokens"] and out["latency_s"] > 0:
                tps.append(out["completion_tokens"] / out["latency_s"])
        except LemonadeError as exc:
            text, err = "", str(exc)
        scores = score_all(text, case["reference"])
        preds.append({"model": model_id, "reference": case["reference"], "prediction": text,
                      "error": err, **scores,
                      "prompt": case["prompt"][-1]["content"]})
        if i % 20 == 0 or i == len(cases):
            log.info("  %s: %d/%d", model_id, i, len(cases))

    summary = {name: round(statistics.fmean(p[name] for p in preds), 4) for name in METRICS}
    summary.update({
        "n": len(preds),
        "errors": sum(1 for p in preds if p["error"]),
        "latency_p50_s": round(statistics.median(latencies), 3) if latencies else None,
        "tokens_per_s": round(statistics.fmean(tps), 1) if tps else None,
    })
    return {"summary": summary, "predictions": preds}


def evaluate(cfg: PipelineConfig, data_outputs: dict, deploy_outputs: dict) -> dict:
    ec = cfg.evaluate
    if ec.primary_metric not in METRICS:
        raise ValueError(f"evaluate.primary_metric must be one of {list(METRICS)}")
    cases = build_cases(data_outputs["test"])
    if not cases:
        raise RuntimeError("Test split is empty; increase data.test_ratio")
    client = client_from(cfg)
    model_id = deploy_outputs["model_id"]

    log.info("Evaluating fine-tuned model %s on %d cases", model_id, len(cases))
    tuned = run_model(client, model_id, cases, cfg)
    results = {"finetuned": {"model": model_id, **tuned["summary"]}}
    all_preds = tuned["predictions"]

    baseline = deploy_outputs.get("baseline_model_id") if ec.baseline_model == "auto" else ec.baseline_model
    if baseline:
        log.info("Evaluating baseline %s", baseline)
        try:
            base = run_model(client, baseline, cases, cfg)
            results["baseline"] = {"model": baseline, **base["summary"]}
            all_preds += base["predictions"]
        except LemonadeError as exc:
            log.warning("Baseline evaluation skipped: %s", exc)

    # ---- release gate
    metric = ec.primary_metric
    tuned_score = results["finetuned"][metric]
    reasons = []
    if tuned_score < ec.min_score:
        reasons.append(f"{metric}={tuned_score:.3f} < min_score={ec.min_score}")
    if "baseline" in results:
        delta = tuned_score - results["baseline"][metric]
        results["improvement"] = round(delta, 4)
        if delta < ec.min_improvement:
            reasons.append(f"improvement {delta:+.3f} < min_improvement={ec.min_improvement}")
    passed = not reasons
    results["gate"] = {"passed": passed, "metric": metric, "reasons": reasons}

    run_dir = cfg.run_dir
    write_jsonl(run_dir / "eval" / "predictions.jsonl", all_preds)
    write_json(run_dir / "eval" / "results.json", results)

    if ec.baseline_model == "auto" and baseline:
        # The auto baseline only exists for this comparison; don't leave it in the model list.
        try:
            from .deploy import remove_model

            remove_model(client, baseline)
        except LemonadeError as exc:
            log.warning("Could not remove baseline %s: %s", baseline, exc)

    if passed:
        log.info("GATE PASSED: %s=%.3f — %s is live in Lemonade", metric, tuned_score, model_id)
    else:
        log.warning("GATE FAILED: %s", "; ".join(reasons))
        if ec.rollback_on_fail:
            try:
                from .deploy import remove_model

                remove_model(client, model_id)
                results["gate"]["rolled_back"] = True
                log.warning("Rolled back: removed %s from Lemonade", model_id)
            except LemonadeError as exc:
                log.error("Rollback failed: %s", exc)

    write_report(cfg, results)
    return results


def write_report(cfg: PipelineConfig, results: dict) -> None:
    run_dir = cfg.run_dir
    lines = [f"# Fine-tuning report: {cfg.run_name}", "",
             f"- Base model: `{cfg.model.base}`",
             f"- LoRA: r={cfg.lora.r}, alpha={cfg.lora.alpha}, targets={cfg.lora.target_modules}"]
    stats_path = run_dir / "data" / "stats.json"
    if stats_path.exists():
        s = read_json(stats_path)
        lines.append(f"- Data: {s['kept']} examples kept of {s['raw']} "
                     f"(train {s['train']} / val {s['val']} / test {s['test']})")
    tm = run_dir / "adapter" / "train_metrics.json"
    if tm.exists():
        m = read_json(tm)
        lines.append(f"- Training: loss {m['train_loss']:.4f}, eval loss {m.get('eval_loss', float('nan')):.4f}, "
                     f"{m['steps']} steps on {m['device']} ({m['precision']})")
    lines += ["", "| Model | " + " | ".join(METRICS) + " | p50 latency (s) | tok/s | errors |",
              "|---" * (len(METRICS) + 4) + "|"]
    for key in ("finetuned", "baseline"):
        if key in results:
            r = results[key]
            lines.append(f"| {key}: `{r['model']}` | " + " | ".join(f"{r[m]:.3f}" for m in METRICS)
                         + f" | {r['latency_p50_s']} | {r['tokens_per_s']} | {r['errors']} |")
    gate = results["gate"]
    lines += ["", f"**Gate ({gate['metric']}): {'PASSED' if gate['passed'] else 'FAILED'}**"]
    lines += [f"- {r}" for r in gate["reasons"]]
    if gate.get("rolled_back"):
        lines.append("- The model was removed from Lemonade (rollback_on_fail).")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
