"""Orchestrates the stages with resumable state: prepare -> train -> export -> deploy -> evaluate."""
from __future__ import annotations

import time
import traceback

from .config import PipelineConfig
from .utils import RunState, log, write_json

STAGES = ["prepare", "train", "export", "deploy", "evaluate"]


def _run_stage(stage: str, cfg: PipelineConfig, state: RunState) -> dict:
    # Imports are lazy so lightweight stages (prepare/deploy/evaluate) don't need torch installed.
    if stage == "prepare":
        from .data import prepare
        return prepare(cfg)
    if stage == "train":
        from .train import train
        return train(cfg, state.outputs("prepare"))
    if stage == "export":
        from .export import export
        return export(cfg, state.outputs("train"))
    if stage == "deploy":
        from .deploy import deploy
        return deploy(cfg, state.outputs("export"))
    if stage == "evaluate":
        from .evaluate import evaluate
        return evaluate(cfg, state.outputs("prepare"), state.outputs("deploy"))
    raise ValueError(stage)


def run(cfg: PipelineConfig, stages: list[str] | None = None, force: bool = False) -> RunState:
    stages = sorted(stages or STAGES, key=STAGES.index)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.resolved.json", cfg.to_dict())
    state = RunState(run_dir)

    if force:  # re-running a stage invalidates everything downstream of it
        first = min(STAGES.index(s) for s in stages)
        state.reset_from(STAGES[first:])

    for stage in stages:
        idx = STAGES.index(stage)
        missing = [s for s in STAGES[:idx] if not state.done(s) and s not in stages]
        if missing and stage != "prepare":
            raise RuntimeError(f"Stage '{stage}' needs {missing} to be completed first")
        if state.done(stage):
            log.info("== %s: already done, skipping (use --force to redo)", stage)
            continue
        log.info("== %s: starting", stage)
        t0 = time.time()
        state.mark(stage, "running")
        try:
            outputs = _run_stage(stage, cfg, state)
        except Exception as exc:
            state.mark(stage, "failed", error=f"{exc}\n{traceback.format_exc()}")
            log.error("== %s: FAILED — %s", stage, exc)
            raise
        state.mark(stage, "done", outputs)
        log.info("== %s: done in %.1fs", stage, time.time() - t0)
    return state
