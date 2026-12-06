"""MLflow experiment tracking.

One MLflow *parent run* per campaign (objective), one *child run* per PPO
experiment. LLM proposals and analyses are attached as artifacts so every
reward change is auditable next to the metrics it produced.

Set ``LLMRL_NO_MLFLOW=1`` to disable tracking (used by the quick tests).
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Iterator

_ENABLED = os.environ.get("LLMRL_NO_MLFLOW") != "1"
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")  # no git binary is fine
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
if _ENABLED:
    import logging

    logging.getLogger("mlflow").setLevel(logging.ERROR)
    import mlflow

DEFAULT_URI = "sqlite:///mlflow.db"
EXPERIMENT = "llm-guided-rl"


def setup(tracking_uri: str | None = None, experiment: str = EXPERIMENT) -> None:
    if not _ENABLED:
        return
    mlflow.set_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(experiment)


def start_parent(name: str, tags: dict[str, str] | None = None) -> str | None:
    if not _ENABLED:
        return None
    run = mlflow.start_run(run_name=name, tags=tags)
    mlflow.end_run()
    return run.info.run_id


@contextlib.contextmanager
def child_run(name: str, parent_run_id: str | None) -> Iterator[Any]:
    if not _ENABLED:
        yield None
        return
    tags = {"mlflow.parentRunId": parent_run_id} if parent_run_id else None
    with mlflow.start_run(run_name=name, tags=tags) as run:
        yield run


@contextlib.contextmanager
def resume(run_id: str | None) -> Iterator[None]:
    if not _ENABLED or not run_id:
        yield
        return
    with mlflow.start_run(run_id=run_id):
        yield


def log_params(params: dict[str, Any]) -> None:
    if _ENABLED and mlflow.active_run():
        mlflow.log_params({k: (str(v)[:500]) for k, v in params.items()})


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    if _ENABLED and mlflow.active_run():
        clean = {k.replace(" ", "_"): float(v) for k, v in metrics.items() if v == v}  # drop NaN
        mlflow.log_metrics(clean, step=step)


def log_text(text: str, name: str) -> None:
    if _ENABLED and mlflow.active_run():
        mlflow.log_text(text or "", name)


def log_dict(d: dict[str, Any], name: str) -> None:
    if _ENABLED and mlflow.active_run():
        mlflow.log_text(json.dumps(d, indent=2, default=str), name)


def log_artifact(path: Path) -> None:
    if _ENABLED and mlflow.active_run():
        mlflow.log_artifact(str(path))


def set_tags(tags: dict[str, str]) -> None:
    if _ENABLED and mlflow.active_run():
        mlflow.set_tags(tags)
