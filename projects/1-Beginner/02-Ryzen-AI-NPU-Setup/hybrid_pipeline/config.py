"""Configuration loading: TOML file deep-merged over built-in defaults."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.toml"

DEFAULTS: dict[str, Any] = {
    "pipeline": {"images": ["assets/images"], "results_dir": "results", "strict": False},
    "telemetry": {
        "interval_ms": 200,
        "idle_baseline_s": 2.0,
        "llm_server_process_names": ["lemonade", "llama-server"],
    },
    "npu": {
        "enabled": True,
        "model": "models/resnet50-v1-12.onnx",
        "labels": "models/synset.txt",
        "providers": ["VitisAIExecutionProvider"],
        "fallback_providers": ["CPUExecutionProvider"],
        "provider_options": {"cache_dir": "cache/vitisai", "cache_key": "npu_model"},
        "warmup": 3,
        "iterations": 20,
        "batch_size": 1,
        "top_k": 5,
        "python": "",
    },
    "igpu": {
        "enabled": True,
        "model": "models/resnet50-v1-12.onnx",
        "labels": "models/synset.txt",
        "providers": ["DmlExecutionProvider"],
        "fallback_providers": ["CPUExecutionProvider"],
        "provider_options": {"device_id": 0},
        "warmup": 3,
        "iterations": 20,
        "batch_size": 8,
        "top_k": 5,
        "python": "",
    },
    "llm": {
        "enabled": True,
        "base_url": "auto",
        "model": "",
        "max_tokens": 256,
        "temperature": 0.2,
        "timeout_s": 300,
        "system_prompt": "You are the reasoning stage of an on-device vision pipeline.",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_path(p: str | Path, root: Path = PROJECT_ROOT) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (root / path)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if cfg_path.exists():
        # utf-8-sig: tolerate a BOM (Windows editors / PowerShell add one).
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8-sig"))
    elif path:
        raise FileNotFoundError(f"config file not found: {cfg_path}")
    cfg = deep_merge(DEFAULTS, data)
    cfg["_source"] = str(cfg_path) if cfg_path.exists() else "<defaults>"
    return cfg
