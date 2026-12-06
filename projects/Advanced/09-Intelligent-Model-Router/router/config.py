from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


class LemonadeSettings(BaseModel):
    base_url: str = "http://localhost:13305/api/v1"
    api_key: str = "lemonade"
    timeout_seconds: float = 300


class TierSettings(BaseModel):
    description: str = ""
    models: list[str] = Field(min_length=1)
    max_score: float = Field(ge=0, le=1)


class ClassifierSettings(BaseModel):
    mode: Literal["heuristic", "llm", "hybrid"] = "hybrid"
    ambiguity_margin: float = 0.06
    llm_timeout_seconds: float = 10
    # Models to grade requests with, first installed one wins; empty = cheapest tier's model.
    grader_models: list[str] = []


class RoutingSettings(BaseModel):
    fallback_across_tiers: bool = True
    check_availability: bool = True
    model_cache_seconds: float = 30


class Settings(BaseModel):
    lemonade: LemonadeSettings = LemonadeSettings()
    tiers: dict[str, TierSettings]
    model_options: dict[str, dict[str, Any]] = {}
    classifier: ClassifierSettings = ClassifierSettings()
    routing: RoutingSettings = RoutingSettings()

    @model_validator(mode="after")
    def _sort_tiers(self) -> "Settings":
        if not self.tiers:
            raise ValueError("at least one tier must be configured")
        # Keep tiers ordered by ascending max_score so index == capability rank.
        self.tiers = dict(sorted(self.tiers.items(), key=lambda kv: kv[1].max_score))
        last = list(self.tiers.values())[-1]
        if last.max_score < 1.0:
            raise ValueError("the highest tier must have max_score 1.0 so every score maps to a tier")
        return self

    @property
    def tier_names(self) -> list[str]:
        return list(self.tiers)


def _env_overrides(raw: dict) -> dict:
    env = os.environ
    lem = raw.setdefault("lemonade", {})
    if v := env.get("LEMONADE_BASE_URL"):
        lem["base_url"] = v
    if v := env.get("LEMONADE_API_KEY"):
        lem["api_key"] = v
    clf = raw.setdefault("classifier", {})
    if v := env.get("ROUTER_CLASSIFIER_MODE"):
        clf["mode"] = v
    # ROUTER_TIER_<NAME>_MODELS="model-a,model-b"
    for name, tier in raw.get("tiers", {}).items():
        if v := env.get(f"ROUTER_TIER_{name.upper()}_MODELS"):
            tier["models"] = [m.strip() for m in v.split(",") if m.strip()]
    return raw


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path or os.environ.get("ROUTER_CONFIG", DEFAULT_CONFIG_PATH))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Settings.model_validate(_env_overrides(raw))
