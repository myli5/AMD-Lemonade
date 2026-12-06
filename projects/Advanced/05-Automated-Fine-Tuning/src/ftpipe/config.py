"""Typed pipeline configuration loaded from YAML, with dotted-key CLI overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class DataConfig:
    source: str = "data/sample/unit_conversions.jsonl"
    hf_split: str = "train"
    format: str = "auto"
    system_prompt: Optional[str] = None
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    max_test_samples: Optional[int] = 200
    dedupe: bool = True
    min_chars: int = 1
    max_tokens: int = 2048


@dataclass
class ModelConfig:
    base: str = "Qwen/Qwen2.5-0.5B-Instruct"
    trust_remote_code: bool = False


@dataclass
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: Any = "all-linear"


@dataclass
class TrainConfig:
    epochs: float = 3
    learning_rate: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 4
    warmup_ratio: float = 0.03
    lr_scheduler: str = "cosine"
    weight_decay: float = 0.0
    logging_steps: int = 10
    eval_steps: int = 50
    gradient_checkpointing: bool = True
    precision: str = "auto"
    device: str = "auto"
    load_in_4bit: bool = False
    # transformers>=5 swaps in optimized kernels from the HF Hub by default. Several need Triton, which isn't
    # available on Windows/ROCm, so they're off unless you opt in.
    use_hub_kernels: bool = False
    early_stopping_patience: Optional[int] = 3
    max_steps: int = -1


@dataclass
class ExportConfig:
    llama_cpp_dir: str = "tools/llama.cpp"
    auto_clone_llama_cpp: bool = True
    outtype: str = "q8_0"
    quantize: Optional[str] = None
    quantize_bin: Optional[str] = None


@dataclass
class LemonadeConfig:
    base_url: str = "http://localhost:13305"
    api_key: Optional[str] = None
    timeout: int = 600
    model_name: str = "user.finetuned"
    recipe: str = "llamacpp"
    labels: list = field(default_factory=lambda: ["chat"])
    deploy_strategy: str = "local_path"
    extra_models_dir: Optional[str] = None
    hf_repo: Optional[str] = None
    ctx_size: Optional[int] = 4096
    llamacpp_backend: Optional[str] = None
    enable_thinking: Optional[bool] = False  # sent with chat requests; null = model default

    def chat_extra(self) -> dict:
        return {} if self.enable_thinking is None else {"enable_thinking": self.enable_thinking}


@dataclass
class EvalConfig:
    baseline_model: Optional[str] = "auto"
    max_tokens: int = 128
    temperature: float = 0.0
    primary_metric: str = "exact_match"
    min_score: float = 0.0
    min_improvement: float = 0.0
    rollback_on_fail: bool = True


@dataclass
class PipelineConfig:
    run_name: str = "run"
    output_dir: str = "runs"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    lemonade: LemonadeConfig = field(default_factory=LemonadeConfig)
    evaluate: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _build(cls, values: dict | None):
    values = values or {}
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        sub = _SECTIONS.get(name) if cls is PipelineConfig else None
        kwargs[name] = _build(sub, value) if sub else value
    return cls(**kwargs)


_SECTIONS = {
    "data": DataConfig,
    "model": ModelConfig,
    "lora": LoraConfig,
    "train": TrainConfig,
    "export": ExportConfig,
    "lemonade": LemonadeConfig,
    "evaluate": EvalConfig,
}


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """Apply `section.key=value` overrides; values are parsed as YAML scalars."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, value = item.split("=", 1)
        node = raw
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> PipelineConfig:
    raw: dict = {}
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    raw = apply_overrides(raw, overrides or [])
    return _build(PipelineConfig, raw)
