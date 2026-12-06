"""Stage 4: register the fine-tuned GGUF with Lemonade Server, load it, and smoke-test it.

Strategies (lemonade.deploy_strategy):
  local_path        register the GGUF in place ("source": "local_path", checkpoint = absolute path)
                    -> verified against Lemonade 2026.49 via POST /v1/models/register
  extra_models_dir  copy the GGUF into Lemonade's extra_models_dir; it appears as extra.<file stem>
  huggingface       upload the GGUF to a (private) Hugging Face repo, then POST /v1/pull it

When evaluate.baseline_model is "auto", the base model's GGUF is deployed the same way as <model_name>-base.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import PipelineConfig
from .lemonade import LemonadeClient, LemonadeError
from .utils import log


def client_from(cfg: PipelineConfig) -> LemonadeClient:
    lc = cfg.lemonade
    return LemonadeClient(lc.base_url, lc.api_key, lc.timeout)


def remove_model(client: LemonadeClient, name: str) -> None:
    try:
        client.unload(name)
    except LemonadeError:
        pass  # not loaded
    client.delete(name)


def _replace_existing(client: LemonadeClient, name: str) -> None:
    if client.has_model(name):
        log.info("Replacing existing model %s", name)
        remove_model(client, name)


def _deploy_local_path(client: LemonadeClient, cfg: PipelineConfig, name: str, gguf: Path) -> str:
    lc = cfg.lemonade
    _replace_existing(client, name)
    payload = {"model_name": name, "recipe": lc.recipe, "checkpoint": str(gguf.resolve()),
               "source": "local_path", "labels": lc.labels}
    errors = []
    for attempt in (client.register, client.pull):
        try:
            attempt(payload)
            log.info("Registered %s -> %s (via %s)", name, gguf.name, attempt.__name__)
            return name
        except LemonadeError as exc:
            errors.append(f"{attempt.__name__}: {exc}")
    raise LemonadeError(
        "Could not register local GGUF. Your Lemonade version may not support local_path; "
        "try deploy_strategy: extra_models_dir or huggingface.\n" + "\n".join(errors))


def _deploy_extra_dir(client: LemonadeClient, cfg: PipelineConfig, name: str, gguf: Path) -> str:
    lc = cfg.lemonade
    if not lc.extra_models_dir:
        raise ValueError("lemonade.extra_models_dir must be set (and match Lemonade's extra_models_dir setting)")
    dest = Path(lc.extra_models_dir) / gguf.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gguf, dest)
    log.info("Copied %s -> %s", gguf, dest)
    model_id = f"extra.{gguf.stem}"
    if not client.wait_for_model(model_id, timeout=120):
        matches = sorted(i for i in client.model_ids() if i and i.startswith("extra.") and gguf.stem in i)
        if not matches:
            raise LemonadeError(f"{dest} was not picked up by Lemonade. Check `lemonade config` extra_models_dir.")
        model_id = matches[0]
    return model_id


def _deploy_huggingface(client: LemonadeClient, cfg: PipelineConfig, name: str, gguf: Path) -> str:
    from huggingface_hub import HfApi

    lc = cfg.lemonade
    if not lc.hf_repo:
        raise ValueError("lemonade.hf_repo must be set for the huggingface strategy")
    api = HfApi()
    api.create_repo(lc.hf_repo, private=True, exist_ok=True)
    log.info("Uploading %s to hf://%s", gguf.name, lc.hf_repo)
    api.upload_file(path_or_fileobj=str(gguf), path_in_repo=gguf.name, repo_id=lc.hf_repo)
    _replace_existing(client, name)
    client.pull({"model_name": name, "recipe": lc.recipe,
                 "checkpoint": f"{lc.hf_repo}:{gguf.name}", "labels": lc.labels})
    return name


STRATEGIES = {
    "local_path": _deploy_local_path,
    "extra_models_dir": _deploy_extra_dir,
    "huggingface": _deploy_huggingface,
}


def deploy(cfg: PipelineConfig, export_outputs: dict) -> dict:
    lc = cfg.lemonade
    if lc.deploy_strategy not in STRATEGIES:
        raise ValueError(f"Unknown deploy_strategy {lc.deploy_strategy!r}; choose from {list(STRATEGIES)}")
    if not lc.model_name.startswith("user."):
        raise ValueError("lemonade.model_name must start with 'user.' (Lemonade's namespace for custom models)")
    strategy = STRATEGIES[lc.deploy_strategy]

    client = client_from(cfg)
    log.info("Lemonade Server at %s%s: %s", lc.base_url, client.prefix, client.health_summary())

    gguf = Path(export_outputs["gguf_path"])
    if not gguf.exists():
        raise FileNotFoundError(gguf)
    model_id = strategy(client, cfg, lc.model_name, gguf)
    outputs = {"model_id": model_id, "strategy": lc.deploy_strategy, "gguf_path": str(gguf)}

    if export_outputs.get("baseline_gguf_path"):
        outputs["baseline_model_id"] = strategy(
            client, cfg, f"{lc.model_name}-base", Path(export_outputs["baseline_gguf_path"]))

    client.load(model_id, ctx_size=lc.ctx_size, llamacpp_backend=lc.llamacpp_backend)
    msgs = [{"role": "system", "content": cfg.data.system_prompt}] if cfg.data.system_prompt else []
    msgs.append({"role": "user", "content": "Hello! Reply with one short sentence."})
    smoke = client.chat(model_id, msgs, max_tokens=64, **lc.chat_extra())
    if not (smoke["text"].strip() or smoke["reasoning"].strip()):
        raise LemonadeError(f"Smoke test returned an empty reply from {model_id}")
    log.info("Smoke test OK (%.2fs): %r", smoke["latency_s"], smoke["text"][:120])
    outputs["smoke_test"] = smoke["text"][:200]
    return outputs
