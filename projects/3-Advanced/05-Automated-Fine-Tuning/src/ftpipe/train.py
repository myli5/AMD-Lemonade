"""Stage 2: LoRA fine-tuning with Hugging Face transformers + PEFT.

Loss is computed on assistant turns only (prompt tokens are masked with -100).
Runs on CUDA or ROCm GPUs (both appear as torch "cuda") or on CPU.
"""
from __future__ import annotations

import math
from pathlib import Path

from .config import PipelineConfig
from .utils import log, read_jsonl, write_json

IGNORE = -100


def resolve_device_and_dtype(train_cfg):
    import torch

    device = train_cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = train_cfg.precision
    if precision == "auto":
        if device == "cuda":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            precision = "fp32"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    return device, precision, dtype


def configure_hub_kernels(enabled: bool) -> None:
    """Must run before models are loaded; transformers reads USE_HUB_KERNELS in from_pretrained."""
    import os

    os.environ["USE_HUB_KERNELS"] = "YES" if enabled else "NO"


def dtype_kwarg(dtype) -> dict:
    """transformers renamed `torch_dtype` -> `dtype` in 4.56."""
    import transformers
    from packaging.version import Version

    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    return {key: dtype}


def tokenize_conversation(messages: list[dict], tokenizer, max_tokens: int) -> dict | None:
    """Tokenize a chat with the model's chat template, masking everything except assistant replies."""
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [IGNORE] * len(input_ids)

    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        upto = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False)
        start = len(tokenizer(prefix, add_special_tokens=False)["input_ids"])
        end = len(tokenizer(upto, add_special_tokens=False)["input_ids"])
        for j in range(start, min(end, len(input_ids))):
            labels[j] = input_ids[j]

    if len(input_ids) > max_tokens:
        return None  # drop rather than silently truncate the answer
    if all(l == IGNORE for l in labels):
        return None
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for b in batch:
            pad = width - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad_id] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
            out["labels"].append(b["labels"] + [IGNORE] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def _encode_split(path: str, tokenizer, max_tokens: int, name: str) -> list[dict]:
    rows, dropped = [], 0
    for rec in read_jsonl(path):
        enc = tokenize_conversation(rec["messages"], tokenizer, max_tokens)
        if enc is None:
            dropped += 1
        else:
            rows.append(enc)
    log.info("%s: %d examples tokenized (%d dropped: too long / no assistant tokens)", name, len(rows), dropped)
    return rows


def train(cfg: PipelineConfig, data_outputs: dict) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback, Trainer,
                              TrainingArguments, set_seed)

    tc = cfg.train
    configure_hub_kernels(tc.use_hub_kernels)
    set_seed(cfg.seed)
    device, precision, dtype = resolve_device_and_dtype(tc)
    log.info("Training on %s with %s precision (torch %s)", device, precision, torch.__version__)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.base, trust_remote_code=cfg.model.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        raise RuntimeError(f"{cfg.model.base} has no chat template; use an instruct/chat base model.")

    train_rows = _encode_split(data_outputs["train"], tokenizer, cfg.data.max_tokens, "train")
    val_rows = _encode_split(data_outputs["val"], tokenizer, cfg.data.max_tokens, "val")
    if not train_rows:
        raise RuntimeError("No training examples left after tokenization.")

    load_kwargs = {"trust_remote_code": cfg.model.trust_remote_code, **dtype_kwarg(dtype)}
    if tc.load_in_4bit:
        from transformers import BitsAndBytesConfig  # requires bitsandbytes for your GPU

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.model.base, **load_kwargs)
    if tc.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=tc.gradient_checkpointing)
    elif device == "cuda":
        model.to("cuda")

    if tc.gradient_checkpointing:
        model.enable_input_require_grads()
        model.config.use_cache = False

    lc = cfg.lora
    model = get_peft_model(model, LoraConfig(
        r=lc.r, lora_alpha=lc.alpha, lora_dropout=lc.dropout,
        target_modules=lc.target_modules, task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    log.info("LoRA trainable params: %s / %s (%.2f%%)", f"{trainable:,}", f"{total:,}", 100 * trainable / total)

    run_dir = cfg.run_dir
    has_val = len(val_rows) > 0
    # transformers 5 dropped `warmup_ratio`; compute integer warmup steps (works on 4.x too).
    steps_per_epoch = math.ceil(len(train_rows) / (tc.batch_size * tc.grad_accum))
    total_steps = tc.max_steps if tc.max_steps > 0 else math.ceil(steps_per_epoch * tc.epochs)
    warmup_steps = int(total_steps * tc.warmup_ratio)
    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=tc.epochs,
        max_steps=tc.max_steps,
        per_device_train_batch_size=tc.batch_size,
        per_device_eval_batch_size=tc.batch_size,
        gradient_accumulation_steps=tc.grad_accum,
        learning_rate=tc.learning_rate,
        lr_scheduler_type=tc.lr_scheduler,
        warmup_steps=warmup_steps,
        weight_decay=tc.weight_decay,
        logging_steps=tc.logging_steps,
        eval_strategy="steps" if has_val else "no",
        eval_steps=tc.eval_steps if has_val else None,
        save_strategy="steps",
        save_steps=tc.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        greater_is_better=False if has_val else None,
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        gradient_checkpointing=tc.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if tc.gradient_checkpointing else None,
        use_cpu=device == "cpu",
        report_to="none",
        seed=cfg.seed,
        remove_unused_columns=False,
    )
    callbacks = []
    if has_val and tc.early_stopping_patience:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=tc.early_stopping_patience))

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(val_rows) if has_val else None,
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=callbacks,
    )
    result = trainer.train()

    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {"train_loss": result.training_loss, "steps": result.global_step,
               "device": device, "precision": precision}
    if has_val:
        ev = trainer.evaluate()
        metrics["eval_loss"] = ev["eval_loss"]
        metrics["eval_perplexity"] = math.exp(min(ev["eval_loss"], 50))
    write_json(adapter_dir / "train_metrics.json", metrics)
    write_json(run_dir / "train_log_history.json", trainer.state.log_history)
    log.info("Training done: %s", metrics)

    del trainer, model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"adapter_dir": str(adapter_dir), "metrics": metrics}
