"""Stage 1: dataset preparation.

Loads raw data (local JSONL/JSON/CSV or a Hugging Face dataset), normalizes every record to the
chat "messages" format, cleans and de-duplicates it, and writes train/val/test splits.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .config import PipelineConfig
from .utils import log, read_jsonl, write_json, write_jsonl

VALID_ROLES = {"system", "user", "assistant"}
ROLE_ALIASES = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}


# ---------------------------------------------------------------- loading
def load_raw(source: str, hf_split: str = "train") -> list[dict]:
    if source.startswith("hf:"):
        from datasets import load_dataset  # lazy: only needed for hub datasets

        name = source[3:]
        log.info("Loading Hugging Face dataset %s [%s]", name, hf_split)
        return [dict(r) for r in load_dataset(name, split=hf_split)]

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return list(read_jsonl(path))
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):  # {"data": [...]} style
            data = next((v for v in data.values() if isinstance(v, list)), [])
        return list(data)
    if suffix == ".csv":
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    raise ValueError(f"Unsupported dataset file type: {suffix}")


# ---------------------------------------------------------------- normalizing
def detect_format(record: dict) -> str:
    if "messages" in record or "conversations" in record:
        return "messages"
    if "instruction" in record and ("output" in record or "response" in record):
        return "alpaca"
    if "prompt" in record and ("completion" in record or "response" in record):
        return "prompt_completion"
    raise ValueError(f"Cannot detect dataset format from keys: {sorted(record)}")


def _clean(text) -> str:
    return "" if text is None else str(text).replace("\r\n", "\n").strip()


def normalize(record: dict, fmt: str, system_prompt: str | None) -> list[dict] | None:
    """Return a list of {role, content} messages, or None if the record is unusable."""
    if fmt == "auto":
        fmt = detect_format(record)

    if fmt == "messages":
        raw = record.get("messages") or record.get("conversations") or []
        msgs = []
        for m in raw:
            role = m.get("role", m.get("from", ""))
            role = ROLE_ALIASES.get(str(role).lower(), str(role).lower())
            content = _clean(m.get("content", m.get("value")))
            if role not in VALID_ROLES:
                return None
            msgs.append({"role": role, "content": content})
    elif fmt == "alpaca":
        instruction = _clean(record.get("instruction"))
        extra = _clean(record.get("input"))
        user = f"{instruction}\n\n{extra}" if extra else instruction
        msgs = [{"role": "user", "content": user},
                {"role": "assistant", "content": _clean(record.get("output", record.get("response")))}]
    elif fmt == "prompt_completion":
        msgs = [{"role": "user", "content": _clean(record.get("prompt"))},
                {"role": "assistant", "content": _clean(record.get("completion", record.get("response")))}]
    else:
        raise ValueError(f"Unknown data format: {fmt}")

    if system_prompt and not any(m["role"] == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": system_prompt})
    return msgs


def validate(msgs: list[dict] | None, min_chars: int) -> str | None:
    """Return a rejection reason, or None if the conversation is valid."""
    if not msgs:
        return "empty"
    convo = [m for m in msgs if m["role"] != "system"]
    if not convo or convo[0]["role"] != "user":
        return "must_start_with_user"
    if convo[-1]["role"] != "assistant":
        return "must_end_with_assistant"
    for a, b in zip(convo, convo[1:]):
        if a["role"] == b["role"]:
            return "roles_not_alternating"
    if any(len(m["content"]) < min_chars for m in convo):
        return "too_short"
    return None


def fingerprint(msgs: list[dict]) -> str:
    key = "\x1f".join(f"{m['role']}:{' '.join(m['content'].lower().split())}" for m in msgs if m["role"] != "system")
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def split(rows: list, val_ratio: float, test_ratio: float, seed: int) -> tuple[list, list, list]:
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    n = len(rows)
    n_test = int(round(n * test_ratio))
    n_val = int(round(n * val_ratio))
    if n >= 3:  # keep at least one training example
        n_test = min(n_test, n - 1)
        n_val = min(n_val, n - 1 - n_test)
    test, val, train = rows[:n_test], rows[n_test:n_test + n_val], rows[n_test + n_val:]
    return train, val, test


# ---------------------------------------------------------------- stage entry point
def prepare(cfg: PipelineConfig) -> dict:
    dc = cfg.data
    raw = load_raw(dc.source, dc.hf_split)
    log.info("Loaded %d raw records from %s", len(raw), dc.source)

    rejected: Counter = Counter()
    seen: set[str] = set()
    clean: list[dict] = []
    for rec in raw:
        try:
            msgs = normalize(rec, dc.format, dc.system_prompt)
        except ValueError:
            rejected["unrecognized_format"] += 1
            continue
        reason = validate(msgs, dc.min_chars)
        if reason:
            rejected[reason] += 1
            continue
        if dc.dedupe:
            fp = fingerprint(msgs)
            if fp in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(fp)
        clean.append({"messages": msgs})

    if not clean:
        raise RuntimeError(f"No usable examples after cleaning. Rejections: {dict(rejected)}")

    train, val, test = split(clean, dc.val_ratio, dc.test_ratio, cfg.seed)
    if dc.max_test_samples is not None:
        test = test[: dc.max_test_samples]

    out = cfg.run_dir / "data"
    paths = {name: str(out / f"{name}.jsonl") for name in ("train", "val", "test")}
    for name, rows in (("train", train), ("val", val), ("test", test)):
        write_jsonl(paths[name], rows)

    stats = {
        "raw": len(raw),
        "kept": len(clean),
        "rejected": dict(rejected),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "avg_assistant_chars": round(
            sum(len(m["content"]) for r in clean for m in r["messages"] if m["role"] == "assistant") / len(clean), 1
        ),
    }
    write_json(out / "stats.json", stats)
    log.info("Dataset ready: %s", stats)
    return {**paths, "stats": stats}
