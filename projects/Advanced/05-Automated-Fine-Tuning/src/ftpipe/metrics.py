"""Text-matching metrics for generation evaluation (dependency-free)."""
from __future__ import annotations

import re
import string
from collections import Counter

_PUNCT = re.compile(f"[{re.escape(string.punctuation.replace('.', '').replace('-', ''))}]")


def normalize_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)  # strip reasoning blocks
    text = _PUNCT.sub(" ", text.lower())
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)  # drop periods that aren't decimal points
    return " ".join(text.split())


def exact_match(pred: str, ref: str) -> float:
    return float(normalize_text(pred) == normalize_text(ref))


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize_text(pred).split(), normalize_text(ref).split()
    if not p and not r:
        return 1.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = normalize_text(pred).split(), normalize_text(ref).split()
    if not p or not r:
        return float(p == r)
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


METRICS = {"exact_match": exact_match, "token_f1": token_f1, "rouge_l": rouge_l}


def score_all(pred: str, ref: str) -> dict[str, float]:
    return {name: fn(pred, ref) for name, fn in METRICS.items()}
