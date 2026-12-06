"""Task-complexity scoring.

The heuristic scorer turns a chat request into a score in [0, 1] from cheap textual signals
(length, code, math, reasoning vocabulary, multi-step structure, conversation depth). The score
is mapped onto the configured tiers. Optionally, a small local model is asked to grade requests
whose heuristic score is close to a tier boundary.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .config import Settings

log = logging.getLogger("router.classifier")

# ---------------------------------------------------------------------------- signals

REASONING_TERMS = re.compile(
    r"\b(why|prove|proof|derive|reason(ing)?|analy[sz]e|analysis|compare|contrast|trade-?offs?|"
    r"evaluate|critique|justify|optimi[sz]e|architect(ure)?|design|strategy|plan|debug|"
    r"refactor|root cause|step[- ]by[- ]step|implications?|pros and cons|in depth|thorough(ly)?)\b",
    re.I,
)
# Terms that on their own signal multi-step work; they weigh more than ordinary reasoning words.
STRONG_REASONING = re.compile(
    r"^(prove|proof|derive|debug|root cause|step[- ]by[- ]step|trade-?offs?|optimi[sz]e|architect(ure)?)$", re.I)
CODE_TERMS = re.compile(
    r"(```|\bdef \w+\(|\bclass \w+|\bfunction\s*\w*\(|=>|\bimport \w+|#include|\bSELECT\b.+\bFROM\b|"
    r"\b(stack ?trace|traceback|exception|segfault|compile|regex|algorithm|complexity|O\(n)\b|"
    r"\b(python|javascript|typescript|java|c\+\+|c#|rust|golang|sql|bash|powershell|html|css|"
    r"function|script|api|endpoint|linked list|binary tree|hash ?map|recursion|unit tests?)\b)",
    re.I | re.S,
)
# Requests to produce or explain something: more than a lookup, usually not deep reasoning.
TASK_VERBS = re.compile(
    r"\b(write|implement|create|build|generate|draft|compose|explain|summari[sz]e|describe|"
    r"convert|rewrite|outline|review)\b",
    re.I,
)
MATH_TERMS = re.compile(
    r"(\b(integral|derivative|equation|theorem|matrix|eigen\w*|probability|lemma|polynomial|"
    r"calculate|solve for|square root|irrational|prime numbers?|factorial|logarithm|induction|modulo)\b|[=<>]\s*\d|\d\s*[\^*/]\s*\d|\\frac|\\sum|∑|∫|√)",
    re.I,
)
SIMPLE_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|thanks?|thank you|good (morning|evening|night)|ok(ay)?|yes|no|"
    r"what time|what('s| is) the (capital|date|weather)|translate|define|spell|who (is|was))\b",
    re.I,
)
STEP_MARKERS = re.compile(r"(^\s*(\d+[.)]|[-*•])\s+|\b(first|then|next|finally|also|additionally)\b)", re.I | re.M)


@dataclass
class Classification:
    tier: str
    score: float
    method: str  # heuristic | llm | override
    reasons: list[str] = field(default_factory=list)
    heuristic_score: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "score": round(self.score, 3),
            "method": self.method,
            "heuristic_score": None if self.heuristic_score is None else round(self.heuristic_score, 3),
            "reasons": self.reasons,
        }


def _content_text(content: Any) -> str:
    """OpenAI message content may be a string or a list of typed parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def heuristic_score(messages: list[dict[str, Any]]) -> tuple[float, list[str]]:
    user_msgs = [_content_text(m.get("content")) for m in messages if m.get("role") == "user"]
    last = user_msgs[-1] if user_msgs else ""
    context = "\n".join(_content_text(m.get("content")) for m in messages)
    reasons: list[str] = []
    score = 0.0

    # Length of the request itself (≈ tokens = chars / 4).
    last_tokens = len(last) / 4
    if last_tokens > 400:
        score += 0.30; reasons.append(f"long prompt (~{int(last_tokens)} tokens)")
    elif last_tokens > 120:
        score += 0.18; reasons.append(f"medium-length prompt (~{int(last_tokens)} tokens)")
    elif last_tokens > 30:
        score += 0.08

    # Total context the model must hold.
    ctx_tokens = len(context) / 4
    if ctx_tokens > 3000:
        score += 0.15; reasons.append(f"large context (~{int(ctx_tokens)} tokens)")

    reasoning_hits = {m.group(0).lower() for m in REASONING_TERMS.finditer(last)}
    if reasoning_hits:
        weight = sum(0.18 if STRONG_REASONING.match(h) else 0.12 for h in reasoning_hits)
        score += min(0.60, weight)
        reasons.append("reasoning terms: " + ", ".join(sorted(reasoning_hits)[:5]))

    if task := TASK_VERBS.search(last):
        score += 0.25; reasons.append(f"generation/explanation task ('{task.group(0).lower()}')")

    if CODE_TERMS.search(last):
        score += 0.20; reasons.append("code / technical content")

    if MATH_TERMS.search(last):
        score += 0.18; reasons.append("math content")
        if reasoning_hits:
            score += 0.10; reasons.append("mathematical reasoning")

    steps = len(STEP_MARKERS.findall(last))
    if steps >= 3:
        score += min(0.20, 0.05 * steps); reasons.append(f"multi-step instructions ({steps} markers)")

    questions = last.count("?")
    if questions >= 3:
        score += 0.08; reasons.append(f"{questions} questions in one prompt")

    turns = len(user_msgs)
    if turns >= 6:
        score += 0.08; reasons.append(f"deep conversation ({turns} user turns)")

    if SIMPLE_PATTERNS.search(last) and last_tokens < 30:
        score -= 0.20; reasons.append("simple conversational / lookup pattern")

    if not reasons:
        reasons.append("short, plain request")
    return max(0.0, min(1.0, score)), reasons


def score_to_tier(score: float, settings: Settings) -> str:
    for name, tier in settings.tiers.items():
        if score <= tier.max_score:
            return name
    return settings.tier_names[-1]


def _near_boundary(score: float, settings: Settings) -> int | None:
    """Index i of the boundary between tier i and tier i+1 that the score is close to, if any."""
    margin = settings.classifier.ambiguity_margin
    bounds = [t.max_score for t in list(settings.tiers.values())[:-1]]
    close = [(abs(score - b), i) for i, b in enumerate(bounds) if abs(score - b) <= margin]
    return min(close)[1] if close else None


LLM_GRADER_PROMPT = (
    "You are a request router. Classify how much capability is needed to answer the user's request.\n"
    "Tiers:\n{tiers}\n"
    "Reply with exactly one word: the tier name. No explanation.\n\nRequest:\n\"\"\"\n{request}\n\"\"\""
)

LLMGrader = Callable[[str], Awaitable[str]]


async def classify(
    messages: list[dict[str, Any]],
    settings: Settings,
    llm_grader: LLMGrader | None = None,
) -> Classification:
    h_score, reasons = heuristic_score(messages)
    tier = score_to_tier(h_score, settings)
    result = Classification(tier=tier, score=h_score, method="heuristic", reasons=reasons, heuristic_score=h_score)

    mode = settings.classifier.mode
    boundary = _near_boundary(h_score, settings) if mode == "hybrid" else None
    wants_llm = mode == "llm" or boundary is not None
    if not (wants_llm and llm_grader):
        return result

    last = next((_content_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), "")
    tiers_desc = "\n".join(f"- {n}: {t.description}" for n, t in settings.tiers.items())
    prompt = LLM_GRADER_PROMPT.format(tiers=tiers_desc, request=last[:4000])
    try:
        answer = (await llm_grader(prompt)).strip().lower()
    except Exception as exc:  # grader is best-effort; heuristic result stands
        detail = getattr(exc, "body", None) or str(exc)
        log.warning("llm grader failed: %s: %s", type(exc).__name__, detail[:300])
        result.reasons.append(f"llm grader unavailable ({type(exc).__name__}: {str(exc)[:60]}); kept heuristic")
        return result

    # Small models often think aloud (e.g. <think> blocks); take the last tier name mentioned.
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    found = [m.group(0) for m in re.finditer("|".join(map(re.escape, settings.tier_names)), answer)]
    if not found:
        result.reasons.append(f"llm grader gave unusable answer {answer[:40]!r}; kept heuristic")
        return result

    llm_tier = found[-1]
    idx = settings.tier_names.index(llm_tier)
    note = f"llm grader chose '{llm_tier}'"
    if boundary is not None and idx not in (boundary, boundary + 1):
        # Hybrid mode only asks the grader to settle a boundary; it may not jump past it.
        idx = boundary if idx < boundary else boundary + 1
        llm_tier = settings.tier_names[idx]
        note += f", limited to '{llm_tier}' (hybrid decides between adjacent tiers)"
    lower = 0.0 if idx == 0 else list(settings.tiers.values())[idx - 1].max_score
    upper = settings.tiers[llm_tier].max_score
    return Classification(
        tier=llm_tier,
        score=(lower + upper) / 2,
        method="llm",
        reasons=reasons + [note],
        heuristic_score=h_score,
    )
