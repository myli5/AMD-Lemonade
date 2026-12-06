"""Thin client for Lemonade Server's OpenAI-compatible API."""
import json
import math
import urllib.request
from typing import Iterator

from openai import APIStatusError, OpenAI

from .config import settings

_client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)


def list_models() -> list[str]:
    return [m.id for m in _client.models.list().data]


def _too_large(e: Exception) -> bool:
    return isinstance(e, APIStatusError) and "too large" in str(e).lower()


def _embed_raw(texts: list[str]) -> list[list[float]]:
    resp = _client.embeddings.create(model=settings.embed_model, input=texts)
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


def _embed_one(text: str, depth: int = 0) -> list[float]:
    """Embed one text; if it exceeds the server's token batch, split it and average the part vectors."""
    try:
        return _embed_raw([text])[0]
    except Exception as e:
        if not _too_large(e) or depth > 6 or len(text) < 50:
            raise
    mid = len(text) // 2
    cut = text.rfind(" ", 0, mid + 100)
    cut = cut if cut > mid // 2 else mid
    parts = [text[:cut], text[cut:]]
    vecs = [_embed_one(p, depth + 1) for p in parts]
    weights = [len(p) for p in parts]
    avg = [sum(w * v[i] for w, v in zip(weights, vecs)) / sum(weights) for i in range(len(vecs[0]))]
    norm = math.sqrt(sum(x * x for x in avg)) or 1.0
    return [x / norm for x in avg]


def embed(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            out.extend(_embed_raw(batch))
        except Exception as e:
            if not _too_large(e):
                raise
            out.extend(_embed_one(t) for t in batch)  # isolate and split the oversized input(s)
    return out


def rerank(query: str, documents: list[str]) -> list[float]:
    """Return a relevance score per document via Lemonade's /reranking endpoint."""
    body = json.dumps({"model": settings.rerank_model, "query": query, "documents": documents}).encode()
    req = urllib.request.Request(
        settings.base_url.rstrip("/") + "/reranking",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {settings.api_key}"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        results = json.load(r)["results"]
    scores = [0.0] * len(documents)
    for item in results:
        scores[item["index"]] = float(item["relevance_score"])
    return scores


def chat_stream(messages: list[dict], temperature: float = 0.2) -> Iterator[str]:
    stream = _client.chat.completions.create(
        model=settings.chat_model, messages=messages, temperature=temperature, stream=True
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
