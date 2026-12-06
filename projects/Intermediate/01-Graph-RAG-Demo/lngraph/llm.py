"""Thin client for Lemonade Server's OpenAI-compatible API (chat, embeddings, rerank)."""
from __future__ import annotations

import json
import logging
import re
from typing import Iterator

import httpx
from openai import OpenAI

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


class Lemonade:
    def __init__(self, s: Settings = default_settings):
        self.s = s
        self.client = OpenAI(base_url=s.lemonade_base_url, api_key=s.lemonade_api_key, timeout=s.request_timeout,
                             max_retries=1)
        self.http = httpx.Client(timeout=s.request_timeout)

    # ---------- health ----------
    def models(self) -> list[str]:
        return [m.id for m in self.client.models.list().data]

    # ---------- chat ----------
    def chat(self, messages: list[dict], *, temperature: float = 0.1, max_tokens: int = 1024, json_mode: bool = False,
             schema: dict | None = None) -> str:
        kwargs = {}
        if schema:  # llama.cpp turns this into a grammar: output is guaranteed to match the schema
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(
            model=self.s.chat_model, messages=messages, temperature=temperature, max_tokens=max_tokens, **kwargs
        )
        return strip_think(resp.choices[0].message.content or "")

    def chat_stream(self, messages: list[dict], *, temperature: float = 0.2, max_tokens: int = 1024) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.s.chat_model, messages=messages, temperature=temperature, max_tokens=max_tokens, stream=True
        )
        in_think = False
        for event in stream:
            if not event.choices:
                continue
            delta = event.choices[0].delta.content or ""
            # hide <think>...</think> blocks emitted by reasoning models
            if "<think>" in delta:
                in_think = True
                delta = delta.split("<think>")[0]
            if in_think:
                if "</think>" in delta:
                    in_think = False
                    delta = delta.split("</think>", 1)[1]
                else:
                    continue
            if delta:
                yield delta

    def chat_json(self, messages: list[dict], *, schema: dict | None = None, max_tokens: int = 2048,
                  temperature: float = 0.1) -> dict:
        """Structured output: JSON-schema grammar if given, else JSON mode; lenient parsing as a last resort."""
        try:
            text = self.chat(messages, schema=schema, json_mode=True, max_tokens=max_tokens, temperature=temperature)
        except Exception as e:  # server/model without structured-output support
            log.warning("structured output failed (%s); retrying unconstrained", e)
            text = self.chat(messages, max_tokens=max_tokens, temperature=temperature)
        return parse_json(text)

    # ---------- embeddings ----------
    def embed(self, texts: list[str], *, kind: str = "document", batch: int = 32) -> list[list[float]]:
        prefix = self.s.embed_doc_prefix if kind == "document" else self.s.embed_query_prefix
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            part = [prefix + (t or " ")[:6000] for t in texts[i : i + batch]]
            resp = self.client.embeddings.create(model=self.s.embed_model, input=part)
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return out

    def embed_one(self, text: str, *, kind: str = "query") -> list[float]:
        return self.embed([text], kind=kind)[0]

    # ---------- rerank ----------
    def rerank(self, query: str, documents: list[str], top_n: int | None = None) -> list[tuple[int, float]]:
        """Returns [(index, score)] best first. Falls back to original order if reranking is unavailable."""
        if not documents:
            return []
        try:
            r = self.http.post(
                f"{self.s.lemonade_base_url}/rerank",
                json={"model": self.s.rerank_model, "query": query, "documents": [d[:4000] for d in documents]},
                headers={"Authorization": f"Bearer {self.s.lemonade_api_key}"},
            )
            r.raise_for_status()
            ranked = sorted(((x["index"], float(x["relevance_score"])) for x in r.json()["results"]), key=lambda t: -t[1])
        except Exception as e:
            log.warning("rerank unavailable (%s); keeping retrieval order", e)
            ranked = [(i, 1.0 - i / len(documents)) for i in range(len(documents))]
        return ranked[:top_n] if top_n else ranked


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_json(text: str) -> dict:
    """Lenient JSON parsing for small local models (code fences, trailing prose, trailing commas)."""
    text = strip_think(text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidate = re.sub(r",\s*([}\]])", r"\1", text[start : end + 1])
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    # Truncated output (hit max_tokens): salvage every complete flat object and group by shape.
    salvaged: dict[str, list] = {}
    for m in re.finditer(r"\{[^{}\[\]]*\}", text):
        try:
            obj = json.loads(m.group())
        except json.JSONDecodeError:
            continue
        kind = "relations" if {"source", "target"} <= obj.keys() else "entities" if "name" in obj else None
        if kind:
            salvaged.setdefault(kind, []).append(obj)
    if salvaged:
        log.info("salvaged %s from truncated JSON", {k: len(v) for k, v in salvaged.items()})
        return salvaged
    log.warning("could not parse JSON from model output: %.200s", text)
    return {}
