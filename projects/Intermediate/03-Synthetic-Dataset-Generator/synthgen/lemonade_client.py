"""Minimal stdlib client for Lemonade Server's OpenAI-compatible API."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class LemonadeError(RuntimeError):
    pass


class LemonadeClient:
    def __init__(self, base_url: str = "http://localhost:13305/api/v1",
                 timeout: int = 600, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries

    # ------------------------------------------------------------------ HTTP
    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        last_err: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(
                f"{self.base_url}{path}", data=data, method=method,
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise LemonadeError(f"{method} {path} failed after {self.retries} tries: {last_err}")

    # ------------------------------------------------------------ endpoints
    def models(self) -> list[dict]:
        return self._request("GET", "/models").get("data", [])

    def health(self) -> bool:
        try:
            self.models()
            return True
        except LemonadeError:
            return False

    def load(self, model: str) -> None:
        self._request("POST", "/load", {"model_name": model})

    def chat(self, model: str, messages: list[dict], *, temperature: float = 0.7,
             max_tokens: int = 1024, json_mode: bool = False, top_p: float = 0.95) -> str:
        payload = {"model": model, "messages": messages, "temperature": temperature,
                   "top_p": top_p, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        out = self._request("POST", "/chat/completions", payload)
        try:
            content = out["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError) as e:
            raise LemonadeError(f"Unexpected response: {out}") from e
        return _THINK_RE.sub("", content).strip()

    def chat_json(self, model: str, messages: list[dict], **kw) -> dict | list:
        """Chat and parse a JSON reply, retrying with a nudge if parsing fails."""
        msgs = list(messages)
        for _ in range(3):
            text = self.chat(model, msgs, json_mode=True, **kw)
            parsed = parse_json(text)
            if parsed is not None:
                return parsed
            msgs = msgs + [{"role": "assistant", "content": text},
                           {"role": "user", "content": "That was not valid JSON. Reply with valid JSON only."}]
        raise LemonadeError(f"Model did not return valid JSON: {text[:300]}")

    def embed(self, model: str, texts: list[str], batch: int = 32) -> list[list[float]]:
        vecs: list[list[float]] = []
        for i in range(0, len(texts), batch):
            out = self._request("POST", "/embeddings", {"model": model, "input": texts[i:i + batch]})
            vecs.extend(d["embedding"] for d in sorted(out["data"], key=lambda d: d["index"]))
        return vecs


def parse_json(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                return None
    return None
