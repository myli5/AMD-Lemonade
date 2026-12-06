"""Client for Lemonade Server's OpenAI-compatible chat API (any OpenAI-compatible
endpoint works). Handles native tool calls, text-embedded <tool_call> fallbacks,
reasoning traces, and schema-constrained JSON output."""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import requests

DEFAULT_BASE_URL = "http://localhost:13305/api/v1"
DEFAULT_MODEL = "Qwen3-4B-GGUF"

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    finish_reason: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation history."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    # Never echo malformed JSON back: llama-server re-parses history and would 500.
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments) if tc.parse_error
                                 else (tc.raw_arguments or json.dumps(tc.arguments))},
                }
                for tc in self.tool_calls
            ]
        return msg


def _parse_args(raw: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw, dict):
        return raw, None
    if raw in (None, ""):
        return {}, None
    try:
        val = json.loads(raw)
        if isinstance(val, dict):
            return val, None
        return {}, f"arguments must be a JSON object, got {type(val).__name__}"
    except json.JSONDecodeError as e:
        return {}, f"arguments are not valid JSON: {e}"


def extract_json(text: str) -> Any:
    """Best-effort: parse the first JSON object/array found in text."""
    text = _THINK_RE.sub("", text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                val, _ = dec.raw_decode(text[i:])
                return val
            except json.JSONDecodeError:
                continue
    raise LLMError(f"no JSON found in model output: {text[:300]!r}")


class LLM:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.3,
        max_tokens: int = 6144,
        timeout: float = 900,
        retries: int = 2,
        api_key: str = "lemonade",
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}

    # Qwen3-family models accept a "/no_think" switch; used for short structured calls.
    @property
    def supports_no_think(self) -> bool:
        return "qwen3" in self.model.lower()

    def list_models(self) -> list[str]:
        r = self.session.get(f"{self.base_url}/models", timeout=30)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        think: bool = True,
    ) -> LLMReply:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if not think:
            # Honoured by llama.cpp-based servers for templates with a thinking switch (Qwen3 etc.).
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if tools:
            body["tools"] = tools
        if json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema},
            }

        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                r = self.session.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
                if r.status_code >= 400:
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                break
            except (requests.RequestException, LLMError, ValueError) as e:
                last_err = e
                if attempt < self.retries:
                    time.sleep(2 * (attempt + 1))
        else:
            raise LLMError(f"chat request failed after {self.retries + 1} attempts: {last_err}")

        secs = time.time() - t0
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        m = re.search(r"<think>(.*?)</think>", content, re.S)
        if m:
            reasoning = reasoning or m.group(1).strip()
            content = _THINK_RE.sub("", content)
        content = content.strip()

        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            args, err = _parse_args(raw)
            calls.append(ToolCall(
                id=tc.get("id") or uuid.uuid4().hex[:12],
                name=fn.get("name", ""),
                arguments=args,
                raw_arguments=raw if isinstance(raw, str) else json.dumps(raw or {}),
                parse_error=err,
            ))
        # Fallback: some templates leave tool calls as text in the content.
        if not calls and tools and "<tool_call>" in content:
            for blob in _TOOL_CALL_RE.findall(content):
                try:
                    obj = json.loads(blob)
                except json.JSONDecodeError:
                    continue
                args, err = _parse_args(obj.get("arguments", {}))
                calls.append(ToolCall(uuid.uuid4().hex[:12], obj.get("name", ""), args,
                                      json.dumps(args), err))
            content = _TOOL_CALL_RE.sub("", content).strip()

        usage = data.get("usage") or {}
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.stats["completion_tokens"] += usage.get("completion_tokens", 0)
        self.stats["seconds"] += secs
        return LLMReply(content, calls, reasoning, choice.get("finish_reason", ""), usage, secs)

    def json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_tokens: int = 4096,
        attempts: int = 3,
    ) -> Any:
        """Ask for a JSON object matching schema (grammar-constrained when the server
        supports it, with a parse-and-retry fallback)."""
        if self.supports_no_think:
            user = user + "\n/no_think"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        err: Exception | None = None
        for i in range(attempts):
            use_schema = schema if i < attempts - 1 else None  # last try: unconstrained
            reply = self.chat(messages, json_schema=use_schema, max_tokens=max_tokens, temperature=0.2)
            try:
                return extract_json(reply.content)
            except LLMError as e:
                err = e
        raise LLMError(f"could not get valid JSON: {err}")
