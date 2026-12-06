"""The agent loop: ask the local Lemonade model, run the tools it picks, repeat."""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Callable

from .tools import TOOL_SPECS, Toolbox

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
FENCE_RE = re.compile(r"```(?:json|tool)?\s*\n?(.*?)```", re.S)
TEXT_CALL = "__text__"  # marks a tool call parsed from plain text rather than native tool_calls

SYSTEM_PROMPT = """You are an expert data engineering agent working on a local {engine} engine.
SQL dialect: {dialect}.

You help with: exploring and profiling datasets, writing and optimizing SQL, building
PySpark / SQL ETL pipelines, data-quality checks, schema design and query-plan review.

How to work:
- Never guess schemas. Call list_tables / describe_table (or get_metadata) before writing SQL.
- Translate the user's request faithfully into SQL, including every filter they mention.
- For data-quality questions use check_data_quality with explicit rules (not_null, unique,
  accepted_values, range, references) on the relevant columns.
- For ETL requests use run_etl: ordered SELECT steps, e.g. staging -> cleaned -> aggregate.
- Use run_sql to verify every query you propose; keep result sets small (LIMIT / aggregates).
- If a tool returns ERROR, read it, fix the query or code, and try again.
- For pipelines, write a runnable script with write_file (e.g. pipelines/<name>.py) that
  reads inputs, transforms, validates and writes outputs; prefer DataFrame API + Spark SQL.
- For performance questions, use explain_sql and point at joins, shuffles, scans, skew.
- Finish with a short, direct answer: the result, the final SQL/code, and any caveats.
"""

TEXT_TOOL_PROMPT = """
You call tools by replying with ONLY a fenced JSON block, one call per reply:
```json
{{"tool": "<name>", "arguments": {{...}}}}
```
The tool result comes back in the next message. When done, reply with plain text (no JSON block).
Available tools:
{tools}
"""

Approver = Callable[[str, dict, str], bool]
EventSink = Callable[[str, Any], None]


class Agent:
    def __init__(self, llm, toolbox: Toolbox, *, tool_mode: str = "native", max_steps: int = 12,
                 approve: Approver | None = None, auto_approve: bool = False,
                 on_event: EventSink | None = None, history_limit: int = 40):
        self.llm = llm
        self.toolbox = toolbox
        self.tool_mode = tool_mode
        self.max_steps = max_steps
        self.approve = approve
        self.auto_approve = auto_approve
        self.on_event = on_event or (lambda kind, payload: None)
        self.history_limit = history_limit
        self.reset()

    def reset(self) -> None:
        engine = self.toolbox.engine
        system = SYSTEM_PROMPT.format(engine=engine.name, dialect=engine.dialect)
        if self.tool_mode == "text":
            lines = [f"- {t['function']['name']}({', '.join(t['function']['parameters']['properties'])}): "
                     f"{t['function']['description']}" for t in TOOL_SPECS]
            system += TEXT_TOOL_PROMPT.format(tools="\n".join(lines))
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]

    # ------------------------------------------------------------------
    def run(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        for _ in range(self.max_steps):
            self._trim()
            calls, text = self._ask()
            if not calls:
                self.messages.append({"role": "assistant", "content": text})
                return text
            for call_id, name, args in calls:
                result = self._execute(name, args)
                if call_id != TEXT_CALL:
                    self.messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
                else:
                    self.messages.append({"role": "user", "content": f"Tool result for {name}:\n{result}"})
        return "Stopped: reached the step limit. Ask me to continue, or narrow the request."

    # ------------------------------------------------------------------
    def _ask(self) -> tuple[list[tuple[str, str, dict]], str]:
        tools = TOOL_SPECS if self.tool_mode == "native" else None
        msg = self.llm.chat(self.messages, tools=tools)
        raw = msg.content or ""
        text = THINK_RE.sub("", raw).strip()

        if self.tool_mode == "native" and getattr(msg, "tool_calls", None):
            calls, wire = [], []
            for tc in msg.tool_calls:
                call_id = tc.id or f"call_{uuid.uuid4().hex[:8]}"
                calls.append((call_id, tc.function.name, _parse_args(tc.function.arguments)))
                wire.append({"id": call_id, "type": "function",
                             "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}})
            if text:
                self.on_event("thought", text)
            self.messages.append({"role": "assistant", "content": text, "tool_calls": wire})
            return calls, text

        # Text-mode calls, and a fallback for models that print JSON instead of calling tools.
        parsed = _parse_text_call(text)
        if parsed:
            self.messages.append({"role": "assistant", "content": text})
            name, args = parsed
            return [(TEXT_CALL, name, args)], text
        return [], text

    def _execute(self, name: str, args: dict) -> str:
        self.on_event("tool_call", (name, args))
        reason = self.toolbox.approval_reason(name, args)
        if reason and not self.auto_approve:
            if self.approve is None or not self.approve(name, args, reason):
                result = "DENIED by user. Do not retry this call; suggest an alternative or explain."
                self.on_event("tool_result", (name, result))
                return result
        result = self.toolbox.call(name, args)
        self.on_event("tool_result", (name, result))
        return result

    def _trim(self) -> None:
        if len(self.messages) <= self.history_limit:
            return
        rest = self.messages[-(self.history_limit - 1):]
        # Don't start on a tool result whose assistant call was trimmed away.
        while rest and (rest[0]["role"] == "tool" or rest[0].get("tool_calls")):
            rest.pop(0)
        self.messages = [self.messages[0]] + rest


def _parse_args(raw: str | dict | None) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


def _parse_text_call(text: str) -> tuple[str, dict] | None:
    candidates = FENCE_RE.findall(text) or [text]
    for chunk in candidates:
        try:
            obj = json.loads(chunk.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            return obj["tool"], obj.get("arguments") or {}
    return None
