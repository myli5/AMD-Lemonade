"""Thin client for Lemonade Server's OpenAI-compatible API."""
from __future__ import annotations

from typing import Any

from .config import Settings


class LemonadeClient:
    def __init__(self, settings: Settings):
        from openai import OpenAI

        self.settings = settings
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=600)

    def list_models(self) -> list[str]:
        return [m.id for m in self.client.models.list().data]

    def chat(self, messages: list[dict[str, Any]], tools: list[dict] | None = None):
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message
