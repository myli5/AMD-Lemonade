"""Runtime configuration, read from environment variables.

Every setting has a sensible default for a single-machine setup:
Lemonade Server on :8000, the assistant API on :8765.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # Lemonade Server (OpenAI-compatible)
    lemonade_base_url: str = field(default_factory=lambda: _env("LEMONADE_BASE_URL", "http://localhost:8000/api/v1"))
    lemonade_api_key: str = field(default_factory=lambda: _env("LEMONADE_API_KEY", "lemonade"))
    model: str = field(default_factory=lambda: _env("ASSISTANT_MODEL", "Qwen3-Coder-30B-A3B-Instruct-GGUF"))
    temperature: float = field(default_factory=lambda: float(_env("ASSISTANT_TEMPERATURE", "0.2")))
    max_tokens: int = field(default_factory=lambda: int(_env("ASSISTANT_MAX_TOKENS", "2048")))
    request_timeout: float = field(default_factory=lambda: float(_env("ASSISTANT_LLM_TIMEOUT", "180")))

    # "lemonade" = always use Lemonade, "mock" = canned offline responses,
    # "auto" = use Lemonade when reachable, otherwise fall back to mock.
    backend: str = field(default_factory=lambda: _env("ASSISTANT_BACKEND", "auto").lower())

    # Assistant API (FastAPI)
    api_host: str = field(default_factory=lambda: _env("ASSISTANT_API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: int(_env("ASSISTANT_API_PORT", "8765")))
    api_url: str = field(default_factory=lambda: _env("ASSISTANT_API_URL", ""))

    # Prompt budget (characters, roughly 4 chars per token)
    max_context_chars: int = field(default_factory=lambda: int(_env("ASSISTANT_MAX_CONTEXT_CHARS", "12000")))
    max_history_cells: int = field(default_factory=lambda: int(_env("ASSISTANT_MAX_HISTORY_CELLS", "6")))

    @property
    def resolved_api_url(self) -> str:
        return self.api_url or f"http://{self.api_host}:{self.api_port}"


def get_settings() -> Settings:
    """Settings are re-read on every call so notebooks can tweak os.environ at runtime."""
    return Settings()
