"""Runtime settings, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _bool(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def spark_available() -> bool:
    try:
        import pyspark  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("JAVA_HOME") or shutil.which("java"))


@dataclass
class Settings:
    base_url: str
    api_key: str
    model: str
    engine: str          # "spark" | "duckdb" | "postgres" | "auto"
    tool_mode: str       # "native" (OpenAI tool calls) | "text" (JSON in the reply)
    workspace: Path
    max_steps: int
    temperature: float
    auto_approve: bool
    spark_master: str
    duckdb_path: str
    postgres_dsn: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        env = os.environ.get
        return cls(
            base_url=env("LEMONADE_BASE_URL", "http://localhost:13305/api/v1"),
            api_key=env("LEMONADE_API_KEY", "lemonade"),
            model=env("LEMONADE_MODEL", "Qwen3-8B-GGUF"),
            engine=env("DE_ENGINE", "auto"),
            tool_mode=env("DE_TOOL_MODE", "native"),
            workspace=Path(env("DE_WORKSPACE", "./workspace")).resolve(),
            max_steps=int(env("DE_MAX_STEPS", "12")),
            temperature=float(env("DE_TEMPERATURE", "0.1")),
            auto_approve=_bool(env("DE_AUTO_APPROVE", "false")),
            spark_master=env("SPARK_MASTER", "local[*]"),
            duckdb_path=env("DUCKDB_PATH", ":memory:"),
            postgres_dsn=env("DE_POSTGRES_DSN", ""),
        )

    def resolved_engine(self) -> str:
        if self.engine == "auto":
            return "spark" if spark_available() else "duckdb"
        return self.engine
