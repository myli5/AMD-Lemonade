"""Shared helpers: logging, JSONL IO, run state."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

log = logging.getLogger("ftpipe")


def setup_logging(run_dir: Path | None = None, level: int = logging.INFO) -> None:
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    root = logging.getLogger("ftpipe")
    root.setLevel(level)
    root.handlers.clear()
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(run_dir / "pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class RunState:
    """Persists which stages finished and what they produced, so runs can resume."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / "state.json"
        self.data: dict = read_json(self.path) if self.path.exists() else {"stages": {}}

    def done(self, stage: str) -> bool:
        return self.data["stages"].get(stage, {}).get("status") == "done"

    def outputs(self, stage: str) -> dict:
        return self.data["stages"].get(stage, {}).get("outputs", {})

    def mark(self, stage: str, status: str, outputs: dict | None = None, error: str | None = None) -> None:
        entry = {"status": status, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "outputs": outputs or {}}
        if error:
            entry["error"] = error
        self.data["stages"][stage] = entry
        write_json(self.path, self.data)

    def reset_from(self, stages: list[str]) -> None:
        for s in stages:
            self.data["stages"].pop(s, None)
        write_json(self.path, self.data)
