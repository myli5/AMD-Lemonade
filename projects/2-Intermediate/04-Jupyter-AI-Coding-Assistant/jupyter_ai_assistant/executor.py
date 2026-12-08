"""Approval-gated execution of proposed code.

Model output is only ever stored as a *proposal*. It runs in the kernel solely when
the user approves it (Run button or %ai_run <id>). Before approval, a static scan
flags risky operations so the user knows what to look for while reviewing.
"""

from __future__ import annotations

import ast
import time
from dataclasses import dataclass, field
from typing import Optional

# call name -> why it deserves a second look
_RISKY_CALLS = {
    "os.system": "runs a shell command",
    "os.remove": "deletes a file",
    "os.unlink": "deletes a file",
    "os.rmdir": "deletes a directory",
    "shutil.rmtree": "recursively deletes a directory",
    "subprocess.run": "runs an external process",
    "subprocess.call": "runs an external process",
    "subprocess.Popen": "runs an external process",
    "subprocess.check_output": "runs an external process",
    "eval": "evaluates a dynamic string as code",
    "exec": "executes a dynamic string as code",
    "__import__": "imports a module dynamically",
    "requests.get": "makes a network request",
    "requests.post": "makes a network request",
    "urllib.request.urlopen": "makes a network request",
}
_RISKY_IMPORTS = {"ctypes": "loads native code", "socket": "opens network sockets"}


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def scan_code(code: str) -> list[str]:
    """Static review hints for proposed code. Returns human-readable warnings."""
    warnings: list[str] = []
    stripped = "\n".join(line for line in code.splitlines() if not line.lstrip().startswith(("!", "%")))
    for line in code.splitlines():
        s = line.lstrip()
        if s.startswith("!") or s.startswith("%%bash") or s.startswith("%sx") or s.startswith("%system"):
            warnings.append(f"shell escape: `{s[:60]}`")
    try:
        tree = ast.parse(stripped)
    except SyntaxError as exc:
        return warnings + [f"does not parse: {exc.msg} (line {exc.lineno})"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            if name in _RISKY_CALLS:
                warnings.append(f"`{name}()` {_RISKY_CALLS[name]} (line {node.lineno})")
            elif name in ("open", "io.open") and len(node.args) >= 2:
                mode = node.args[1]
                if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and set(mode.value) & set("wax"):
                    warnings.append(f"`open(..., {mode.value!r})` writes to a file (line {node.lineno})")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                root = m.split(".")[0]
                if root in _RISKY_IMPORTS:
                    warnings.append(f"imports `{root}`, which {_RISKY_IMPORTS[root]} (line {node.lineno})")
    # de-duplicate, keep order
    return list(dict.fromkeys(warnings))


@dataclass
class Proposal:
    id: str
    action: str
    code: str
    warnings: list[str] = field(default_factory=list)
    status: str = "pending"          # pending -> approved/executed/failed, or rejected
    created: float = field(default_factory=time.time)
    error: Optional[str] = None


class ProposalStore:
    """Per-kernel registry of proposals awaiting a decision."""

    def __init__(self) -> None:
        self._items: dict[str, Proposal] = {}

    def add(self, pid: str, action: str, code: str, warnings: Optional[list[str]] = None) -> Proposal:
        p = Proposal(id=pid, action=action, code=code,
                     warnings=list(warnings) if warnings is not None else scan_code(code))
        self._items[pid] = p
        return p

    def get(self, pid: str) -> Proposal:
        if pid not in self._items:
            raise KeyError(f"No proposal with id {pid!r}. Pending: {', '.join(self.pending_ids()) or 'none'}")
        return self._items[pid]

    def latest_pending(self) -> Optional[Proposal]:
        pending = [p for p in self._items.values() if p.status == "pending"]
        return max(pending, key=lambda p: p.created) if pending else None

    def pending_ids(self) -> list[str]:
        return [p.id for p in self._items.values() if p.status == "pending"]

    def reject(self, pid: str) -> Proposal:
        p = self.get(pid)
        p.status = "rejected"
        return p

    def approve_and_run(self, pid: str, shell, code: Optional[str] = None) -> Proposal:
        """Run an approved proposal in the user's kernel namespace.

        `code` lets the user edit the proposal before approving; the edited version runs.
        Each proposal runs at most once.
        """
        p = self.get(pid)
        if p.status != "pending":
            raise RuntimeError(f"Proposal {pid} is already {p.status}; ask the assistant again to re-run.")
        if code is not None and code != p.code:
            p.code = code
            p.warnings = scan_code(code)
        p.status = "approved"
        result = shell.run_cell(p.code, store_history=False)
        if result.success:
            p.status = "executed"
        else:
            p.status = "failed"
            err = result.error_in_exec or result.error_before_exec
            p.error = f"{type(err).__name__}: {err}" if err else "unknown error"
        return p
