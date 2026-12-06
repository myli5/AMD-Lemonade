"""Minimal Model Context Protocol support over stdio (newline-delimited JSON-RPC 2.0).

- MCPClient: launches external MCP servers (Claude-Desktop-style config) and exposes
  their tools to the agent as `<server>__<tool>`.
- serve(): exposes Loom's own local tools as an MCP server, so other MCP clients
  (and Loom itself) can use them.
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from .tools import Tool, ToolError, ToolRegistry

PROTOCOL_VERSION = "2025-06-18"


class MCPClient:
    def __init__(self, name: str, command: str, args: list[str] | None = None,
                 env: dict[str, str] | None = None, cwd: str | None = None, timeout: float = 60):
        self.name, self.timeout = name, timeout
        self.proc = subprocess.Popen(
            [command, *(args or [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=cwd, env={**os.environ, **(env or {})}, text=True, encoding="utf-8", bufsize=1)
        self._next = 0
        self._pending: dict[int, queue.Queue] = {}
        self._lock = threading.Lock()
        self.stderr_tail: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        self.server_info: dict[str, Any] = {}

    # -------------------------------------------------- transport
    def _send(self, msg: dict[str, Any]) -> None:
        with self._lock:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in msg and ("result" in msg or "error" in msg):
                q = self._pending.pop(msg["id"], None)
                if q:
                    q.put(msg)
            elif "id" in msg and "method" in msg:  # server -> client request
                if msg["method"] == "ping":
                    self._send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
                else:
                    self._send({"jsonrpc": "2.0", "id": msg["id"],
                                "error": {"code": -32601, "message": "method not supported by Loom client"}})
        for q in list(self._pending.values()):
            q.put({"error": {"message": "MCP server exited"}})

    def _drain_stderr(self) -> None:
        for line in self.proc.stderr:
            self.stderr_tail = (self.stderr_tail + [line.rstrip()])[-20:]

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next += 1
        rid = self._next
        q: queue.Queue = queue.Queue()
        self._pending[rid] = q
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        try:
            msg = q.get(timeout=self.timeout)
        except queue.Empty:
            self._pending.pop(rid, None)
            raise ToolError(f"MCP server {self.name!r}: {method} timed out")
        if "error" in msg:
            raise ToolError(f"MCP server {self.name!r}: {msg['error'].get('message')}")
        return msg["result"]

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    # -------------------------------------------------- protocol
    def initialize(self) -> None:
        res = self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                          "clientInfo": {"name": "loom", "version": "0.1.0"}})
        self.server_info = res.get("serverInfo", {})
        self.notify("notifications/initialized")

    def list_tools(self) -> list[dict[str, Any]]:
        tools, cursor = [], None
        while True:
            res = self.request("tools/list", {"cursor": cursor} if cursor else {})
            tools += res.get("tools", [])
            cursor = res.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        parts = []
        for c in res.get("content", []):
            if c.get("type") == "text":
                parts.append(c.get("text", ""))
            else:
                parts.append(f"[{c.get('type')} content]")
        if res.get("structuredContent") and not parts:
            parts.append(json.dumps(res["structuredContent"]))
        text = "\n".join(parts)
        if res.get("isError"):
            raise ToolError(text or "tool reported an error")
        return text

    def close(self) -> None:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64]


def attach_mcp_servers(reg: ToolRegistry, config_path: str | Path) -> list[MCPClient]:
    """Config format (same as Claude Desktop / most MCP hosts):
    {"mcpServers": {"fs": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]}}}"""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    clients = []
    for name, spec in (cfg.get("mcpServers") or {}).items():
        if spec.get("disabled"):
            continue
        cli = MCPClient(name, spec["command"], spec.get("args"), spec.get("env"), spec.get("cwd"))
        try:
            cli.initialize()
            tools = cli.list_tools()
        except Exception as e:
            cli.close()
            raise RuntimeError(f"MCP server {name!r} failed to start: {e}; stderr: {cli.stderr_tail[-5:]}")
        for t in tools:
            tname = t["name"]
            reg.add(Tool(
                name=_safe(f"{name}__{tname}"),
                description=f"[MCP:{name}] " + (t.get("description") or tname),
                parameters=t.get("inputSchema") or {"type": "object", "properties": {}},
                fn=(lambda _c=cli, _n=tname, **kw: _c.call_tool(_n, kw)),
                source=f"mcp:{name}",
            ))
        clients.append(cli)
    return clients


# ------------------------------------------------------------------ server


def serve(reg: ToolRegistry, stdin=None, stdout=None) -> None:
    """Serve the registry's tools over stdio until stdin closes."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout

    def send(msg: dict[str, Any]) -> None:
        stdout.write(json.dumps(msg) + "\n")
        stdout.flush()

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        method, rid = msg.get("method"), msg.get("id")
        if rid is None:  # notification
            continue
        try:
            if method == "initialize":
                result = {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL_VERSION),
                          "capabilities": {"tools": {"listChanged": False}},
                          "serverInfo": {"name": "loom-tools", "version": "0.1.0"}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.parameters}
                                    for t in reg.tools.values()]}
            elif method == "tools/call":
                p = msg.get("params") or {}
                out, ok = reg.call(p.get("name", ""), p.get("arguments") or {})
                result = {"content": [{"type": "text", "text": out}], "isError": not ok}
            else:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})
                continue
            send({"jsonrpc": "2.0", "id": rid, "result": result})
        except Exception as e:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": str(e)}})
