"""Lemonade Server client (OpenAI-compatible API) using only the standard library.

Measures client-side TTFT / decode rate from the SSE stream and, when available,
pulls Lemonade's own server-side numbers from ``GET /stats``.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

# Lemonade "recipe" -> where the model actually executes.
RECIPE_DEVICE = {
    "oga-hybrid": "NPU + iGPU (OGA hybrid)",
    "ryzenai-hybrid": "NPU + iGPU (OGA hybrid)",
    "oga-npu": "NPU (OGA)",
    "ryzenai-npu": "NPU (OGA)",
    "flm": "NPU (FastFlowLM)",
    "oga-igpu": "iGPU (OGA DirectML)",
    "llamacpp": "iGPU (llama.cpp Vulkan/ROCm)",
    "oga-cpu": "CPU (OGA)",
}


DEVICE_NAMES = {"gpu": "iGPU", "npu": "NPU", "cpu": "CPU", "hybrid": "NPU + iGPU"}
NON_CHAT_LABELS = {"embeddings", "embedding", "reranking", "image", "edit", "tts", "audio", "transcription", "speech"}
# Ports Lemonade has used by default across releases (newer: 13305, older: 8000).
DEFAULT_PORTS = [13305, 8000, 8020]


class LemonadeError(RuntimeError):
    pass


def is_chat_model(m: dict[str, Any]) -> bool:
    labels = set(m.get("labels") or [])
    if labels & NON_CHAT_LABELS:
        return False
    return "chat" in labels or (m.get("recipe") or "") in RECIPE_DEVICE


def describe_device(recipe: str | None, device: str | None) -> str:
    """Human label for where the LLM runs, from the backend's device + recipe."""
    if device:
        name = DEVICE_NAMES.get(device.lower(), device)
        engine = {"llamacpp": "llama.cpp", "flm": "FastFlowLM"}.get(recipe or "", recipe or "")
        return f"{name} ({engine})" if engine else name
    return RECIPE_DEVICE.get(recipe or "", recipe or "unknown")


def discover_base_url(configured: str, timeout: float = 1.5) -> str | None:
    """Resolve base_url: a concrete URL is returned unchanged when reachable;
    'auto' (or an unreachable URL) probes the ports a running Lemonade listens on."""
    candidates: list[str] = []
    if configured and configured != "auto":
        candidates.append(configured.rstrip("/"))
    ports: list[int] = []
    try:
        import psutil

        pids = {p.pid for p in psutil.process_iter(["name"])
                if "lemonade" in (p.info.get("name") or "").lower()}
        if pids:
            for c in psutil.net_connections(kind="tcp"):
                if c.pid in pids and c.status == psutil.CONN_LISTEN and c.laddr.port not in ports:
                    ports.append(c.laddr.port)
    except Exception:  # access denied etc.: fall back to default ports
        pass
    for port in ports + [p for p in DEFAULT_PORTS if p not in ports]:
        url = f"http://localhost:{port}/api/v1"
        if url not in candidates:
            candidates.append(url)
    for url in candidates:
        try:
            LemonadeClient(url, timeout_s=timeout).health(timeout)
            return url
        except LemonadeError:
            continue
    return None


class LemonadeClient:
    def __init__(self, base_url: str, timeout_s: float = 300):
        self.base = base_url.rstrip("/")
        self.timeout = timeout_s

    def _get(self, path: str, timeout: float | None = None) -> Any:
        req = urllib.request.Request(self.base + path, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise LemonadeError(f"GET {self.base + path} failed: {exc}") from exc
        except Exception as exc:  # e.g. http.client.RemoteDisconnected / BadStatusLine
            raise LemonadeError(f"GET {self.base + path} failed: {type(exc).__name__}: {exc}") from exc

    def health(self, timeout: float = 3) -> dict[str, Any]:
        return self._get("/health", timeout)

    def models(self) -> list[dict[str, Any]]:
        data = self._get("/models", 10)
        return data.get("data", []) if isinstance(data, dict) else []

    def stats(self) -> dict[str, Any] | None:
        try:
            data = self._get("/stats", 5)
            return data if isinstance(data, dict) else None
        except LemonadeError:
            return None

    def loaded_models(self) -> list[dict[str, Any]]:
        """Entries of health.all_models_loaded (newer Lemonade); [] on older servers."""
        try:
            return list(self.health(5).get("all_models_loaded") or [])
        except LemonadeError:
            return []

    def resolve_model(self, requested: str) -> tuple[str, dict[str, Any] | None]:
        """Pick a chat LLM and return (model_id, model_info).

        Preference: explicitly requested > a chat LLM already loaded > a downloaded
        chat model without the 'reasoning' label (thinking eats the token budget)
        > any downloaded chat model. TTS / embedding / reranking / image models are
        never chosen.
        """
        models = self.models()
        by_id = {m.get("id"): m for m in models}
        if requested:
            return requested, by_id.get(requested)
        chat = [m for m in models if is_chat_model(m) and m.get("downloaded", True)]
        chat_ids = {m["id"] for m in chat}
        for entry in self.loaded_models():
            if entry.get("type") in (None, "llm") and entry.get("model_name") in chat_ids:
                return entry["model_name"], by_id.get(entry["model_name"])
        try:
            legacy = self.health(5).get("model_loaded")
        except LemonadeError:
            legacy = None
        if legacy in chat_ids:
            return legacy, by_id.get(legacy)
        plain = [m for m in chat if "reasoning" not in (m.get("labels") or [])]
        for pool in (plain, chat):
            if pool:
                best = min(pool, key=lambda m: m.get("size") or 1e9)
                return best["id"], best
        raise LemonadeError("Lemonade has no chat model downloaded; pull one with `lemonade-server pull <model>`")

    def load(self, model: str) -> float:
        """Ask Lemonade to load the model; returns seconds taken."""
        body = json.dumps({"model_name": model}).encode("utf-8")
        req = urllib.request.Request(self.base + "/load", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
        except (urllib.error.URLError, OSError) as exc:
            raise LemonadeError(f"load {model} failed: {exc}") from exc
        return time.perf_counter() - t0

    def backend_info(self, model: str) -> dict[str, Any] | None:
        for entry in self.loaded_models():
            if entry.get("model_name") == model:
                return {k: entry.get(k) for k in ("pid", "device", "recipe", "backend_url", "checkpoint", "type")}
        return None

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        body = json.dumps({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        t0 = time.perf_counter()
        ttft = None
        chunks = 0
        text, reasoning = [], []
        usage = None
        finish = None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except ValueError:
                        continue
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices", []):
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        think = delta.get("reasoning_content") or ""
                        if piece or think:
                            if ttft is None:
                                ttft = time.perf_counter() - t0
                            chunks += 1
                            if piece:
                                text.append(piece)
                                if on_token:
                                    on_token(piece)
                            if think:
                                reasoning.append(think)
                        finish = choice.get("finish_reason") or finish
        except (urllib.error.URLError, OSError) as exc:
            raise LemonadeError(f"chat/completions failed: {exc}") from exc
        total = time.perf_counter() - t0
        out_tokens = (usage or {}).get("completion_tokens") or chunks
        decode_s = total - (ttft or 0)
        return {
            "text": "".join(text),
            "reasoning": "".join(reasoning) or None,
            "finish_reason": finish,
            "ttft_s": ttft,
            "total_s": total,
            "output_tokens": out_tokens,
            "output_tokens_source": "usage" if usage else "stream_chunks",
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
            "decode_tokens_per_s": (out_tokens - 1) / decode_s if out_tokens > 1 and decode_s > 0 else None,
        }
