"""Minimal HTTP client for Lemonade Server's OpenAI-compatible API.

Uses only the standard library so the node pack installs with no extra deps.
Endpoints used:
  GET  /api/v1/models                 list models (labels tell image/edit/upscaling/llm)
  POST /api/v1/images/generations     text -> image   (JSON, b64_json out)
  POST /api/v1/images/edits           image(s) + prompt (+mask) -> image (multipart)
  POST /api/v1/images/upscale         image -> upscaled image (JSON)
  POST /api/v1/chat/completions       LLM, used for prompt enhancement
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
import uuid

DEFAULT_URL = os.environ.get(
    "LEMONADE_BASE_URL",
    f"http://{os.environ.get('LEMONADE_HOST', '127.0.0.1')}:{os.environ.get('LEMONADE_PORT', '13305')}",
)
API_KEY = os.environ.get("LEMONADE_API_KEY", "")
# Image generation on first use also loads the model; CPU backends take minutes.
GEN_TIMEOUT = float(os.environ.get("LEMONADE_TIMEOUT", "900"))


class LemonadeError(RuntimeError):
    pass


def _api(base_url: str, path: str) -> str:
    base = (base_url or DEFAULT_URL).rstrip("/")
    if base.endswith("/api/v1") or base.endswith("/v1"):
        return f"{base}{path}"
    return f"{base}/api/v1{path}"


def _headers(extra: dict | None = None) -> dict:
    h = {"Accept": "application/json"}
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    if extra:
        h.update(extra)
    return h


def _request(url: str, data: bytes | None, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            msg = json.loads(body).get("error", {}).get("message", body)
        except (ValueError, AttributeError):
            msg = body
        raise LemonadeError(f"Lemonade {e.code} at {url}: {msg}") from None
    except urllib.error.URLError as e:
        raise LemonadeError(
            f"Cannot reach Lemonade Server at {url} ({e.reason}). "
            "Start it with `lemonade run` / LemonadeServer.exe, or fix the server_url."
        ) from None


def post_json(base_url: str, path: str, payload: dict, timeout: float = GEN_TIMEOUT) -> dict:
    data = json.dumps(payload).encode("utf-8")
    return _request(_api(base_url, path), data, _headers({"Content-Type": "application/json"}), timeout)


def post_multipart(base_url: str, path: str, fields: dict, files: list[tuple[str, str, bytes, str]],
                   timeout: float = GEN_TIMEOUT) -> dict:
    """files: list of (field_name, filename, content, mime)."""
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        if value is None:
            continue
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    for name, filename, content, mime in files:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode()
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    headers = _headers({"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return _request(_api(base_url, path), b"".join(parts), headers, timeout)


def list_models(base_url: str | None = None, show_all: bool = True, timeout: float = 3.0) -> list[dict]:
    url = _api(base_url or DEFAULT_URL, "/models") + ("?show_all=true" if show_all else "")
    return _request(url, None, _headers(), timeout).get("data", [])


def models_with_label(label: str, base_url: str | None = None, fallback: list[str] | None = None,
                      exclude: tuple[str, ...] = ()) -> list[str]:
    """Model ids carrying `label`, downloaded ones first. Falls back if the server is down."""
    try:
        models = [m for m in list_models(base_url)
                  if label in (m.get("labels") or []) and not set(exclude) & set(m.get("labels") or [])]
    except Exception:
        return list(fallback or [])
    models.sort(key=lambda m: (not m.get("downloaded", False), m.get("id", "").lower()))
    ids = [m["id"] for m in models]
    return ids or list(fallback or [])


def decode_images(resp: dict) -> list[bytes]:
    out = [base64.b64decode(d["b64_json"]) for d in resp.get("data", []) if d.get("b64_json")]
    if not out:
        raise LemonadeError(f"Lemonade returned no images: {str(resp)[:300]}")
    return out


def unload(base_url, model: str | None = None) -> None:
    """Unload one model, or every loaded model when `model` is None."""
    post_json(base_url, "/unload", {"model_name": model} if model else {}, timeout=60)


def _with_gpu_retry(base_url, fn):
    """sd-server fails with 'returned no results' when another model (e.g. an LLM with a
    large KV cache) holds the shared GPU memory. Free everything once and retry."""
    try:
        return fn()
    except LemonadeError as e:
        if "no results" not in str(e):
            raise
        unload(base_url)
        return fn()


def generate(base_url, model, prompt, width, height, steps, cfg_scale, seed, n=1) -> tuple[list[bytes], list[dict]]:
    payload = {
        "model": model,
        "prompt": prompt,
        "size": f"{int(width)}x{int(height)}",
        "n": int(n),
        "response_format": "b64_json",
        "seed": int(seed),
    }
    if steps > 0:
        payload["steps"] = int(steps)
    if cfg_scale > 0:
        payload["cfg_scale"] = float(cfg_scale)
    resp = _with_gpu_retry(base_url, lambda: post_json(base_url, "/images/generations", payload))
    return decode_images(resp), [d.get("generation_info", {}) for d in resp.get("data", [])]


def edit(base_url, model, prompt, images_png: list[bytes], mask_png: bytes | None, width, height,
         steps, cfg_scale, seed, n=1) -> list[bytes]:
    fields = {
        "model": model,
        "prompt": prompt,
        "n": int(n),
        "response_format": "b64_json",
        "seed": int(seed),
        "size": f"{int(width)}x{int(height)}" if width > 0 and height > 0 else None,
        "steps": int(steps) if steps > 0 else None,
        "cfg_scale": float(cfg_scale) if cfg_scale > 0 else None,
    }
    field = "image[]" if len(images_png) > 1 else "image"
    files = [(field, f"image{i}.png", b, "image/png") for i, b in enumerate(images_png)]
    if mask_png is not None:
        files.append(("mask", "mask.png", mask_png, "image/png"))
    return decode_images(_with_gpu_retry(base_url, lambda: post_multipart(base_url, "/images/edits", fields, files)))


def upscale(base_url, model, image_png: bytes, upscale_factor: float = 0.0) -> bytes:
    payload = {"model": model, "image": base64.b64encode(image_png).decode("ascii")}
    if upscale_factor > 0:
        payload["upscale_factor"] = upscale_factor
    return decode_images(post_json(base_url, "/images/upscale", payload))[0]


_THINK = re.compile(r"<think>.*?</think>", re.S)


def chat(base_url, model, system, user, temperature=0.7, max_tokens=400, seed=None) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    resp = post_json(base_url, "/chat/completions", payload)
    text = resp["choices"][0]["message"].get("content") or ""
    return _THINK.sub("", text).strip().strip('"').strip()
