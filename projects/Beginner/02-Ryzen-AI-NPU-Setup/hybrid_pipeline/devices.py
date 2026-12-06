"""Hardware / software capability discovery for the `devices` command and run metadata."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .lemonade import LemonadeClient, LemonadeError, describe_device, discover_base_url, is_chat_model


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _windows_devices() -> dict[str, list[str]]:
    if sys.platform != "win32":
        return {"gpus": [], "npus": []}
    script = (
        "$g=@(Get-CimInstance Win32_VideoController | ForEach-Object Name);"
        "$n=@(Get-PnpDevice -PresentOnly -Class ComputeAccelerator -ErrorAction SilentlyContinue | "
        "ForEach-Object FriendlyName);"
        "@{gpus=$g;npus=$n} | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
        data = json.loads(out) if out else {}
        as_list = lambda v: [v] if isinstance(v, str) else list(v or [])  # noqa: E731
        return {"gpus": as_list(data.get("gpus")), "npus": as_list(data.get("npus"))}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"gpus": [], "npus": []}


def ryzen_ai_install() -> str | None:
    env = os.environ.get("RYZEN_AI_INSTALLATION_PATH")
    if env and Path(env).exists():
        return env
    root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "RyzenAI"
    if root.exists():
        # 1.9+ layout: <root>/<ver> holds the SDK, <root>/ryzen-ai-<ver> the venv
        sdk = sorted(p for p in root.iterdir() if p.is_dir() and (p / "voe-4.0-win_amd64").exists())
        versions = sdk or sorted(p for p in root.iterdir() if p.is_dir())
        return str(versions[-1]) if versions else str(root)
    return None


def ryzen_ai_python() -> str | None:
    """python.exe of the venv the Ryzen AI installer creates (1.9+: <ProgramFiles>/RyzenAI/ryzen-ai-<ver>)."""
    root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "RyzenAI"
    install = ryzen_ai_install()
    candidates = []
    if install:
        ver = Path(install).name.replace("ryzen-ai-", "")
        candidates.append(root / f"ryzen-ai-{ver}" / "Scripts" / "python.exe")
        candidates.append(Path(install) / "Scripts" / "python.exe")
    if root.exists():
        candidates += sorted(root.glob("ryzen-ai-*/Scripts/python.exe"), reverse=True)
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def resolve_stage_python(value: str, wanted_provider: str) -> str:
    """'' = this process; 'auto' = this process if it has the provider, else the Ryzen AI venv."""
    if value != "auto":
        return value
    if wanted_provider in (ort_providers("").get("providers") or []):
        return ""
    return ryzen_ai_python() or ""


def ort_providers(python: str = "") -> dict[str, Any]:
    """onnxruntime version + providers, in this process or in another interpreter."""
    if not python:
        try:
            import onnxruntime as ort

            return {"python": sys.executable, "version": ort.__version__,
                    "providers": ort.get_available_providers()}
        except ImportError as exc:
            return {"python": sys.executable, "error": str(exc), "providers": []}
    code = "import json,onnxruntime as o;print(json.dumps({'version':o.__version__,'providers':o.get_available_providers()}))"
    try:
        out = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60)
        line = [l for l in out.stdout.splitlines() if l.startswith("{")][-1]
        return {"python": python, **json.loads(line)}
    except (OSError, IndexError, ValueError, subprocess.SubprocessError) as exc:
        return {"python": python, "error": f"could not query onnxruntime: {exc}", "providers": []}


def lemonade_status(base_url: str) -> dict[str, Any]:
    found = discover_base_url(base_url or "auto")
    if found is None:
        return {"reachable": False, "base_url": base_url}
    client = LemonadeClient(found, timeout_s=5)
    try:
        health = client.health()
        models = client.models()
    except LemonadeError as exc:
        return {"reachable": False, "base_url": found, "error": str(exc)}
    loaded = {e.get("model_name"): e for e in health.get("all_models_loaded") or []}
    return {
        "reachable": True,
        "base_url": found,
        "version": health.get("version"),
        "model_loaded": health.get("model_loaded") or ", ".join(loaded) or None,
        "models": [
            {"id": m.get("id"), "recipe": m.get("recipe"),
             "device": describe_device(m.get("recipe"), (loaded.get(m.get("id")) or {}).get("device")),
             "loaded": m.get("id") in loaded}
            for m in models if is_chat_model(m) and m.get("downloaded", True)
        ],
    }


def discover(cfg: dict[str, Any], include_lemonade: bool = True) -> dict[str, Any]:
    hw = _windows_devices()
    info: dict[str, Any] = {
        "host": platform.node(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "cpu": _cpu_name(),
        "gpus": hw["gpus"],
        "npus": hw["npus"],
        "ryzen_ai_install": ryzen_ai_install(),
        "onnxruntime": {"orchestrator": ort_providers("")},
    }
    for role in ("npu", "igpu"):
        py = resolve_stage_python(cfg[role].get("python") or "", cfg[role]["providers"][0])
        if py:
            info["onnxruntime"][role] = ort_providers(py)
    if include_lemonade:
        info["lemonade"] = lemonade_status(cfg["llm"]["base_url"])
    return info
