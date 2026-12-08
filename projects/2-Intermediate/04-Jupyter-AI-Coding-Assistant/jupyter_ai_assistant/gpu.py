"""Accelerator detection. PyTorch ROCm builds expose AMD GPUs through the torch.cuda API."""

from __future__ import annotations

import functools
import platform
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class GPUInfo:
    torch_version: Optional[str] = None
    rocm_version: Optional[str] = None   # torch.version.hip on ROCm builds
    cuda_version: Optional[str] = None   # torch.version.cuda on NVIDIA builds
    available: bool = False
    accelerator: str = "cpu"             # "rocm", "cuda" or "cpu"
    device_name: Optional[str] = None
    device_count: int = 0
    total_memory_gb: Optional[float] = None
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@functools.lru_cache(maxsize=1)
def detect_gpu() -> GPUInfo:
    """Cached: importing torch and querying the driver is slow and the answer doesn't change."""
    info = GPUInfo()
    try:
        import torch
    except ImportError:
        info.note = "PyTorch is not installed; code will run on CPU."
        return info

    info.torch_version = torch.__version__
    info.rocm_version = getattr(torch.version, "hip", None)
    info.cuda_version = getattr(torch.version, "cuda", None)
    try:
        info.available = bool(torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001 - broken drivers raise all sorts of things
        info.note = f"torch.cuda.is_available() failed: {exc}"
        return info

    if info.available:
        info.accelerator = "rocm" if info.rocm_version else "cuda"
        info.device_count = torch.cuda.device_count()
        info.device_name = torch.cuda.get_device_name(0)
        try:
            info.total_memory_gb = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        except Exception:  # noqa: BLE001
            pass
    elif info.rocm_version:
        info.note = ("ROCm build of PyTorch, but no GPU is visible. On WSL2 check that ROCDXG is "
                     "installed and /dev/dxg exists.")
    else:
        info.note = "CPU-only PyTorch build."
    return info


def get_device():
    """Return the best torch.device: the ROCm/CUDA GPU when available, else CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe() -> str:
    g = detect_gpu()
    lines = [f"Python {platform.python_version()} on {platform.system()} {platform.release()}"]
    if g.torch_version is None:
        lines.append(g.note)
        return "\n".join(lines)
    backend = f"ROCm/HIP {g.rocm_version}" if g.rocm_version else (f"CUDA {g.cuda_version}" if g.cuda_version else "CPU build")
    lines.append(f"PyTorch {g.torch_version} ({backend})")
    if g.available:
        mem = f", {g.total_memory_gb} GB visible" if g.total_memory_gb else ""
        lines.append(f"GPU: {g.device_name} x{g.device_count}{mem} -> torch.device('cuda')")
    else:
        lines.append(f"GPU: not available. {g.note}".strip())
    return "\n".join(lines)
