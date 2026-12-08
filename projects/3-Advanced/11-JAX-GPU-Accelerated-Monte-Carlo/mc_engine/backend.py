"""Accelerator detection: report whether JAX is running on AMD ROCm, another GPU, or CPU."""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict

import jax


@dataclass
class BackendInfo:
    platform: str          # "rocm", "gpu", "cpu", ...
    device_kind: str       # e.g. "AMD Instinct MI300X" / "cpu"
    device_count: int
    jax_version: str
    platform_version: str
    is_rocm: bool

    def as_dict(self) -> dict:
        return asdict(self)

    def label(self) -> str:
        if self.is_rocm:
            return f"AMD ROCm GPU · {self.device_kind} ×{self.device_count}"
        if self.platform == "gpu":
            return f"GPU · {self.device_kind} ×{self.device_count}"
        return f"CPU fallback · {self.device_kind} ×{self.device_count}"


def detect() -> BackendInfo:
    devices = jax.devices()
    dev = devices[0]
    platform = jax.default_backend()
    pver = ""
    try:  # jax >= 0.4.30
        from jax.extend.backend import get_backend
        pver = str(get_backend().platform_version)
    except Exception:  # pragma: no cover - older jax
        pass
    is_rocm = platform == "rocm" or "rocm" in pver.lower() or "hip" in pver.lower()
    kind = getattr(dev, "device_kind", dev.platform)
    return BackendInfo(
        platform="rocm" if is_rocm else platform,
        device_kind=str(kind),
        device_count=len(devices),
        jax_version=jax.__version__,
        platform_version=pver.strip().splitlines()[0] if pver.strip() else "",
        is_rocm=is_rocm,
    )


if __name__ == "__main__":
    info = detect()
    print(info.label())
    for k, v in info.as_dict().items():
        print(f"  {k:17s} {v}")
    print("  XLA_FLAGS        ", os.environ.get("XLA_FLAGS", ""))
