"""Minimal Windows Performance Data Helper (PDH) reader via ctypes.

Used to read the counters Task Manager is built on:

* ``\\GPU Engine(*)\\Utilization Percentage``: per process / adapter / engine
  utilisation. The Ryzen AI NPU is an MCDM compute device, so it shows up here as
  an adapter that only has Compute engines (no 3D engine), next to the iGPU.
* ``\\GPU Adapter Memory(*)\\Shared Usage`` / ``Dedicated Usage``: per adapter memory.
* ``\\Power Meter(*)\\Power`` (mW): platform power via the Energy Metering Interface.
* ``\\Energy Meter(*)\\Power`` (mW): e.g. ``rapl_package0_pkg`` (SoC package power).

Everything degrades to "not available" on non-Windows hosts or when a counter set
is missing; callers must treat every value as optional.
"""

from __future__ import annotations

import ctypes
import re
import sys
from ctypes import wintypes
from dataclasses import dataclass

PDH_FMT_DOUBLE = 0x00000200
PDH_FMT_NOCAP100 = 0x00008000
PDH_MORE_DATA = 0x800007D2
PDH_CSTATUS_VALID_DATA = 0x0
PDH_CSTATUS_NEW_DATA = 0x1

IS_WINDOWS = sys.platform == "win32"


class _FmtCounterValue(ctypes.Structure):
    # struct { DWORD CStatus; union { LONG; double; LONGLONG; LPCSTR; LPCWSTR } }
    # The union is 8-byte aligned, ctypes inserts the padding after CStatus.
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _FmtCounterValueItem(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _FmtCounterValue)]


class PdhQuery:
    """A PDH query holding several wildcard counters. Call collect() periodically."""

    def __init__(self, paths: list[str]):
        if not IS_WINDOWS:
            raise OSError("PDH is only available on Windows")
        self._pdh = ctypes.WinDLL("pdh")
        self._pdh.PdhOpenQueryW.restype = ctypes.c_long
        self._pdh.PdhAddEnglishCounterW.restype = ctypes.c_long
        self._pdh.PdhCollectQueryData.restype = ctypes.c_long
        self._pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_long
        self._query = wintypes.HANDLE()
        status = self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query))
        if status != 0:
            raise OSError(f"PdhOpenQueryW failed: 0x{status & 0xFFFFFFFF:08X}")
        self.counters: dict[str, wintypes.HANDLE] = {}
        for path in paths:
            handle = wintypes.HANDLE()
            status = self._pdh.PdhAddEnglishCounterW(
                self._query, ctypes.c_wchar_p(path), None, ctypes.byref(handle)
            )
            if status == 0:
                self.counters[path] = handle
        # Rate counters need two samples: prime the query now.
        self._pdh.PdhCollectQueryData(self._query)

    def collect(self) -> dict[str, dict[str, float]]:
        """Return {counter_path: {instance_name: value}} for valid instances."""
        self._pdh.PdhCollectQueryData(self._query)
        out: dict[str, dict[str, float]] = {}
        for path, handle in self.counters.items():
            out[path] = self._read_array(handle)
        return out

    def _read_array(self, handle: wintypes.HANDLE) -> dict[str, float]:
        fmt = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100
        size = wintypes.DWORD(0)
        count = wintypes.DWORD(0)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            handle, fmt, ctypes.byref(size), ctypes.byref(count), None
        )
        if (status & 0xFFFFFFFF) != PDH_MORE_DATA or size.value == 0:
            return {}
        buf = (ctypes.c_byte * size.value)()
        status = self._pdh.PdhGetFormattedCounterArrayW(
            handle, fmt, ctypes.byref(size), ctypes.byref(count), buf
        )
        if status != 0:
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_FmtCounterValueItem))
        values: dict[str, float] = {}
        for i in range(count.value):
            item = items[i]
            if item.FmtValue.CStatus in (PDH_CSTATUS_VALID_DATA, PDH_CSTATUS_NEW_DATA):
                name = item.szName or ""
                # Duplicate instance names (e.g. same pid/engine) are summed.
                values[name] = values.get(name, 0.0) + item.FmtValue.doubleValue
        return values

    def close(self) -> None:
        if getattr(self, "_query", None):
            self._pdh.PdhCloseQuery(self._query)
            self._query = None


# --------------------------------------------------------------------------- parsing

_ENGINE_RE = re.compile(
    r"pid_(?P<pid>\d+)_luid_(?P<luid>0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_(?P<phys>\d+)"
    r"_eng_(?P<eng>\d+)_engtype_(?P<engtype>.*)$"
)
_ADAPTER_RE = re.compile(r"luid_(?P<luid>0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_(?P<phys>\d+)")


@dataclass
class EngineSample:
    pid: int
    luid: str
    engine: int
    engtype: str
    value: float


def parse_engine_instances(values: dict[str, float]) -> list[EngineSample]:
    out = []
    for name, value in values.items():
        m = _ENGINE_RE.match(name)
        if m:
            out.append(
                EngineSample(
                    pid=int(m["pid"]),
                    luid=m["luid"].lower(),
                    engine=int(m["eng"]),
                    engtype=m["engtype"].strip(),
                    value=value,
                )
            )
    return out


def parse_adapter_instances(values: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, value in values.items():
        m = _ADAPTER_RE.search(name)
        if m:
            luid = m["luid"].lower()
            out[luid] = out.get(luid, 0.0) + value
    return out


def classify_adapters(engine_types: dict[str, set[str]]) -> dict[str, str]:
    """Map adapter LUID -> 'igpu' | 'npu' | 'other' from the engine types it exposes.

    * NPU: compute-only adapter (MCDM device: Compute engines, no 3D engine).
    * iGPU: the adapter with a 3D engine and the richest engine set (copy, video...).
      Render-only/indirect-display adapters (3D only) are 'other'.
    """
    roles: dict[str, str] = {}
    gpu_candidates = []
    for luid, types in engine_types.items():
        lowered = {t.lower() for t in types}
        has_3d = any(t.startswith("3d") for t in lowered)
        has_compute = any(t.startswith("compute") for t in lowered)
        if has_compute and not has_3d:
            roles[luid] = "npu"
        elif has_3d:
            gpu_candidates.append((len(lowered), luid))
            roles[luid] = "other"
        else:
            roles[luid] = "other"
    if gpu_candidates:
        gpu_candidates.sort(reverse=True)
        if gpu_candidates[0][0] > 1:
            roles[gpu_candidates[0][1]] = "igpu"
    return roles


def adapter_utilization(samples: list[EngineSample], pids: set[int] | None = None) -> dict[str, float]:
    """Task-Manager-style adapter utilisation: per engine, sum over processes
    (capped at 100); adapter value = busiest engine. Optionally restricted to pids."""
    per_engine: dict[tuple[str, int, str], float] = {}
    for s in samples:
        if pids is not None and s.pid not in pids:
            continue
        key = (s.luid, s.engine, s.engtype)
        per_engine[key] = per_engine.get(key, 0.0) + s.value
    out: dict[str, float] = {}
    for (luid, _eng, _t), v in per_engine.items():
        out[luid] = max(out.get(luid, 0.0), min(v, 100.0))
    return out
