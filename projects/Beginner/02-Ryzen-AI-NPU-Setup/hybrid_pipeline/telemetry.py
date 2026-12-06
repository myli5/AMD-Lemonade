"""Background telemetry sampler: memory, CPU, iGPU/NPU utilisation, power.

Each metric is optional. ``available`` reports which sources actually produced
data on this machine, and the report shows "n/a" for the rest instead of zeros.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import psutil

from . import winperf

GPU_ENGINE = r"\GPU Engine(*)\Utilization Percentage"
ADAPTER_SHARED = r"\GPU Adapter Memory(*)\Shared Usage"
ADAPTER_DEDICATED = r"\GPU Adapter Memory(*)\Dedicated Usage"
POWER_METER = r"\Power Meter(*)\Power"
ENERGY_METER = r"\Energy Meter(*)\Power"

METRIC_KEYS = [
    "rss_mb",            # orchestrator + stage worker processes
    "llm_server_rss_mb",  # Lemonade / llama-server processes
    "sys_mem_used_mb",
    "cpu_pct",
    "npu_util",          # whole NPU adapter (all processes)
    "igpu_util",         # whole iGPU adapter (all processes)
    "npu_util_pipeline",   # only this pipeline's processes + its LLM backend
    "igpu_util_pipeline",
    "npu_shared_mb",
    "igpu_shared_mb",
    "igpu_dedicated_mb",
    "platform_w",        # \Power Meter: platform / EMI
    "package_w",         # \Energy Meter RAPL package: SoC package
]


@dataclass
class StageWindow:
    name: str
    start: float
    end: float | None = None


@dataclass
class Recorder:
    interval_s: float = 0.2
    llm_server_names: list[str] = field(default_factory=lambda: ["lemonade", "llama-server"])
    samples: list[dict[str, Any]] = field(default_factory=list)
    windows: list[StageWindow] = field(default_factory=list)
    adapters: dict[str, str] = field(default_factory=dict)  # luid -> role
    available: dict[str, bool] = field(default_factory=dict)
    baseline: dict[str, float | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._t0 = time.perf_counter()
        self._wall0 = time.time()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._proc = psutil.Process(os.getpid())
        self._extra_pids: set[int] = set()
        self._llm_pids: set[int] = set()
        self._llm_fixed: set[int] = set()
        self._llm_scan_at = 0.0
        self._engine_types: dict[str, set[str]] = {}
        self._pdh: winperf.PdhQuery | None = None
        if winperf.IS_WINDOWS:
            try:
                self._pdh = winperf.PdhQuery(
                    [GPU_ENGINE, ADAPTER_SHARED, ADAPTER_DEDICATED, POWER_METER, ENERGY_METER]
                )
            except OSError:
                self._pdh = None
        psutil.cpu_percent(None)

    # ------------------------------------------------------------------ control
    def now(self) -> float:
        return time.perf_counter() - self._t0

    def wall_to_t(self, epoch: float) -> float:
        """Convert a time.time() mark (e.g. from a worker process) to recorder time."""
        return epoch - self._wall0

    def register_pid(self, pid: int) -> None:
        with self._lock:
            self._extra_pids.add(pid)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._pdh:
            self._pdh.close()

    def measure_baseline(self, seconds: float) -> None:
        """Sample an idle window before any stage runs."""
        if seconds <= 0:
            return
        t_start = self.now()
        time.sleep(seconds)
        stats = self.window_stats(t_start, self.now())
        self.baseline = {k: stats.get(f"{k}_mean") for k in ("platform_w", "package_w", "npu_util", "igpu_util")}
        self.baseline["window"] = [t_start, self.now()]

    def begin(self, name: str) -> None:
        self.windows.append(StageWindow(name, self.now()))

    def end(self, name: str) -> None:
        for w in reversed(self.windows):
            if w.name == name and w.end is None:
                w.end = self.now()
                return

    def latest(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.samples[-1]) if self.samples else {}

    # ------------------------------------------------------------------ sampling
    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                sample = self._sample()
                with self._lock:
                    self.samples.append(sample)
            except Exception:  # telemetry must never break the pipeline
                pass
            self._stop.wait(max(0.0, self.interval_s - (time.perf_counter() - started)))

    def _own_processes(self) -> list[psutil.Process]:
        procs = [self._proc]
        with self._lock:
            pids = set(self._extra_pids)
        try:
            procs += self._proc.children(recursive=True)
        except psutil.Error:
            pass
        for pid in pids:
            try:
                procs.append(psutil.Process(pid))
            except psutil.Error:
                pass
        seen, unique = set(), []
        for p in procs:
            if p.pid not in seen:
                seen.add(p.pid)
                unique.append(p)
        return unique

    def set_llm_pids(self, pids: set[int]) -> None:
        """Pin the LLM backend pid(s) reported by Lemonade. From then on only those
        plus the Lemonade router process count as 'LLM server' (not unrelated
        llama-server instances serving embeddings etc.)."""
        with self._lock:
            self._llm_fixed = set(pids)
        self._llm_scan_at = 0.0

    def _scan_llm_servers(self) -> None:
        if time.perf_counter() - self._llm_scan_at < 2.0:
            return
        self._llm_scan_at = time.perf_counter()
        with self._lock:
            fixed = set(self._llm_fixed)
        names = ["lemonade"] if fixed else [n.lower() for n in self.llm_server_names]
        pids = set(fixed)
        for p in psutil.process_iter(["pid", "name"]):
            pname = (p.info.get("name") or "").lower()
            if any(n in pname for n in names):
                pids.add(p.info["pid"])
        self._llm_pids = pids

    @staticmethod
    def _rss_mb(procs) -> float:
        total = 0
        for p in procs:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total / 2**20

    def _sample(self) -> dict[str, Any]:
        s: dict[str, Any] = {"t": round(self.now(), 4)}
        own = self._own_processes()
        s["rss_mb"] = self._rss_mb(own)
        self._scan_llm_servers()
        llm_procs = []
        for pid in self._llm_pids:
            try:
                llm_procs.append(psutil.Process(pid))
            except psutil.Error:
                pass
        s["llm_server_rss_mb"] = self._rss_mb(llm_procs) if llm_procs else None
        vm = psutil.virtual_memory()
        s["sys_mem_used_mb"] = (vm.total - vm.available) / 2**20
        s["cpu_pct"] = psutil.cpu_percent(None)
        self.available["process_memory"] = True
        self.available["cpu"] = True

        if self._pdh:
            data = self._pdh.collect()
            engines = winperf.parse_engine_instances(data.get(GPU_ENGINE, {}))
            if engines:
                # Engine sets vary as processes come and go: classify on the union seen so far.
                for e in engines:
                    self._engine_types.setdefault(e.luid, set()).add(e.engtype)
                self.adapters = winperf.classify_adapters(self._engine_types)
                util = winperf.adapter_utilization(engines)
                pipeline_pids = {p.pid for p in own} | {p.pid for p in llm_procs}
                util_pipe = winperf.adapter_utilization(engines, pipeline_pids)
                for role in ("npu", "igpu"):
                    luids = [l for l, r in self.adapters.items() if r == role]
                    if luids:
                        s[f"{role}_util"] = max(util.get(l, 0.0) for l in luids)
                        s[f"{role}_util_pipeline"] = max(util_pipe.get(l, 0.0) for l in luids)
                        self.available[f"{role}_utilization"] = True
            for key, path, roles in (
                ("shared", ADAPTER_SHARED, ("npu", "igpu")),
                ("dedicated", ADAPTER_DEDICATED, ("igpu",)),
            ):
                mem = winperf.parse_adapter_instances(data.get(path, {}))
                for role in roles:
                    luids = [l for l, r in self.adapters.items() if r == role]
                    if luids and any(l in mem for l in luids):
                        s[f"{role}_{key}_mb"] = sum(mem.get(l, 0.0) for l in luids) / 2**20
                        self.available[f"{role}_memory"] = True
            pm = {k: v for k, v in data.get(POWER_METER, {}).items() if k.lower() != "_total"}
            # A whole-platform meter never truly reads 0 W: 0 means "not reporting"
            # (seen on some firmware after power-state changes), so record n/a.
            if pm and sum(pm.values()) > 0:
                s["platform_w"] = sum(pm.values()) / 1000.0
                self.available["platform_power"] = True
            em = data.get(ENERGY_METER, {})
            pkg = [v for k, v in em.items() if k.lower().endswith("_pkg")]
            if pkg:
                s["package_w"] = sum(pkg) / 1000.0
                self.available["package_power"] = True
        return s

    # ------------------------------------------------------------------ analysis
    def window_samples(self, start: float, end: float) -> list[dict[str, Any]]:
        with self._lock:
            return [s for s in self.samples if start <= s["t"] <= end]

    def window_stats(self, start: float, end: float) -> dict[str, Any]:
        with self._lock:
            all_samples = list(self.samples)
        inside = [s for s in all_samples if start <= s["t"] <= end]
        if not inside and all_samples:
            # Very short stage: use the closest sample so it still gets a reading.
            mid = (start + end) / 2
            inside = [min(all_samples, key=lambda s: abs(s["t"] - mid))]
        out: dict[str, Any] = {"duration_s": end - start, "n_samples": len(inside)}
        for key in METRIC_KEYS:
            vals = [s[key] for s in inside if s.get(key) is not None]
            if vals:
                out[f"{key}_mean"] = sum(vals) / len(vals)
                out[f"{key}_peak"] = max(vals)
        for key in ("platform_w", "package_w"):
            if f"{key}_mean" in out:
                energy = _integrate(inside, key, start, end)
                out[f"{key.replace('_w', '')}_energy_j"] = energy
                base = self.baseline.get(key)
                if base is not None:
                    out[f"{key.replace('_w', '')}_energy_above_idle_j"] = energy - base * (end - start)
        return out


def _integrate(samples: list[dict[str, Any]], key: str, start: float, end: float) -> float:
    pts = [(s["t"], s[key]) for s in samples if s.get(key) is not None]
    if not pts:
        return 0.0
    if len(pts) == 1:
        return pts[0][1] * (end - start)
    # Trapezoid over the samples, with flat extension to the window edges.
    energy = pts[0][1] * max(0.0, pts[0][0] - start)
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        energy += (v0 + v1) / 2 * (t1 - t0)
    energy += pts[-1][1] * max(0.0, end - pts[-1][0])
    return energy
