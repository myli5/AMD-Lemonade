"""Dynamic model loading / unloading for Lemonade Server.

The manager sits in front of Lemonade and decides *which* models are resident:

* **Load on demand** - a request for a model that is not loaded triggers a load.
* **Memory budget** - each model's footprint is estimated; before a load the manager
  makes room so that (a) estimated usage stays within ``budget_gb`` and (b) the OS keeps
  at least ``reserve_gb`` of RAM available.
* **Value-per-GB eviction** - when room is needed it evicts the loaded model with the
  lowest (recent demand + recency) / estimated GB, so small hot models survive and big
  cold ones go first. Pinned and in-flight models are never evicted.
* **Slot limits** - respects Lemonade's ``max_models`` per model type (e.g. one LLM).
* **Workload-aware prefetch** - learns model-to-model transitions (embed -> rerank) and
  preloads the likely next model in the background when it fits without evicting.
* **Background monitor** - unloads idle models after ``idle_ttl_s`` and sheds models
  under memory pressure (over budget, or system RAM below the reserve).
"""
from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

import psutil

from .client import LemonadeClient

GB = 1024 ** 3


def model_type_from_labels(labels) -> str:
    labels = set(labels or [])
    for label, mtype in (("embeddings", "embedding"), ("reranking", "reranking"), ("tts", "tts"),
                         ("transcription", "transcription"), ("image", "image")):
        if label in labels:
            return mtype
    return "llm"


@dataclass
class Event:
    t: float
    kind: str  # plan | load | unload | prefetch | idle | pressure | policy | result | warn | external
    model: str | None
    message: str
    extra: dict = field(default_factory=dict)


@dataclass
class ModelStats:
    demand: float = 0.0     # exponentially decayed request count
    demand_t: float = 0.0
    requests: int = 0
    inflight: int = 0
    last_use: float = 0.0
    loaded_at: float = 0.0

    def demand_at(self, now: float, half_life: float) -> float:
        if not self.demand_t:
            return 0.0
        return self.demand * 0.5 ** ((now - self.demand_t) / half_life)


class ModelMemoryError(RuntimeError):
    pass


class DynamicModelManager:
    def __init__(self, client: LemonadeClient, *, budget_gb: float = 8.0, reserve_gb: float = 4.0,
                 idle_ttl_s: float | None = 900.0, half_life_s: float = 120.0,
                 overhead_factor: float = 1.25, overhead_gb: float = 0.15,
                 prefetch_threshold: float = 0.6, prefetch_min_obs: int = 2,
                 estimates: dict[str, float] | None = None, tick_s: float = 1.0,
                 evict_external: bool = False):
        self.client = client
        self.budget_gb = budget_gb
        self.reserve_gb = reserve_gb
        self.idle_ttl_s = idle_ttl_s
        self.half_life_s = half_life_s
        self.overhead_factor = overhead_factor
        self.overhead_gb = overhead_gb
        self.prefetch_threshold = prefetch_threshold
        self.prefetch_min_obs = prefetch_min_obs
        self.estimates = dict(estimates or {})
        self.tick_s = tick_s
        self.evict_external = evict_external  # may we evict models other clients loaded?

        self.catalog = {m["id"]: m for m in client.models()}
        health = client.health()
        self.slot_limits: dict[str, int] = dict(health.get("max_models", {}))

        self.loaded: dict[str, str] = {}           # name -> model type
        self.busy: set[str] = set()                 # reported busy by the server
        self.pinned: set[str] = set()
        self.external: set[str] = set()              # loaded by someone other than this manager
        self.stats: dict[str, ModelStats] = defaultdict(ModelStats)
        self.transitions: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._last_requested: str | None = None
        self._prefetching: dict[str, threading.Event] = {}

        self.events: list[Event] = []
        self.listeners: list[Callable[[Event], None]] = []
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pressure_warned = False
        self._budget_warned = False
        self._apply_health(health, quiet=True)

    # ------------------------------------------------------------------ events
    def emit(self, kind: str, model: str | None, message: str, extra: dict | None = None) -> Event:
        ev = Event(time.time(), kind, model, message, extra or {})
        with self.lock:
            self.events.append(ev)
            for listener in list(self.listeners):
                try:
                    listener(ev)
                except Exception:  # listeners must never break the manager
                    pass
        return ev

    # ------------------------------------------------------------------ server state
    def model_type(self, name: str) -> str:
        if name in self.loaded:
            return self.loaded[name]
        return model_type_from_labels((self.catalog.get(name) or {}).get("labels"))

    def _apply_health(self, health: dict, quiet: bool = False) -> None:
        server = {m["model_name"]: m for m in health.get("all_models_loaded", [])}
        now = time.time()
        for name in list(self.loaded):
            if name not in server:
                del self.loaded[name]
                self.external.discard(name)
                if not quiet:
                    self.emit("external", name, f"{name} was unloaded outside the manager "
                                                f"(another client or Lemonade's own slot swap)")
        for name, info in server.items():
            if name not in self.loaded:
                self.loaded[name] = info.get("type") or self.model_type(name)
                self.stats[name].loaded_at = now
                self.external.add(name)
                if not quiet:
                    self.emit("external", name, f"{name} was loaded by another client "
                                                f"(counted in memory, not evicted)"
                              if not self.evict_external else f"{name} was loaded by another client")
        self.busy = {n for n, info in server.items() if info.get("is_busy")}

    def sync(self, quiet: bool = False) -> None:
        with self.lock:
            self._apply_health(self.client.health(), quiet)

    # ------------------------------------------------------------------ memory model
    def estimate_gb(self, name: str) -> float:
        if name in self.estimates:
            return self.estimates[name]
        size = (self.catalog.get(name) or {}).get("size") or 0.16
        return round(size * self.overhead_factor + self.overhead_gb, 2)

    def used_gb(self) -> float:
        return sum(self.estimate_gb(n) for n in self.loaded)

    @staticmethod
    def system_memory() -> tuple[float, float]:
        vm = psutil.virtual_memory()
        return vm.available / GB, vm.total / GB

    def free_gb(self) -> float:
        avail, _ = self.system_memory()
        return min(self.budget_gb - self.used_gb(), avail - self.reserve_gb)

    def value(self, name: str, now: float) -> float:
        s = self.stats[name]
        idle = now - (max(s.last_use, s.loaded_at) or now)
        return s.demand_at(now, self.half_life_s) + 0.5 * math.exp(-idle / 30.0)

    def value_per_gb(self, name: str, now: float) -> float:
        return self.value(name, now) / max(self.estimate_gb(name), 0.05)

    def _evictable(self, name: str) -> bool:
        return (name not in self.pinned and self.stats[name].inflight == 0 and name not in self.busy
                and (self.evict_external or name not in self.external))

    def _pick_victim(self, candidates, now: float) -> str | None:
        pool = [n for n in candidates if self._evictable(n)]
        return min(pool, key=lambda n: self.value_per_gb(n, now)) if pool else None

    # ------------------------------------------------------------------ load / unload
    def _load(self, name: str, reason: str) -> float:
        t0 = time.perf_counter()
        self.client.load(name)
        dt = time.perf_counter() - t0
        self.loaded[name] = self.model_type(name)
        self.external.discard(name)
        self.stats[name].loaded_at = time.time()
        self.emit("load", name, f"Loaded {name} in {dt:.1f}s ({reason})", {"seconds": dt})
        return dt

    def _unload(self, name: str, reason: str, kind: str = "unload") -> None:
        est = self.estimate_gb(name)
        self.client.unload(name)
        self.loaded.pop(name, None)
        self.external.discard(name)
        self.emit(kind, name, f"Unloaded {name}: {reason} (~{est:.2f} GB freed)", {"gb": est})

    def _make_room(self, name: str) -> None:
        now = time.time()
        mtype, need = self.model_type(name), self.estimate_gb(name)
        limit = self.slot_limits.get(mtype)
        if limit:
            while True:
                same = [n for n, t in self.loaded.items() if t == mtype]
                if len(same) < limit:
                    break
                victim = self._pick_victim(same, now)
                if victim is None:
                    owned_elsewhere = [n for n in same if n in self.external and n not in self.pinned]
                    if owned_elsewhere and len(owned_elsewhere) == len(same):
                        # Lemonade itself swaps the slot on load; we just record it.
                        self.emit("external", owned_elsewhere[0], f"{name} will take the {mtype} slot from "
                                                                  f"{owned_elsewhere[0]} (another client's model)")
                        self.loaded.pop(owned_elsewhere[0], None)
                        self.external.discard(owned_elsewhere[0])
                        break
                    raise ModelMemoryError(f"every {mtype} slot is busy; cannot load {name}")
                self._unload(victim, f"Lemonade runs {limit} {mtype} model at a time, making way for {name}")
        while self.free_gb() < need:
            victim = self._pick_victim(list(self.loaded), now)
            if victim is None:
                raise ModelMemoryError(f"cannot free {need:.2f} GB for {name}: nothing evictable")
            self._unload(victim, f"needed room for {name}; lowest value/GB "
                                 f"({self.value_per_gb(victim, now):.2f})")

    def ensure_loaded(self, name: str, reason: str = "on demand") -> bool:
        """Make sure ``name`` is resident. Returns True if it had to be loaded (cold start)."""
        pending = self._prefetching.get(name)
        if pending:
            pending.wait(timeout=600)
        with self.lock:
            if name in self.loaded:
                return False
            self.emit("plan", name, f"{name} needs ~{self.estimate_gb(name):.2f} GB; "
                                    f"{max(self.free_gb(), 0):.2f} GB free in budget")
            self._make_room(name)
            self._load(name, reason)
            return True

    def unload(self, name: str, reason: str = "manual") -> None:
        with self.lock:
            if name in self.loaded:
                self._unload(name, reason)

    # ------------------------------------------------------------------ workload tracking
    @contextmanager
    def use(self, name: str):
        """Wrap one inference request: records demand, loads on demand, blocks eviction."""
        now = time.time()
        with self.lock:
            s = self.stats[name]
            s.demand = s.demand_at(now, self.half_life_s) + 1.0
            s.demand_t = now
            s.requests += 1
            s.inflight += 1
            self.external.discard(name)  # serving it ourselves: adopt it into the managed set
            prev = self._last_requested
            if prev and prev != name:
                self.transitions[prev][name] += 1
            self._last_requested = name
        try:
            cold = self.ensure_loaded(name)
            self._maybe_prefetch(name)
            yield cold
        finally:
            with self.lock:
                s.inflight -= 1
                s.last_use = time.time()

    def _maybe_prefetch(self, name: str) -> None:
        with self.lock:
            counts = self.transitions.get(name)
            if not counts:
                return
            total = sum(counts.values())
            for nxt, c in counts.items():
                if nxt in self.loaded or nxt in self._prefetching or nxt not in self.catalog:
                    continue
                if c < self.prefetch_min_obs or c / total < self.prefetch_threshold:
                    continue
                mtype = self.model_type(nxt)
                limit = self.slot_limits.get(mtype)
                if limit and sum(1 for t in self.loaded.values() if t == mtype) >= limit:
                    continue  # prefetch never evicts
                if self.free_gb() < self.estimate_gb(nxt):
                    continue
                done = threading.Event()
                self._prefetching[nxt] = done
                self.emit("prefetch", nxt, f"Prefetching {nxt}: it followed {name} in {c}/{total} requests")
                threading.Thread(target=self._prefetch_worker, args=(nxt, name, done), daemon=True).start()

    def _prefetch_worker(self, name: str, after: str, done: threading.Event) -> None:
        try:
            with self.lock:
                if name not in self.loaded:
                    self._load(name, f"prefetched after {after}")
        except Exception as exc:
            self.emit("warn", name, f"Prefetch of {name} failed: {exc}")
        finally:
            with self.lock:
                self._prefetching.pop(name, None)
            done.set()

    # ------------------------------------------------------------------ convenience calls
    def chat(self, model: str, prompt: str, **kw) -> tuple[str, float, bool]:
        t0 = time.perf_counter()
        with self.use(model) as cold:
            r = self.client.chat(model, [{"role": "user", "content": prompt}], **kw)
        return r["choices"][0]["message"].get("content") or "", time.perf_counter() - t0, cold

    def embed(self, model: str, inputs: list[str]) -> tuple[list[list[float]], float, bool]:
        t0 = time.perf_counter()
        with self.use(model) as cold:
            r = self.client.embed(model, inputs)
        return [d["embedding"] for d in r["data"]], time.perf_counter() - t0, cold

    def rerank(self, model: str, query: str, docs: list[str]) -> tuple[list[dict], float, bool]:
        t0 = time.perf_counter()
        with self.use(model) as cold:
            r = self.client.rerank(model, query, docs)
        return r["results"], time.perf_counter() - t0, cold

    def image(self, model: str, prompt: str, size: str = "512x512") -> tuple[str, float, bool]:
        t0 = time.perf_counter()
        with self.use(model) as cold:
            r = self.client.image(model, prompt, size)
        return r["data"][0]["b64_json"], time.perf_counter() - t0, cold

    # ------------------------------------------------------------------ policy knobs
    def pin(self, name: str) -> None:
        with self.lock:
            self.pinned.add(name)
        self.emit("policy", name, f"Pinned {name}: it will never be evicted")

    def unpin(self, name: str) -> None:
        with self.lock:
            self.pinned.discard(name)
        self.emit("policy", name, f"Unpinned {name}")

    def set_budget(self, gb: float, why: str = "") -> None:
        with self.lock:
            old, self.budget_gb = self.budget_gb, gb
        self.emit("policy", None, f"Memory budget {old:.1f} -> {gb:.1f} GB" + (f" ({why})" if why else ""))

    def set_idle_ttl(self, seconds: float | None) -> None:
        with self.lock:
            self.idle_ttl_s = seconds
        self.emit("policy", None, f"Idle timeout set to {seconds:.0f}s" if seconds else "Idle timeout disabled")

    # ------------------------------------------------------------------ background monitor
    def start(self) -> None:
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="model-monitor", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self.tick_s):
            try:
                self.tick()
            except Exception as exc:
                self.emit("warn", None, f"Monitor tick failed: {exc}")

    def tick(self) -> None:
        with self.lock:
            self.sync()
            now = time.time()
            if self.idle_ttl_s:
                for name in list(self.loaded):
                    if not self._evictable(name):
                        continue
                    s = self.stats[name]
                    idle = now - max(s.last_use, s.loaded_at)
                    if idle >= self.idle_ttl_s:
                        self._unload(name, f"idle for {idle:.0f}s (timeout {self.idle_ttl_s:.0f}s)", kind="idle")
            # Over the managed budget: shed until we fit.
            while self.used_gb() > self.budget_gb:
                victim = self._pick_victim(list(self.loaded), now)
                if victim is None:
                    if not self._budget_warned:
                        self._budget_warned = True
                        self.emit("warn", None, f"Still over budget ({self.used_gb():.2f} GB): the rest is "
                                                f"pinned, busy or owned by other clients")
                    break
                self._unload(victim, f"memory pressure, {self.used_gb():.2f} GB used > "
                                     f"{self.budget_gb:.2f} GB budget", kind="pressure")
            if self.used_gb() <= self.budget_gb:
                self._budget_warned = False
            # System RAM below reserve: shed one model per tick and re-measure.
            avail, _ = self.system_memory()
            if avail < self.reserve_gb:
                victim = self._pick_victim(list(self.loaded), now)
                if victim:
                    self._unload(victim, f"system RAM low ({avail:.1f} GB available)", kind="pressure")
                elif not self._pressure_warned:
                    self._pressure_warned = True
                    self.emit("warn", None, "System RAM low but every loaded model is pinned or busy")
            else:
                self._pressure_warned = False

    # ------------------------------------------------------------------ introspection
    def snapshot(self, models: list[str] | None = None) -> dict:
        with self.lock:
            now = time.time()
            avail, total = self.system_memory()
            names = list(models) if models else sorted(set(self.loaded) | set(self.stats))
            names += sorted(n for n in self.loaded if n not in names)  # always show what holds memory
            rows = []
            for n in names:
                s = self.stats[n]
                loaded = n in self.loaded
                rows.append({
                    "name": n, "type": self.model_type(n), "loaded": loaded,
                    "est_gb": self.estimate_gb(n),
                    "demand": round(s.demand_at(now, self.half_life_s), 2),
                    "idle_s": round(now - max(s.last_use, s.loaded_at), 1) if loaded else None,
                    "pinned": n in self.pinned, "external": n in self.external, "inflight": s.inflight, "requests": s.requests,
                })
            return {"t": now, "budget_gb": self.budget_gb, "used_gb": round(self.used_gb(), 2),
                    "sys_avail_gb": round(avail, 1), "sys_total_gb": round(total, 1),
                    "reserve_gb": self.reserve_gb, "idle_ttl_s": self.idle_ttl_s, "models": rows}
