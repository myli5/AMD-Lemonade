"""llmobs - companion Prometheus exporter for a local Lemonade server.

Lemonade already exposes /metrics (throughput, TTFT, token counters, CPU/RAM/GPU
totals). This process adds what a single "latest value" gauge cannot give you:

  * A measuring reverse proxy (default :13306 -> Lemonade :13305) that records
    latency *distributions* per request: end-to-end duration, time to first
    token, decode and prefill tokens/sec, token counts, errors, in-flight.
  * An optional synthetic probe that sends a tiny streaming request to the
    already-loaded LLM on an interval, so latency stays visible with no traffic.
  * Windows host metrics: per-engine GPU utilization, GPU dedicated/shared
    memory per adapter and per model process, RAM, and CPU/RSS of each Lemonade
    backend process mapped to the model it serves.

Metrics are served on http://127.0.0.1:9877/metrics.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import threading
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field

import psutil
from aiohttp import ClientSession, ClientTimeout, web
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily

try:  # Windows performance counters (GPU engines / GPU memory)
    import win32pdh  # type: ignore
except ImportError:  # pragma: no cover - non-Windows hosts
    win32pdh = None

log = logging.getLogger("llmobs")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    lemonade_url: str = "http://127.0.0.1:13305"
    bind: str = "127.0.0.1"
    metrics_port: int = 9877
    proxy_port: int = 13306
    probe_interval: float = 60.0
    probe_model: str = ""
    probe_max_tokens: int = 32
    sample_interval: float = 5.0
    gpu_luid: str = ""
    process_regex: str = (
        r"(?i)^(llama-server|LemonadeServer|lemonade[\w-]*|koko|whisper[\w-]*|"
        r"sd-server|sd|flm|ryzenai[\w-]*|acestep[\w-]*)(\.exe)?$"
    )

    @classmethod
    def from_env_and_args(cls) -> "Config":
        env = os.environ.get
        p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
        p.add_argument("--lemonade-url", default=env("LEMONADE_URL", cls.lemonade_url))
        p.add_argument("--bind", default=env("LLMOBS_BIND", cls.bind))
        p.add_argument("--metrics-port", type=int, default=int(env("LLMOBS_METRICS_PORT", cls.metrics_port)))
        p.add_argument("--proxy-port", type=int, default=int(env("LLMOBS_PROXY_PORT", cls.proxy_port)),
                       help="0 disables the measuring proxy")
        p.add_argument("--probe-interval", type=float, default=float(env("LLMOBS_PROBE_INTERVAL", cls.probe_interval)),
                       help="seconds between synthetic probe requests; 0 disables")
        p.add_argument("--probe-model", default=env("LLMOBS_PROBE_MODEL", cls.probe_model),
                       help="model to probe; default = the LLM Lemonade already has loaded")
        p.add_argument("--probe-max-tokens", type=int, default=int(env("LLMOBS_PROBE_MAX_TOKENS", cls.probe_max_tokens)))
        p.add_argument("--sample-interval", type=float, default=float(env("LLMOBS_SAMPLE_INTERVAL", cls.sample_interval)))
        p.add_argument("--gpu-luid", default=env("LLMOBS_GPU_LUID", cls.gpu_luid),
                       help="force the 'primary' GPU adapter LUID (e.g. 0x00000000_0x052C193B)")
        p.add_argument("--process-regex", default=env("LLMOBS_PROCESS_REGEX", cls.process_regex))
        p.add_argument("--log-level", default=env("LLMOBS_LOG_LEVEL", "INFO"))
        a = p.parse_args()
        logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        return cls(
            lemonade_url=a.lemonade_url.rstrip("/"), bind=a.bind, metrics_port=a.metrics_port,
            proxy_port=a.proxy_port, probe_interval=a.probe_interval, probe_model=a.probe_model,
            probe_max_tokens=a.probe_max_tokens, sample_interval=a.sample_interval,
            gpu_luid=a.gpu_luid, process_regex=a.process_regex,
        )


# ---------------------------------------------------------------------------
# Request-level metrics (proxy + probe)
# ---------------------------------------------------------------------------

LBL = ["source", "model"]

REQUESTS = Counter("llmobs_requests", "Requests observed.", ["source", "model", "endpoint", "status"])
DURATION = Histogram(
    "llmobs_request_duration_seconds", "End-to-end request latency.", ["source", "model", "endpoint", "stream"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300),
)
TTFT = Histogram(
    "llmobs_time_to_first_token_seconds", "Time from request to first generated token (streaming only).", LBL,
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2.5, 5, 10, 30),
)
DECODE_TPS = Histogram(
    "llmobs_decode_tokens_per_second", "Generation (decode) throughput per request.", LBL,
    buckets=(1, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000),
)
PREFILL_TPS = Histogram(
    "llmobs_prefill_tokens_per_second", "Prompt processing (prefill) throughput per request.", LBL,
    buckets=(10, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000),
)
ITL = Histogram(
    "llmobs_inter_token_latency_seconds", "Mean time between generated tokens per request.", LBL,
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5),
)
PROMPT_TOKENS = Counter("llmobs_prompt_tokens", "Prompt tokens processed.", LBL)
CACHED_TOKENS = Counter("llmobs_cached_prompt_tokens", "Prompt tokens served from the KV/prefix cache.", LBL)
OUTPUT_TOKENS = Counter("llmobs_output_tokens", "Tokens generated.", LBL)
INFLIGHT = Gauge("llmobs_inflight_requests", "Requests currently in flight.", ["source"])
LAST_DECODE_TPS = Gauge("llmobs_last_decode_tokens_per_second", "Decode tokens/sec of the most recent request.", LBL)
LAST_TTFT = Gauge("llmobs_last_time_to_first_token_seconds", "TTFT of the most recent streaming request.", LBL)
PROBE_UP = Gauge("llmobs_probe_success", "1 if the last synthetic probe succeeded, 0 if it failed.")
PROBE_FAILURES = Counter("llmobs_probe_failures", "Synthetic probe attempts that failed.", ["reason"])
PROBE_SKIPPED = Counter("llmobs_probe_skipped", "Probe runs skipped (no LLM loaded or Lemonade busy).", ["reason"])

GENERATIVE = {"chat/completions": "chat", "completions": "completions", "responses": "responses"}
OTHER_ENDPOINTS = {
    "embeddings": "embeddings", "rerank": "rerank", "reranking": "rerank",
    "audio/transcriptions": "transcription", "audio/speech": "speech", "images/generations": "image",
}


def classify(path: str) -> str:
    p = path.rstrip("/")
    for suffix, name in {**GENERATIVE, **OTHER_ENDPOINTS}.items():
        if p.endswith("/" + suffix):
            return name
    return "other"


_MODEL_SAFE = re.compile(r"[^\w.\-:/@]")


def model_label(body: dict | None) -> str:
    m = (body or {}).get("model") or "unknown"
    return _MODEL_SAFE.sub("_", str(m))[:120]


@dataclass
class Measurement:
    """Collects timing for one request while its response streams through."""

    source: str
    model: str
    endpoint: str
    stream: bool
    t0: float = field(default_factory=time.perf_counter)
    t_first: float | None = None
    t_last: float | None = None
    chunks_with_tokens: int = 0
    usage: dict | None = None
    timings: dict | None = None
    _buf: bytes = b""

    # --- streaming (SSE) -------------------------------------------------
    def feed(self, data: bytes) -> None:
        self._buf += data
        *lines, self._buf = self._buf.split(b"\n")
        for line in lines:
            self._line(line.strip())

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            return
        try:
            ev = json.loads(payload)
        except ValueError:
            return
        if not isinstance(ev, dict):
            return
        if ev.get("usage"):
            self.usage = ev["usage"]
        if ev.get("timings"):
            self.timings = ev["timings"]
        if self._has_token(ev):
            now = time.perf_counter()
            if self.t_first is None:
                self.t_first = now
            self.t_last = now
            self.chunks_with_tokens += 1

    @staticmethod
    def _has_token(ev: dict) -> bool:
        if ev.get("type", "").endswith(".delta") and ev.get("delta"):  # Responses API
            return True
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content") or d.get("tool_calls") or ch.get("text"):
                return True
        return False

    # --- non-streaming ---------------------------------------------------
    def full_body(self, data: bytes) -> None:
        try:
            ev = json.loads(data)
        except ValueError:
            return
        if isinstance(ev, dict):
            self.usage = ev.get("usage") or None
            self.timings = ev.get("timings") or None

    # --- finalize --------------------------------------------------------
    def finish(self, status: int) -> None:
        end = time.perf_counter()
        lbl = (self.source, self.model)
        REQUESTS.labels(self.source, self.model, self.endpoint, str(status)).inc()
        DURATION.labels(self.source, self.model, self.endpoint, str(self.stream).lower()).observe(end - self.t0)
        if status >= 400 or self.endpoint not in GENERATIVE.values():
            return

        t = self.timings or {}
        u = self.usage or {}
        prompt_n = u.get("prompt_tokens") or u.get("input_tokens") or t.get("prompt_n")
        out_n = u.get("completion_tokens") or u.get("output_tokens") or t.get("predicted_n") or self.chunks_with_tokens
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or t.get("cache_n")
        if prompt_n:
            PROMPT_TOKENS.labels(*lbl).inc(prompt_n)
        if cached:
            CACHED_TOKENS.labels(*lbl).inc(cached)
        if out_n:
            OUTPUT_TOKENS.labels(*lbl).inc(out_n)

        if self.stream and self.t_first is not None:
            ttft = self.t_first - self.t0
            TTFT.labels(*lbl).observe(ttft)
            LAST_TTFT.labels(*lbl).set(ttft)

        # Decode rate: prefer the backend's own timing, else measure on the wire.
        tps = t.get("predicted_per_second")
        if not tps and self.stream and self.t_first and self.t_last and self.chunks_with_tokens > 1:
            span = self.t_last - self.t_first
            tps = (self.chunks_with_tokens - 1) / span if span > 0 else None
        if not tps and not self.stream and out_n:
            tps = out_n / (end - self.t0)  # end-to-end, includes prefill
        if tps and tps > 0:
            DECODE_TPS.labels(*lbl).observe(tps)
            LAST_DECODE_TPS.labels(*lbl).set(tps)
            ITL.labels(*lbl).observe(1.0 / tps)
        if t.get("prompt_per_second") and (t.get("prompt_n") or 0) > 0:
            PREFILL_TPS.labels(*lbl).observe(t["prompt_per_second"])


HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
    "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding",
}


async def forward(session: ClientSession, cfg: Config, method: str, path_qs: str, headers, body: bytes,
                  source: str, write=None) -> tuple[int, dict, bytes | None]:
    """Send a request upstream, measuring it. If `write` is given the response
    is streamed to it chunk-by-chunk; otherwise the body is returned."""
    endpoint = classify(path_qs.split("?", 1)[0])
    parsed = None
    if body and endpoint != "other":
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
    stream = bool(isinstance(parsed, dict) and parsed.get("stream"))
    m = Measurement(source, model_label(parsed if isinstance(parsed, dict) else None), endpoint, stream)
    fwd_headers = {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}
    fwd_headers["Accept-Encoding"] = "identity"

    INFLIGHT.labels(source).inc()
    status = 599
    try:
        async with session.request(method, cfg.lemonade_url + path_qs, headers=fwd_headers,
                                   data=body or None, allow_redirects=False) as resp:
            status = resp.status
            out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in HOP_BY_HOP}
            is_sse = "text/event-stream" in resp.headers.get("Content-Type", "")
            keep_json = not is_sse and endpoint in GENERATIVE.values()
            result = None
            if write is not None:
                await write(status, out_headers, None)
                parts = []
                async for chunk in resp.content.iter_any():
                    if is_sse:
                        m.feed(chunk)
                    elif keep_json:
                        parts.append(chunk)
                    await write(status, out_headers, chunk)
                if keep_json:
                    m.full_body(b"".join(parts))
            else:
                result = await resp.read()
                if is_sse:
                    m.feed(result + b"\n")
                elif keep_json:
                    m.full_body(result)
            return status, out_headers, result
    finally:
        INFLIGHT.labels(source).dec()
        m.finish(status)


def make_proxy_app(cfg: Config, session_holder: dict) -> web.Application:
    async def handle(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        resp: web.StreamResponse | None = None
        endpoint = classify(request.path)
        needs_buffer = endpoint not in GENERATIVE.values()  # small JSON responses: buffer

        async def write(status, headers, chunk):
            nonlocal resp
            if resp is None:
                resp = web.StreamResponse(status=status, headers=headers)
                await resp.prepare(request)
            if chunk:
                await resp.write(chunk)

        try:
            if needs_buffer:
                status, headers, data = await forward(session_holder["s"], cfg, request.method,
                                                      request.path_qs, request.headers, body, "proxy")
                return web.Response(status=status, headers=headers, body=data)
            await forward(session_holder["s"], cfg, request.method, request.path_qs,
                          request.headers, body, "proxy", write=write)
            if resp is None:
                resp = web.StreamResponse(status=502)
                await resp.prepare(request)
            await resp.write_eof()
            return resp
        except ConnectionResetError:  # client went away mid-stream; nothing to send
            log.debug("client disconnected during %s %s", request.method, request.path)
            return resp if resp is not None else web.Response(status=499)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # upstream unreachable etc.
            log.warning("proxy error on %s %s: %s", request.method, request.path, e)
            if resp is not None:  # headers already sent; just drop the connection
                raise
            return web.json_response({"error": {"message": f"llmobs proxy: upstream error: {e}"}}, status=502)

    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app


# ---------------------------------------------------------------------------
# Lemonade health (model <-> pid map, loaded LLM for the probe)
# ---------------------------------------------------------------------------


def fetch_health(cfg: Config) -> dict:
    try:
        with urllib.request.urlopen(cfg.lemonade_url + "/api/v1/health", timeout=3) as r:
            return json.loads(r.read())
    except Exception as e:
        log.debug("health fetch failed: %s", e)
        return {}


def loaded_models(health: dict) -> list[dict]:
    return [m for m in health.get("all_models_loaded") or [] if isinstance(m, dict)]


async def probe_loop(cfg: Config, session_holder: dict) -> None:
    if cfg.probe_interval <= 0:
        return
    await asyncio.sleep(5)
    while True:
        try:
            health = await asyncio.to_thread(fetch_health, cfg)
            models = loaded_models(health)
            model = cfg.probe_model
            if not model:
                llms = [m for m in models if m.get("type") == "llm" and m.get("model_name")]
                model = llms[0]["model_name"] if llms else ""
            if not model:
                PROBE_SKIPPED.labels("no_llm_loaded").inc()
            elif any(m.get("is_busy") for m in models):
                PROBE_SKIPPED.labels("lemonade_busy").inc()  # don't distort real traffic
            else:
                body = json.dumps({
                    "model": model, "stream": True, "max_tokens": cfg.probe_max_tokens, "temperature": 0,
                    "messages": [{"role": "user", "content": "Count from 1 to 30, separated by spaces."}],
                }).encode()
                status, _, data = await forward(session_holder["s"], cfg, "POST", "/api/v1/chat/completions",
                                                {"Content-Type": "application/json"}, body, "probe")
                PROBE_UP.set(1 if status < 400 else 0)
                if status >= 400:
                    PROBE_FAILURES.labels(f"http_{status}").inc()
                    log.warning("probe got HTTP %s: %s", status, (data or b"")[:300].decode(errors="replace"))
        except Exception as e:
            PROBE_UP.set(0)
            PROBE_FAILURES.labels(type(e).__name__).inc()
            log.warning("probe failed: %r", e)
        await asyncio.sleep(cfg.probe_interval)


# ---------------------------------------------------------------------------
# Host / GPU sampler (background thread) + custom collector
# ---------------------------------------------------------------------------

ENGINE_RE = re.compile(r"pid_(\d+)_luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)_phys_(\d+)_eng_(\d+)_engtype_(.*)")
PROCMEM_RE = re.compile(r"pid_(\d+)_luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)_phys_(\d+)")
ADAPTER_RE = re.compile(r"luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)_phys_(\d+)")
INFERENCE_ENGINES = re.compile(r"^(3D|Compute.*|Copy)$")  # per-process series: skip video/timer/security


class GpuCounters:
    """Windows PDH counters, the same source Task Manager uses."""

    PATHS = {
        "engine": r"\GPU Engine(*)\Utilization Percentage",
        "adapter_dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "adapter_shared": r"\GPU Adapter Memory(*)\Shared Usage",
        "proc_dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
        "proc_shared": r"\GPU Process Memory(*)\Shared Usage",
    }

    def __init__(self) -> None:
        self.ok = False
        if win32pdh is None:
            return
        try:
            self.q = win32pdh.OpenQuery()
            self.c = {k: win32pdh.AddEnglishCounter(self.q, p) for k, p in self.PATHS.items()}
            win32pdh.CollectQueryData(self.q)
            self.ok = True
        except Exception as e:
            log.warning("GPU performance counters unavailable: %s", e)

    def sample(self) -> dict:
        win32pdh.CollectQueryData(self.q)
        out = {}
        for k, h in self.c.items():
            fmt = win32pdh.PDH_FMT_DOUBLE if k == "engine" else win32pdh.PDH_FMT_LARGE
            try:
                out[k] = win32pdh.GetFormattedCounterArray(h, fmt)
            except Exception:  # e.g. no instances yet
                out[k] = {}
        return out


class HostSampler(threading.Thread):
    def __init__(self, cfg: Config) -> None:
        super().__init__(daemon=True, name="host-sampler")
        self.cfg = cfg
        self.proc_re = re.compile(cfg.process_regex)
        self.gpu = GpuCounters()
        self.procs: dict[int, psutil.Process] = {}
        self.lock = threading.Lock()
        self.snapshot: list = []
        psutil.cpu_percent(None)

    def run(self) -> None:
        while True:
            t = time.monotonic()
            try:
                families = self._collect()
                with self.lock:
                    self.snapshot = families
            except Exception:
                log.exception("host sample failed")
            time.sleep(max(0.5, self.cfg.sample_interval - (time.monotonic() - t)))

    # -- helpers ------------------------------------------------------------
    def _watched(self, health: dict) -> dict[int, dict]:
        """pid -> {process, model, model_type} for Lemonade-related processes."""
        by_pid: dict[int, dict] = {}
        for m in loaded_models(health):
            if m.get("pid"):
                by_pid[int(m["pid"])] = {"model": m.get("model_name", ""), "model_type": m.get("type", "")}
        out = {}
        for p in psutil.process_iter(["pid", "name"]):
            name = p.info.get("name") or ""
            pid = p.info["pid"]
            if pid in by_pid or self.proc_re.match(name):
                meta = by_pid.get(pid, {"model": "", "model_type": ""})
                out[pid] = {"process": re.sub(r"(?i)\.exe$", "", name), **meta}
        return out

    def _collect(self) -> list:
        fams = []
        g = lambda name, doc, labels=(): GaugeMetricFamily(name, doc, labels=list(labels))  # noqa: E731

        # Host memory + CPU
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        mem = g("llmobs_host_memory_bytes", "Host RAM.", ["state"])
        mem.add_metric(["total"], vm.total)
        mem.add_metric(["used"], vm.total - vm.available)
        mem.add_metric(["available"], vm.available)
        mem.add_metric(["swap_total"], sw.total)
        mem.add_metric(["swap_used"], sw.used)
        cpu = g("llmobs_host_cpu_percent", "Host CPU utilization.")
        cpu.add_metric([], psutil.cpu_percent(None))
        fams += [mem, cpu]

        # Lemonade processes
        health = fetch_health(self.cfg)
        watched = self._watched(health)
        plbl = ["pid", "process", "model", "model_type"]
        rss = g("llmobs_process_memory_bytes", "Lemonade process memory.", plbl + ["kind"])
        pcpu = g("llmobs_process_cpu_percent", "Lemonade process CPU (100 = one core).", plbl)
        for pid, meta in watched.items():
            proc = self.procs.get(pid)
            try:
                if proc is None:
                    proc = self.procs[pid] = psutil.Process(pid)
                    proc.cpu_percent(None)
                mi = proc.memory_info()
                lv = [str(pid), meta["process"], meta["model"], meta["model_type"]]
                rss.add_metric(lv + ["rss"], mi.rss)
                rss.add_metric(lv + ["private"], getattr(mi, "private", mi.vms))
                pcpu.add_metric(lv, proc.cpu_percent(None))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                self.procs.pop(pid, None)
        for pid in list(self.procs):
            if pid not in watched:
                self.procs.pop(pid, None)
        fams += [rss, pcpu]

        # GPU
        if self.gpu.ok:
            fams += self._gpu_families(self.gpu.sample(), watched, g, plbl)
        return fams

    def _gpu_families(self, s: dict, watched: dict, g, plbl: list) -> list:
        # Engine utilization: sum over processes per physical engine, then the
        # busiest engine of each type (what Task Manager shows per graph).
        per_engine: dict[tuple, float] = defaultdict(float)
        per_proc: dict[tuple, float] = defaultdict(float)
        for inst, val in s["engine"].items():
            mm = ENGINE_RE.match(inst)
            if not mm:
                continue
            pid, luid, phys, eng, etype = int(mm[1]), mm[2], mm[3], mm[4], mm[5]
            per_engine[(luid, phys, eng, etype)] += val
            if pid in watched and INFERENCE_ENGINES.match(etype):
                k = (pid, luid, etype)
                per_proc[k] = max(per_proc[k], val)
        by_type: dict[tuple, float] = defaultdict(float)
        for (luid, _phys, _eng, etype), v in per_engine.items():
            by_type[(luid, etype)] = max(by_type[(luid, etype)], min(v, 100.0))

        # Memory per adapter and per watched process
        adapter_mem: dict[tuple, int] = {}
        for kind in ("dedicated", "shared"):
            for inst, val in s[f"adapter_{kind}"].items():
                mm = ADAPTER_RE.search(inst)
                if mm:
                    adapter_mem[(mm[1], kind)] = adapter_mem.get((mm[1], kind), 0) + int(val)
        proc_mem: dict[tuple, int] = defaultdict(int)
        llm_mem_by_luid: dict[str, int] = defaultdict(int)
        for kind in ("dedicated", "shared"):
            for inst, val in s[f"proc_{kind}"].items():
                mm = PROCMEM_RE.match(inst)
                if mm and int(mm[1]) in watched:
                    proc_mem[(int(mm[1]), kind)] += int(val)
                    llm_mem_by_luid[mm[2]] += int(val)

        # Primary adapter = the one Lemonade's processes use most (or forced).
        luids = {l for (l, _k) in adapter_mem} | {l for (l, _e) in by_type}
        primary = self.cfg.gpu_luid
        if not primary and luids:
            primary = max(luids, key=lambda l: (llm_mem_by_luid.get(l, 0),
                                                adapter_mem.get((l, "dedicated"), 0) + adapter_mem.get((l, "shared"), 0)))

        f_eng = g("llmobs_gpu_engine_utilization_percent", "GPU utilization of the busiest engine of each type.", ["luid", "engtype"])
        f_util = g("llmobs_gpu_utilization_percent", "GPU utilization (busiest engine type), like Task Manager.", ["luid"])
        f_prim = g("llmobs_gpu_primary", "1 for the adapter Lemonade uses (auto-detected or LLMOBS_GPU_LUID).", ["luid"])
        for (luid, etype), v in sorted(by_type.items()):
            f_eng.add_metric([luid, etype], v)
        for luid in sorted(luids):
            f_util.add_metric([luid], max([v for (l, _e), v in by_type.items() if l == luid] or [0.0]))
            f_prim.add_metric([luid], 1.0 if luid == primary else 0.0)
        f_amem = g("llmobs_gpu_adapter_memory_bytes", "GPU memory in use per adapter.", ["luid", "kind"])
        for (luid, kind), v in sorted(adapter_mem.items()):
            f_amem.add_metric([luid, kind], v)

        f_pgpu = g("llmobs_process_gpu_utilization_percent", "GPU engine utilization per Lemonade process.", plbl + ["luid", "engtype"])
        for (pid, luid, etype), v in sorted(per_proc.items()):
            m = watched[pid]
            f_pgpu.add_metric([str(pid), m["process"], m["model"], m["model_type"], luid, etype], v)
        f_pmem = g("llmobs_process_gpu_memory_bytes", "GPU memory per Lemonade process.", plbl + ["kind"])
        for (pid, kind), v in sorted(proc_mem.items()):
            m = watched[pid]
            f_pmem.add_metric([str(pid), m["process"], m["model"], m["model_type"], kind], v)
        return [f_eng, f_util, f_prim, f_amem, f_pgpu, f_pmem]


class SnapshotCollector:
    def __init__(self, sampler: HostSampler) -> None:
        self.sampler = sampler

    def collect(self):
        with self.sampler.lock:
            yield from self.sampler.snapshot


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def amain(cfg: Config) -> None:
    sampler = HostSampler(cfg)
    sampler.start()
    REGISTRY.register(SnapshotCollector(sampler))

    session_holder: dict = {}
    session_holder["s"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10), auto_decompress=False)

    async def metrics(_req):
        return web.Response(body=generate_latest(REGISTRY), headers={"Content-Type": CONTENT_TYPE_LATEST})

    async def healthz(_req):
        return web.json_response({"ok": True, "gpu_counters": sampler.gpu.ok})

    mapp = web.Application()
    mapp.router.add_get("/metrics", metrics)
    mapp.router.add_get("/healthz", healthz)
    runners = []
    r = web.AppRunner(mapp, access_log=None)
    await r.setup()
    await web.TCPSite(r, cfg.bind, cfg.metrics_port).start()
    runners.append(r)
    log.info("metrics on http://%s:%d/metrics", cfg.bind, cfg.metrics_port)

    if cfg.proxy_port:
        pr = web.AppRunner(make_proxy_app(cfg, session_holder), access_log=None)
        await pr.setup()
        await web.TCPSite(pr, cfg.bind, cfg.proxy_port).start()
        runners.append(pr)
        log.info("measuring proxy on http://%s:%d -> %s", cfg.bind, cfg.proxy_port, cfg.lemonade_url)
    if cfg.probe_interval > 0:
        log.info("synthetic probe every %.0fs (model: %s)", cfg.probe_interval, cfg.probe_model or "auto")

    try:
        await probe_loop(cfg, session_holder) if cfg.probe_interval > 0 else await asyncio.Event().wait()
    finally:
        await session_holder["s"].close()
        for r in runners:
            await r.cleanup()


def main() -> None:
    cfg = Config.from_env_and_args()
    try:
        asyncio.run(amain(cfg))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
