"""Rich terminal views: live pipeline + telemetry while running, summary tables after."""

from __future__ import annotations

from typing import Any

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .pipeline import STAGES, Pipeline
from .report import energy_of

STYLE = {
    "pending": ("dim", "·"), "running": ("bold cyan", "▶"), "ok": ("green", "✓"),
    "fallback": ("yellow", "!"), "skipped": ("yellow", "–"), "disabled": ("dim", "–"),
    "error": ("red", "✕"),
}
LABEL = {"fallback": "fell back", "ok": "ok"}


def _f(v: Any, spec: str = ".1f", unit: str = "") -> str:
    return "n/a" if v is None else f"{v:{spec}}{unit}"


def pipeline_row(state: dict[str, Any]) -> Text:
    t = Text()
    t.append("images", style="bold")
    for key, title, device, provider in STAGES:
        st = state[key]
        style, icon = STYLE.get(st["status"], ("", "?"))
        t.append("  →  ", style="dim")
        t.append(f"[{icon} {device}: {title}", style=style)
        t.append(f" · {provider}", style="dim")
        if st.get("wall_s") is not None:
            t.append(f" · {st['wall_s']:.1f}s", style="dim")
        t.append("]", style=style)
    return t


def live_view(p: Pipeline) -> Group:
    s = p.recorder.latest()
    tel = Table.grid(padding=(0, 3))
    for _ in range(6):
        tel.add_column()
    tel.add_row(
        f"NPU {_f(s.get('npu_util_pipeline'), '.0f', '%')} (all {_f(s.get('npu_util'), '.0f', '%')})",
        f"iGPU {_f(s.get('igpu_util_pipeline'), '.0f', '%')} (all {_f(s.get('igpu_util'), '.0f', '%')})",
        f"CPU {_f(s.get('cpu_pct'), '.0f', '%')}",
        f"RSS {_f(s.get('rss_mb'), '.0f', ' MB')}",
        f"Platform {_f(s.get('platform_w'), '.1f', ' W')}",
        f"Package {_f(s.get('package_w'), '.1f', ' W')}",
    )
    parts: list[Any] = [Panel(pipeline_row(p.state), title="Execution pipeline", border_style="cyan"),
                        Panel(tel, title=f"Telemetry · t={_f(s.get('t'), '.1f', 's')}", border_style="dim")]
    if p.llm_text:
        parts.append(Panel(Text(p.llm_text[-1200:]), title="LLM (streaming)", border_style="dim"))
    return Group(*parts)


def summary(r: dict[str, Any]) -> Group:
    st = r["stages"]
    pipe = Text()
    state = {k: {"status": v.get("status", "not_run"), "wall_s": v.get("wall_s")} for k, v in st.items()}
    pipe.append_text(pipeline_row(state))

    perf = Table(title="Performance", header_style="bold")
    for col, just in (("Stage", "left"), ("Status", "left"), ("Ran on", "left"), ("Wall s", "right"),
                      ("Latency", "right"), ("Throughput", "right")):
        perf.add_column(col, justify=just)
    tel_t = Table(title="Telemetry per stage: inference window for NPU/iGPU (util = this pipeline's processes)",
                  header_style="bold")
    for col in ("Stage", "NPU %", "iGPU %", "Peak RSS MB", "Platform W", "Package W", "Energy J", "Above idle J"):
        tel_t.add_column(col, justify="left" if col == "Stage" else "right")
    meters: set[str] = set()
    for key, title, device, _ in STAGES:
        s = st.get(key, {})
        tel = s.get("telemetry_inference") or s.get("telemetry") or {}
        lat = s.get("latency") or {}
        if key == "llm":
            ep = s.get("device") or "n/a"
            thr = _f(s.get("decode_tokens_per_s"), ".1f", " tok/s")
            latency = _f(s["ttft_s"] * 1000 if s.get("ttft_s") else None, ".0f", " ms TTFT")
        else:
            active = s.get("providers_active") or []
            ep = active[0].replace("ExecutionProvider", "") if active else "n/a"
            thr = _f(s.get("throughput_ips"), ".0f", " img/s")
            latency = _f(lat.get("p50_ms"), ".2f", " ms p50")
        style, icon = STYLE.get(s.get("status", ""), ("", "?"))
        perf.add_row(
            device, Text(f"{icon} {LABEL.get(s.get('status'), s.get('status', 'not run'))}", style=style),
            ep, _f(s.get("wall_s"), ".2f"), latency, thr,
        )
        tel_t.add_row(
            device,
            f"{_f(tel.get('npu_util_pipeline_mean'), '.0f')}/{_f(tel.get('npu_util_pipeline_peak'), '.0f')}",
            f"{_f(tel.get('igpu_util_pipeline_mean'), '.0f')}/{_f(tel.get('igpu_util_pipeline_peak'), '.0f')}",
            _f(tel.get("rss_mb_peak"), ".0f"), _f(tel.get("platform_w_mean"), ".1f"),
            _f(tel.get("package_w_mean"), ".1f"), _f(energy_of(tel)[0], ".1f"),
            _f(energy_of(tel)[1], ".1f"),
        )
        meters.add(energy_of(tel)[2])

    notes = []
    for key in ("npu", "igpu", "llm"):
        s = st.get(key, {})
        msg = s.get("error") or s.get("reason") or s.get("fallback_reason")
        if msg:
            notes.append(Text(f"{key.upper()}: {msg}", style="yellow" if s.get("status") != "error" else "red"))
        offload = s.get("npu_offload") or {}
        if offload.get("npu_node_fraction") is not None:
            nodes = ", ".join(f"{k} {v}" for k, v in offload.get("device_nodes", {}).items())
            notes.append(Text(f"NPU offload: {offload['npu_node_fraction']:.1%} of operators on the NPU ({nodes})"))
        if s.get("session_init_s") is not None and key != "llm":
            notes.append(Text(f"{key.upper()} session init / compile: {s['session_init_s']:.1f} s", style="dim"))

    parts: list[Any] = [Panel(pipe, title="Execution pipeline"), perf, tel_t,
                        Text("NPU/iGPU % shown as mean/peak. Energy meter: "
                             + (", ".join(sorted(m for m in meters if m)) or "n/a"), style="dim")]
    xc = r.get("cross_check")
    if xc:
        x = Table(title=f"Cross-check: top-1 agreement {xc['top1_agreement']:.0%}", header_style="bold")
        for col in ("Image", "NPU top-1", "Prob", "iGPU top-1", "Prob", "Match"):
            x.add_column(col)
        for row in xc["rows"]:
            x.add_row(row["image"], row["npu_top1"], f"{row['npu_prob']:.1%}", row["igpu_top1"],
                      f"{row['igpu_prob']:.1%}", Text("✓", style="green") if row["agree"] else Text("✕", style="red"))
        parts.append(x)
    llm = st.get("llm", {})
    if llm.get("text"):
        parts.append(Panel(Text(llm["text"]), title=f"LLM: {llm.get('model')} on {llm.get('device')}"))
    avail = r["telemetry"]["available"]
    parts.append(Text("Telemetry sources: " + (", ".join(k for k, v in avail.items() if v) or "none"), style="dim"))
    parts += notes
    return Group(*parts)
