"""Generates grafana/dashboards/local-llm-observability.json.

Edit panels here, then run:  .venv\\Scripts\\python grafana\\build_dashboard.py
"""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus-llm"}

# Palette (dark surface): fixed categorical slots + reserved status colors.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef")
GOOD, WARN, SERIOUS, CRIT = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"

_id = 0


def nid():
    global _id
    _id += 1
    return _id


def tgt(expr, legend="", ref="A", instant=False, fmt="time_series"):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "format": fmt}
    if instant:
        t.update(instant=True, range=False)
    return t


def thresholds(*steps):
    """steps: (value, color) with the first value None (base)."""
    return {"mode": "absolute", "steps": [{"value": v, "color": c} for v, c in steps]}


def stat(title, targets, x, y, w=4, h=4, unit="none", decimals=None, th=None, mappings=None,
         text_mode="value", color_mode="background", desc=""):
    defaults = {"unit": unit, "color": {"mode": "thresholds"},
                "thresholds": th or thresholds((None, BLUE)), "mappings": mappings or []}
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "id": nid(), "type": "stat", "title": title, "description": desc, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "colorMode": color_mode, "graphMode": "area" if color_mode == "none" else "none",
                    "textMode": text_mode, "justifyMode": "center", "wideLayout": True},
    }


def ts(title, targets, x, y, w=12, h=8, unit="none", stack=False, fill=10, min_=0, max_=None,
       overrides=None, desc="", single_color=None, decimals=None):
    color = {"mode": "fixed", "fixedColor": single_color} if single_color else {"mode": "palette-classic"}
    defaults = {
        "unit": unit, "min": min_, "color": color,
        "custom": {"drawStyle": "line", "lineWidth": 2, "fillOpacity": fill, "showPoints": "never",
                   "spanNulls": 30000, "gradientMode": "none",
                   "stacking": {"mode": "normal" if stack else "none", "group": "A"},
                   "axisSoftMin": 0, "lineInterpolation": "smooth"},
    }
    if max_ is not None:
        defaults["max"] = max_
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "id": nid(), "type": "timeseries", "title": title, "description": desc, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
        "fieldConfig": {"defaults": defaults, "overrides": overrides or []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
    }


def color_override(name, color):
    return {"matcher": {"id": "byName", "options": name},
            "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]}


def row(title, y):
    return {"id": nid(), "type": "row", "title": title, "collapsed": False,
            "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []}


M = 'model_name=~"$model"'
HM = 'model=~"$model", source=~"$source"'
PRIMARY = "and on (luid) (llmobs_gpu_primary == 1)"
LAT_TH = thresholds((None, GOOD), (0.5, WARN), (1, SERIOUS), (2, CRIT))
PCT_TH = thresholds((None, GOOD), (70, WARN), (85, SERIOUS), (95, CRIT))

panels = []
y = 0

# --- Overview -----------------------------------------------------------------
panels.append(row("Overview", y)); y += 1
panels += [
    stat("Lemonade", [tgt('max(up{job="lemonade"})', instant=True)], 0, y, w=3,
         mappings=[{"type": "value", "options": {"0": {"text": "DOWN", "color": CRIT},
                                                  "1": {"text": "UP", "color": GOOD}}}],
         th=thresholds((None, CRIT), (1, GOOD)), desc="Is Lemonade's /metrics endpoint scrapeable?"),
    stat("Loaded LLM", [tgt('lemonade_model_loaded{type="llm"} == 1', "{{model_name}}", instant=True)],
         3, y, w=5, text_mode="name", color_mode="none",
         desc="LLM currently resident in Lemonade (from lemonade_model_loaded)."),
    stat("Decode speed (last request)",
         [tgt(f'max(lemonade_model_tokens_per_second{{type="llm", {M}}} and on (model_name) (lemonade_model_loaded == 1))',
              instant=True)],
         8, y, unit="suffix: tok/s", decimals=1, color_mode="none",
         desc="Lemonade-reported generation throughput of the most recent request on the loaded LLM."),
    stat("TTFT p95 (5m)", [tgt(f'max(llmobs:ttft_seconds:p95_5m{{model=~"$model"}})', instant=True)],
         12, y, unit="s", decimals=3, th=LAT_TH,
         desc="95th percentile time to first token over 5 minutes (proxy + probe traffic)."),
    stat("GPU utilization", [tgt("llmobs:gpu_utilization_percent:primary", instant=True)],
         16, y, unit="percent", decimals=0, th=PCT_TH,
         desc="Busiest engine on the GPU adapter Lemonade uses (Windows GPU Engine counters)."),
    stat("Host RAM used", [tgt("llmobs:host_memory_used:ratio", instant=True)],
         20, y, unit="percentunit", decimals=0,
         th=thresholds((None, GOOD), (0.8, WARN), (0.9, SERIOUS), (0.95, CRIT))),
]
y += 4

# --- Throughput -----------------------------------------------------------------
panels.append(row("Throughput: tokens/sec", y)); y += 1
panels += [
    ts("Decode tokens/sec",
       [tgt(f'lemonade:decode_tokens_per_second:avg1m{{{M}}}', "{{model_name}} - llama.cpp avg 1m", "A"),
        tgt(f'llmobs:decode_tokens_per_second:p50_5m{{model=~"$model"}}', "{{model}} - per-request p50 5m", "B")],
       0, y, unit="suffix: tok/s", fill=0,
       desc="Generation speed. A = llama.cpp's own counters (only while generating); "
            "B = median of per-request decode rate from the measuring proxy/probe."),
    ts("Token rate (all traffic)",
       [tgt(f'sum(lemonade:output_tokens:rate1m{{{M}}})', "output tokens/s", "A"),
        tgt(f'sum(lemonade:prompt_tokens:rate1m{{{M}}})', "prompt tokens/s", "B")],
       12, y, unit="suffix: tok/s", overrides=[color_override("output tokens/s", BLUE),
                                              color_override("prompt tokens/s", ORANGE)],
       desc="Aggregate tokens processed per second across all requests Lemonade served."),
]
y += 8
panels += [
    ts("Requests/sec by status",
       [tgt(f'sum by (status) (rate(llmobs_requests_total{{{HM}}}[1m]))', "HTTP {{status}}", "A"),
        tgt(f'sum(lemonade:requests:rate1m{{{M}}})', "Lemonade total", "B")],
       0, y, w=8, unit="reqps", fill=0, overrides=[color_override("HTTP 200", BLUE),
                                                  color_override("Lemonade total", VIOLET)]),
    ts("Prefill (prompt) tokens/sec p50",
       [tgt(f'histogram_quantile(0.5, sum by (le, model) (rate(llmobs_prefill_tokens_per_second_bucket{{{HM}}}[5m])))',
            "{{model}}")],
       8, y, w=8, unit="suffix: tok/s", fill=0),
    ts("In-flight requests",
       [tgt(f'sum(lemonade_llamacpp_requests_processing{{{M}}})', "llama.cpp processing", "A"),
        tgt(f'sum(lemonade_llamacpp_requests_deferred{{{M}}})', "llama.cpp queued", "B"),
        tgt('sum(llmobs_inflight_requests{source=~"$source"})', "via llmobs", "C")],
       16, y, w=8, unit="none", decimals=0, fill=0,
       overrides=[color_override("llama.cpp processing", BLUE), color_override("llama.cpp queued", SERIOUS),
                  color_override("via llmobs", AQUA)]),
]
y += 8

# --- Latency --------------------------------------------------------------------
panels.append(row("Latency", y)); y += 1


def pct(metric, q, by="model", extra=""):
    return f'histogram_quantile({q}, sum by (le, {by}) (rate({metric}_bucket{{{HM}{extra}}}[$__rate_interval])))'


lat_over = [color_override("p50", BLUE), color_override("p95", ORANGE), color_override("p99", MAGENTA)]
panels += [
    ts("Time to first token",
       [tgt(f"max({pct('llmobs_time_to_first_token_seconds', q)})", f"p{int(q * 100)}", r)
        for q, r in ((0.5, "A"), (0.95, "B"), (0.99, "C"))],
       0, y, w=8, unit="s", fill=0, overrides=lat_over,
       desc="Request sent -> first generated token, streaming requests only."),
    ts("End-to-end request latency (chat)",
       [tgt(f"max({pct('llmobs_request_duration_seconds', q, extra=', endpoint=\"chat\"')})", f"p{int(q * 100)}", r)
        for q, r in ((0.5, "A"), (0.95, "B"), (0.99, "C"))],
       8, y, w=8, unit="s", fill=0, overrides=lat_over),
    {
        "id": nid(), "type": "heatmap", "title": "TTFT distribution", "datasource": DS,
        "gridPos": {"x": 16, "y": y, "w": 8, "h": 8},
        "targets": [tgt(f'sum by (le) (increase(llmobs_time_to_first_token_seconds_bucket{{{HM}}}[$__rate_interval]))',
                        "{{le}}", fmt="heatmap")],
        "options": {"calculate": False, "yAxis": {"unit": "s"}, "cellGap": 2,
                    "color": {"mode": "scheme", "scheme": "Blues", "steps": 64, "exponent": 0.5, "fill": BLUE},
                    "filterValues": {"le": 1e-9}, "tooltip": {"mode": "single", "yHistogram": True},
                    "legend": {"show": True}, "rowsFrame": {"layout": "auto"}},
        "fieldConfig": {"defaults": {}, "overrides": []},
    },
]
y += 8
panels += [
    ts("Inter-token latency p50 / p95",
       [tgt(f"max({pct('llmobs_inter_token_latency_seconds', 0.5)})", "p50", "A"),
        tgt(f"max({pct('llmobs_inter_token_latency_seconds', 0.95)})", "p95", "B")],
       0, y, w=8, unit="s", fill=0, overrides=lat_over,
       desc="Mean gap between tokens within a request (1 / decode rate)."),
    ts("TTFT by model (p95)",
       [tgt(pct("llmobs_time_to_first_token_seconds", 0.95), "{{model}}")],
       8, y, w=8, unit="s", fill=0),
    ts("Last request (Lemonade-reported TTFT)",
       [tgt(f'lemonade_model_time_to_first_token_seconds{{type="llm", {M}}} and on (model_name) (lemonade_model_loaded == 1)',
            "{{model_name}}")],
       16, y, w=8, unit="s", fill=0, single_color=BLUE,
       desc="Lemonade's own gauge: TTFT of the most recent request, any client (not only via the proxy)."),
]
y += 8

# --- GPU ------------------------------------------------------------------------
panels.append(row("GPU", y)); y += 1
panels += [
    ts("GPU engine utilization (primary adapter)",
       [tgt(f'llmobs_gpu_engine_utilization_percent{{engtype=~"3D|Compute.*|Copy"}} {PRIMARY}', "{{engtype}}", "A"),
        tgt("lemonade_gpu_usage_percent", "Lemonade-reported", "B")],
       0, y, w=12, unit="percent", max_=100, fill=0,
       overrides=[color_override("Lemonade-reported", VIOLET)],
       desc="Per-engine-type utilization from Windows GPU Engine counters. LLM inference on Vulkan/ROCm "
            "shows up mostly as Compute or 3D."),
    ts("GPU utilization by model process",
       [tgt('max by (model, process) (llmobs_process_gpu_utilization_percent{engtype=~"3D|Compute.*"})',
            "{{model}} ({{process}})")],
       12, y, w=12, unit="percent", max_=100, fill=0),
]
y += 8
panels += [
    ts("GPU memory (primary adapter)",
       [tgt(f'llmobs_gpu_adapter_memory_bytes {PRIMARY}', "{{kind}}", "A")],
       0, y, w=8, unit="bytes", stack=True, fill=40,
       overrides=[color_override("dedicated", BLUE), color_override("shared", AQUA)],
       desc="On an iGPU (unified memory) most model weights live in 'shared' GPU memory."),
    ts("GPU memory by model",
       [tgt('sum by (model, process) (llmobs_process_gpu_memory_bytes)', "{{model}} ({{process}})")],
       8, y, w=8, unit="bytes", stack=True, fill=40),
    ts("Lemonade-reported VRAM",
       [tgt("lemonade_vram_used_gb * 1024 * 1024 * 1024", "VRAM used", "A")],
       16, y, w=4, unit="bytes", single_color=BLUE, fill=20),
    ts("NPU utilization",
       [tgt("lemonade_npu_usage_percent", "NPU")],
       20, y, w=4, unit="percent", max_=100, single_color=VIOLET, fill=20),
]
y += 8

# --- Memory & CPU ---------------------------------------------------------------
panels.append(row("Memory & CPU", y)); y += 1
panels += [
    ts("Host RAM",
       [tgt('llmobs_host_memory_bytes{state="used"}', "used", "A"),
        tgt('llmobs_host_memory_bytes{state="total"}', "total", "B"),
        tgt('llmobs_host_memory_bytes{state="swap_used"}', "swap used", "C")],
       0, y, w=8, unit="bytes", fill=0,
       overrides=[color_override("used", BLUE), color_override("total", "#9c9c9c"),
                  color_override("swap used", SERIOUS)]),
    ts("RAM by model process (private bytes)",
       [tgt('sum by (model, process) (llmobs_process_memory_bytes{kind="private"})', "{{process}} {{model}}")],
       8, y, w=8, unit="bytes", stack=True, fill=40),
    ts("CPU",
       [tgt("llmobs_host_cpu_percent", "host CPU", "A")],
       16, y, w=8, unit="percent", max_=100, single_color=BLUE, fill=10),
]
y += 8

# --- Models table & alerts --------------------------------------------------------
panels.append(row("Models & alerts", y)); y += 1


def tq(expr, ref):
    return tgt(f"max by (model_name) ({expr})", ref=ref, instant=True, fmt="table")


def model_mem(metric, extra=""):
    return f'label_replace(sum by (model) ({metric}{{model!=""{extra}}}), "model_name", "$1", "model", "(.+)")'


col = lambda name, unit=None, dec=None: {  # noqa: E731
    "matcher": {"id": "byName", "options": name},
    "properties": [p for p in ([{"id": "unit", "value": unit}] if unit else [])
                   + ([{"id": "decimals", "value": dec}] if dec is not None else [])]}
panels.append({
    "id": nid(), "type": "table", "title": "Models", "datasource": DS,
    "gridPos": {"x": 0, "y": y, "w": 24, "h": 9},
    "targets": [
        tq("lemonade_model_loaded", "A"), tq("lemonade_model_tokens_per_second", "B"),
        tq("lemonade_model_time_to_first_token_seconds", "C"), tq("lemonade_model_requests_total", "D"),
        tq("lemonade_model_output_tokens_total", "E"),
        tq(model_mem("llmobs_process_memory_bytes", ', kind="private"'), "F"),
        tq(model_mem("llmobs_process_gpu_memory_bytes"), "G"),
    ],
    "transformations": [
        {"id": "merge", "options": {}},
        {"id": "organize", "options": {
            "excludeByName": {"Time": True},
            "renameByName": {"model_name": "Model", "Value #A": "Loaded", "Value #B": "Last tok/s",
                             "Value #C": "Last TTFT", "Value #D": "Requests", "Value #E": "Output tokens",
                             "Value #F": "RAM (private)", "Value #G": "GPU memory"}}},
        {"id": "sortBy", "options": {"sort": [{"field": "Loaded", "desc": True}]}},
    ],
    "fieldConfig": {
        "defaults": {"custom": {"align": "auto", "cellOptions": {"type": "auto"}}},
        "overrides": [
            {"matcher": {"id": "byName", "options": "Loaded"},
             "properties": [{"id": "mappings", "value": [{"type": "value", "options": {
                 "0": {"text": "no", "color": "#9c9c9c"}, "1": {"text": "loaded", "color": GOOD}}}]},
                 {"id": "custom.cellOptions", "value": {"type": "color-text"}}]},
            col("Last tok/s", "suffix: tok/s", 1), col("Last TTFT", "s", 3), col("Requests", "short", 0),
            col("Output tokens", "short", 0), col("RAM (private)", "bytes", 1), col("GPU memory", "bytes", 1),
        ]},
    "options": {"showHeader": True, "footer": {"show": False}},
})
panels.append({
    "id": nid(), "type": "table", "title": "Firing alerts (Prometheus rules)", "datasource": DS,
    "gridPos": {"x": 0, "y": y + 9, "w": 24, "h": 5},
    "targets": [tgt('ALERTS{alertstate="firing"}', ref="A", instant=True, fmt="table")],
    "transformations": [{"id": "organize", "options": {
        "excludeByName": {"Time": True, "Value": True, "__name__": True, "alertstate": True},
        "indexByName": {"alertname": 0, "severity": 1}}}],
    "fieldConfig": {"defaults": {"noValue": "No alerts firing"}, "overrides": []},
    "options": {"showHeader": True, "footer": {"show": False}},
})
for p in panels:
    if p["title"] == "NPU utilization":
        p["fieldConfig"]["defaults"]["noValue"] = "idle / not reported"

dashboard = {
    "uid": "local-llm-observability",
    "title": "Local LLM Observability (Lemonade)",
    "tags": ["llm", "lemonade", "gpu"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "editable": True,
    "refresh": "5s", "time": {"from": "now-30m", "to": "now"},
    "graphTooltip": 1,
    "templating": {"list": [
        {"name": "model", "label": "Model", "type": "query", "datasource": DS,
         "query": {"query": "label_values(lemonade_model_info, model_name)", "refId": "model"},
         "definition": "label_values(lemonade_model_info, model_name)",
         "includeAll": True, "multi": True, "allValue": ".*", "refresh": 2, "sort": 1,
         "current": {"selected": True, "text": ["All"], "value": ["$__all"]}},
        {"name": "source", "label": "Traffic", "type": "custom", "query": "proxy,probe",
         "includeAll": True, "multi": True, "allValue": ".*",
         "current": {"selected": True, "text": ["All"], "value": ["$__all"]},
         "options": [], "description": "proxy = real requests through :13306, probe = synthetic"},
    ]},
    "annotations": {"list": []},
    "panels": panels,
}

out = Path(__file__).parent / "dashboards" / "local-llm-observability.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
print(f"wrote {out} ({len(panels)} panels)")

