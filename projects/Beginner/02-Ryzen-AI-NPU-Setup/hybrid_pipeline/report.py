"""Self-contained HTML report: pipeline diagram, KPIs, telemetry charts, tables.

No external JS/CSS. Charts are inline SVG with a synchronised hover crosshair.
Colours follow a validated categorical palette (slot 1 blue, slot 2 orange) with
selected dark-mode steps; stage windows are neutral bands labelled in text.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

W, H = 960, 150
ML, MR, MT, MB = 52, 110, 22, 24  # margins: right side holds direct labels

STATUS = {
    "ok": ("good", "✓", "ran on target device"),
    "fallback": ("serious", "!", "fell back"),
    "skipped": ("warning", "–", "skipped"),
    "disabled": ("neutral", "–", "disabled"),
    "error": ("critical", "✕", "error"),
    "not_run": ("neutral", "–", "not run"),
}


def esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def fmt(v: Any, spec: str = ".1f", unit: str = "") -> str:
    if v is None:
        return '<span class="na">n/a</span>'
    try:
        return f"{v:{spec}}{unit}"
    except (TypeError, ValueError):
        return esc(v)


def _nice_max(v: float) -> float:
    if v <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(v))
    for step in (1, 2, 2.5, 5, 10):
        if v <= step * mag:
            return step * mag
    return 10 * mag


# --------------------------------------------------------------------------- charts

def line_chart(chart_id: str, title: str, unit: str, series: list[tuple[str, str, str]],
               samples: list[dict], windows: list[dict], t_max: float,
               y_max: float | None = None) -> str:
    """series: (key, label, css-var). Returns an SVG figure (or a note if no data)."""
    present = [s for s in series if any(p.get(s[0]) is not None for p in samples)]
    if not present:
        return (f'<figure class="chart"><figcaption>{esc(title)}</figcaption>'
                f'<p class="na">No data: this counter is not available on this machine.</p></figure>')
    vmax = max((p[s[0]] for s in present for p in samples if p.get(s[0]) is not None), default=1)
    ymax = y_max or _nice_max(vmax * 1.1)
    pw, ph = W - ML - MR, H - MT - MB
    x = lambda t: ML + (t / t_max) * pw if t_max else ML  # noqa: E731
    y = lambda v: MT + ph - (min(v, ymax) / ymax) * ph  # noqa: E731

    parts = [f'<svg viewBox="0 0 {W} {H}" class="plot" data-chart="{chart_id}" role="img" '
             f'aria-label="{esc(title)} over time">']
    # stage bands (neutral) + labels
    for i, w in enumerate(windows):
        x0, x1 = x(w["start"]), x(w["end"])
        # alternate two neutral tints + a 2px surface gap so adjacent stages stay distinct
        parts.append(f'<rect class="band{" alt" if i % 2 else ""}" x="{x0 + 1:.1f}" y="{MT}" '
                     f'width="{max(1, x1 - x0 - 2):.1f}" height="{ph}"/>')
        parts.append(f'<text class="band-label" x="{(x0 + x1) / 2:.1f}" y="{MT - 6}" '
                     f'text-anchor="middle">{esc(w["label"])}</text>')
    # grid + axis
    for frac in (0, 0.5, 1):
        gy = MT + ph - frac * ph
        cls = "axis" if frac == 0 else "grid"
        parts.append(f'<line class="{cls}" x1="{ML}" x2="{W - MR}" y1="{gy:.1f}" y2="{gy:.1f}"/>')
        parts.append(f'<text class="tick" x="{ML - 6}" y="{gy + 4:.1f}" text-anchor="end">{ymax * frac:g}</text>')
    for i in range(6):
        t = t_max * i / 5
        parts.append(f'<text class="tick" x="{x(t):.1f}" y="{H - 6}" text-anchor="middle">{t:.0f}s</text>')
    # series + direct labels at the line end (labels nudged apart so they never overlap)
    labels = []
    for key, label, var in present:
        pts = [(p["t"], p[key]) for p in samples if p.get(key) is not None]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x(t):.1f},{y(v):.1f}" for i, (t, v) in enumerate(pts))
        parts.append(f'<path class="line" d="{d}" style="stroke:var({var})"/>')
        lt, lv = pts[-1]
        parts.append(f'<circle cx="{x(lt):.1f}" cy="{y(lv):.1f}" r="3" style="fill:var({var})" class="end"/>')
        labels.append([y(lv) + 4, label])
    labels.sort()
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + 14)
    overflow = labels[-1][0] - (MT + ph + 4) if labels else 0
    for lab in labels:
        ly = lab[0] - max(0, overflow)
        parts.append(f'<text class="dlabel" x="{W - MR + 8}" y="{ly:.1f}">{esc(lab[1])}</text>')
    parts.append(f'<line class="cross" x1="0" x2="0" y1="{MT}" y2="{MT + ph}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{ML}" y="{MT}" width="{pw}" height="{ph}"/>')
    parts.append("</svg>")
    legend = ""
    if len(present) >= 2:
        legend = '<div class="legend">' + "".join(
            f'<span><i style="background:var({var})"></i>{esc(label)}</span>' for _, label, var in present
        ) + "</div>"
    meta = json.dumps({"keys": [[k, l] for k, l, _ in present], "unit": unit})
    return (f'<figure class="chart" data-meta=\'{esc(meta)}\'><figcaption>{esc(title)} '
            f'<span class="unit">({esc(unit)})</span></figcaption>{legend}{"".join(parts)}'
            f'<div class="tip" hidden></div></figure>')


# --------------------------------------------------------------------------- pieces

def badge(status: str) -> str:
    role, icon, label = STATUS.get(status, ("neutral", "?", status))
    return f'<span class="badge {role}"><b>{icon}</b> {esc(label)}</span>'


def stage_cards(r: dict) -> str:
    s = r["stages"]
    npu, igpu, llm = s.get("npu", {}), s.get("igpu", {}), s.get("llm", {})
    n_img = len(npu.get("predictions") or igpu.get("predictions") or [])

    def ep(st):
        active = st.get("providers_active") or []
        return active[0].replace("ExecutionProvider", " EP") if active else "n/a"

    def card(title, device, st, rows):
        body = "".join(f"<div><dt>{esc(k)}</dt><dd>{v}</dd></div>" for k, v in rows)
        reason = st.get("error") or st.get("reason") or st.get("fallback_reason")
        note = f'<p class="note">{esc(reason)}</p>' if reason else ""
        return (f'<div class="stage"><div class="stage-head"><span class="dev">{esc(device)}</span>'
                f'{badge(st.get("status", "not_run"))}</div><h3>{esc(title)}</h3><dl>{body}</dl>{note}</div>')

    lat = lambda st: (st.get("latency") or {}).get("p50_ms")  # noqa: E731
    cards = [
        f'<div class="stage src"><div class="stage-head"><span class="dev">Input</span></div>'
        f'<h3>{n_img} image{"s" if n_img != 1 else ""}</h3><dl><div><dt>Preprocess</dt>'
        f'<dd>{fmt((npu.get("preprocess") or {}).get("mean_ms"), ".1f", " ms")}</dd></div></dl></div>',
        card("Vision classification", "NPU", npu, [
            ("Provider", esc(ep(npu))),
            ("Latency p50", fmt(lat(npu), ".2f", " ms")),
            ("Throughput", fmt(npu.get("throughput_ips"), ".0f", " img/s")),
            ("NPU offload", fmt(((npu.get("npu_offload") or {}).get("npu_node_fraction")), ".1%")),
        ]),
        card("Cross-check + batch", "iGPU", igpu, [
            ("Provider", esc(ep(igpu))),
            ("Batch latency p50", fmt(lat(igpu), ".2f", " ms")),
            ("Throughput", fmt(igpu.get("throughput_ips"), ".0f", " img/s")),
            ("Batch size", fmt(igpu.get("batch_size"), "d")),
        ]),
        card("Reasoning (LLM)", "Lemonade", llm, [
            ("Model", esc(llm.get("model") or "n/a")),
            ("Runs on", esc(llm.get("device") or "n/a")),
            ("TTFT", fmt(llm.get("ttft_s"), ".2f", " s")),
            ("Decode", fmt(llm.get("decode_tokens_per_s"), ".1f", " tok/s")),
        ]),
    ]
    return '<div class="flow">' + '<span class="arrow" aria-hidden="true">→</span>'.join(cards) + "</div>"


def energy_of(t: dict) -> tuple[float | None, float | None, str]:
    """(energy J, above-idle J, meter): platform meter if it reported, else SoC package (RAPL)."""
    for key, label in (("platform", "platform"), ("package", "SoC package")):
        if t.get(f"{key}_energy_j") is not None:
            return t[f"{key}_energy_j"], t.get(f"{key}_energy_above_idle_j"), label
    return None, None, ""


def kpis(r: dict) -> str:
    s = r["stages"]
    energy, have_energy, meters = 0.0, False, set()
    for st in s.values():
        e, _, meter = energy_of(st.get("telemetry") or {})
        if e is not None:
            energy += e
            have_energy = True
            meters.add(meter)
    energy_label = f"Energy ({', '.join(sorted(meters))})" if meters else "Energy"
    tiles = [
        ("End-to-end", fmt(r.get("end_to_end_s"), ".2f", " s")),
        ("NPU latency p50", fmt((s["npu"].get("latency") or {}).get("p50_ms"), ".2f", " ms")),
        ("iGPU throughput", fmt(s["igpu"].get("throughput_ips"), ".0f", " img/s")),
        ("LLM decode", fmt(s["llm"].get("decode_tokens_per_s"), ".1f", " tok/s")),
        (energy_label, fmt(energy if have_energy else None, ".0f", " J")),
    ]
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="kl">{esc(k)}</div><div class="kval">{v}</div></div>' for k, v in tiles
    ) + "</div>"


def stage_table(r: dict) -> str:
    rows = []
    for key, name in (("npu", "NPU vision"), ("igpu", "iGPU batch"), ("llm", "LLM")):
        st = r["stages"].get(key, {})
        t = st.get("telemetry_inference") or st.get("telemetry") or {}
        lat = st.get("latency") or {}
        rows.append(
            "<tr>"
            f"<th>{esc(name)}</th><td>{badge(st.get('status', 'not_run'))}</td>"
            f"<td>{fmt(st.get('wall_s'), '.2f')}</td>"
            f"<td>{fmt(st.get('session_init_s'), '.2f')}</td>"
            f"<td>{fmt(lat.get('mean_ms'), '.2f')}</td><td>{fmt(lat.get('p50_ms'), '.2f')}</td>"
            f"<td>{fmt(lat.get('p90_ms'), '.2f')}</td><td>{fmt(lat.get('p99_ms'), '.2f')}</td>"
            f"<td>{fmt(t.get('npu_util_pipeline_mean'), '.0f')} / {fmt(t.get('npu_util_pipeline_peak'), '.0f')}</td>"
            f"<td>{fmt(t.get('igpu_util_pipeline_mean'), '.0f')} / {fmt(t.get('igpu_util_pipeline_peak'), '.0f')}</td>"
            f"<td>{fmt(t.get('rss_mb_peak'), '.0f')}</td>"
            f"<td>{fmt(t.get('platform_w_mean'), '.1f')}</td>"
            f"<td>{fmt(t.get('package_w_mean'), '.1f')}</td>"
            f"<td>{fmt(energy_of(t)[0], '.1f')}</td>"
            f"<td>{fmt(energy_of(t)[1], '.1f')}</td><td>{esc(energy_of(t)[2]) or fmt(None)}</td>"
            "</tr>"
        )
    head = ("<tr><th>Stage <span class='unit'>(NPU/iGPU: inference window)</span></th><th>Status</th><th>Wall s</th><th>Init s</th><th>Mean ms</th>"
            "<th>p50 ms</th><th>p90 ms</th><th>p99 ms</th><th>NPU % mean/peak</th>"
            "<th>iGPU % mean/peak</th><th>Peak RSS MB</th><th>Platform W</th><th>Package W</th>"
            "<th>Energy J</th><th>Above idle J</th><th>Meter</th></tr>")
    return f'<div class="scroll"><table class="num">{head}{"".join(rows)}</table></div>'


def predictions_table(r: dict) -> str:
    xc = r.get("cross_check")
    if xc:
        agree = '<span class="badge good"><b>✓</b> agree</span>'
        differ = '<span class="badge critical"><b>✕</b> differ</span>'
        rows = "".join(
            f"<tr><td>{esc(x['image'])}</td><td>{esc(x['npu_top1'])}</td><td>{x['npu_prob']:.1%}</td>"
            f"<td>{esc(x['igpu_top1'])}</td><td>{x['igpu_prob']:.1%}</td>"
            f"<td>{agree if x['agree'] else differ}</td></tr>"
            for x in xc["rows"]
        )
        caption = (f"Top-1 agreement {xc['top1_agreement']:.0%} over {xc['images']} images"
                   + ("" if xc["same_model"] else " (different models on each device)"))
        return (f'<p class="sub">{esc(caption)}</p><div class="scroll"><table class="num">'
                "<tr><th>Image</th><th>NPU top-1</th><th>Prob</th><th>iGPU top-1</th><th>Prob</th><th>Match</th></tr>"
                f"{rows}</table></div>")
    for key in ("npu", "igpu"):
        preds = r["stages"].get(key, {}).get("predictions")
        if preds:
            rows = "".join(
                f"<tr><td>{esc(p['image'])}</td><td>{esc(p['top'][0]['label'])}</td>"
                f"<td>{p['top'][0]['prob']:.1%}</td></tr>" for p in preds
            )
            return (f'<div class="scroll"><table class="num"><tr><th>Image</th><th>{key.upper()} top-1</th>'
                    f"<th>Prob</th></tr>{rows}</table></div>")
    return '<p class="na">No predictions.</p>'


def device_block(r: dict) -> str:
    d = r.get("devices", {})
    ort = d.get("onnxruntime", {})
    lem = d.get("lemonade") or {}
    t = r.get("telemetry", {})
    avail = t.get("available", {})
    items = [
        ("CPU", esc(d.get("cpu"))),
        ("GPU", esc(", ".join(d.get("gpus") or []) or "n/a")),
        ("NPU device", esc(", ".join(d.get("npus") or []) or "not reported by PnP")),
        ("Ryzen AI SW", esc(d.get("ryzen_ai_install") or "not installed")),
    ]
    for k, v in ort.items():
        items.append((f"onnxruntime ({k})", esc(f"{v.get('version', '?')}: {', '.join(v.get('providers') or []) or v.get('error', '')}")))
    items.append(("Lemonade", esc(f"{lem.get('base_url', '')}: " + ("reachable" if lem.get("reachable") else "not reachable"))))
    items.append(("Telemetry", esc(", ".join(k for k, v in avail.items() if v) or "none")))
    return "<dl class='kv'>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in items) + "</dl>"


CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666;
--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--series-1:#257de0;--series-2:#f47230;
--band:rgba(11,11,11,.05);--band-alt:rgba(11,11,11,.09);--good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;--good-text:#006c10}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--border:rgba(255,255,255,.10);--series-1:#338ced;--series-2:#e76624;--band:rgba(255,255,255,.05);--band-alt:rgba(255,255,255,.10);--good-text:#53c556}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--series-1:#338ced;
--series-2:#e76624;--band:rgba(255,255,255,.05);--band-alt:rgba(255,255,255,.10);--good-text:#53c556}
*{box-sizing:border-box}body{margin:0}
.viz-root{font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--page);color:var(--text-primary);
min-height:100vh;padding:28px clamp(16px,4vw,48px)}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 10px}h3{font-size:15px;margin:6px 0 8px}
.sub,.unit,.note,.na,dt,.kl{color:var(--text-secondary)}.sub{margin:0}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.flow{display:flex;align-items:stretch;gap:8px;flex-wrap:wrap}
.stage{flex:1 1 200px;background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.stage.src{flex:0 1 170px}.stage.src dd{white-space:nowrap}.stage-head{display:flex;justify-content:space-between;align-items:center;gap:8px}
.dev{font-size:12px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--text-secondary)}
.arrow{align-self:center;color:var(--text-secondary);font-size:20px}
.stage dl{margin:0;display:grid;gap:3px}.stage dl div{display:flex;justify-content:space-between;gap:10px}
.stage dd{margin:0;font-variant-numeric:tabular-nums;text-align:right;overflow-wrap:anywhere}
.note{font-size:12px;margin:8px 0 0;overflow-wrap:anywhere}
.badge{display:inline-flex;gap:4px;align-items:center;font-size:12px;padding:1px 8px;border-radius:999px;
border:1px solid var(--border);white-space:nowrap}
.badge b{display:inline-grid;place-items:center;width:15px;height:15px;border-radius:50%;font-size:10px;color:#fff}
.badge.good b{background:var(--good)}.badge.warning b{background:var(--warning);color:#0b0b0b}
.badge.serious b{background:var(--serious)}.badge.critical b{background:var(--critical)}.badge.neutral b{background:var(--axis)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:18px 0 0}
.kpi{background:var(--surface-1);border:1px solid var(--border);border-radius:12px;padding:12px 16px}
.kval{font-size:24px;font-weight:600;margin-top:2px}.kl{font-size:12px}
.charts{display:grid;gap:12px}.chart{margin:0;background:var(--surface-1);border:1px solid var(--border);
border-radius:12px;padding:12px 14px;position:relative}
figcaption{font-weight:600;font-size:13px}.legend{display:flex;gap:14px;font-size:12px;color:var(--text-secondary);margin:4px 0 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
svg.plot{width:100%;height:auto;display:block;overflow:visible}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--axis);stroke-width:1}
.tick{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
.band{fill:var(--band)}.band.alt{fill:var(--band-alt)}.band-label{fill:var(--text-secondary);font-size:11px}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.end{stroke:var(--surface-1);stroke-width:2}.dlabel{fill:var(--text-primary);font-size:12px}
.cross{stroke:var(--text-secondary);stroke-width:1;stroke-dasharray:3 3}.hit{fill:transparent;cursor:crosshair}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;
padding:6px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.12);white-space:nowrap;font-variant-numeric:tabular-nums}
.tip i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:5px}
table{border-collapse:collapse;width:100%;background:var(--surface-1);font-size:13px}
th,td{padding:6px 10px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}
table.num td{font-variant-numeric:tabular-nums}.scroll{overflow-x:auto;border:1px solid var(--border);border-radius:12px}
dl.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:6px 20px;margin:0}
dl.kv dd{margin:0;overflow-wrap:anywhere}dl.kv dt{font-size:12px}
pre.llm{white-space:pre-wrap;margin:0;font:13px/1.5 ui-monospace,Consolas,monospace}
@media (forced-colors:active){.line{stroke:CanvasText!important}}
"""

JS = """
const S=window.__SAMPLES__,TM=window.__TMAX__;
const ML=%d,MR=%d,W=%d;
document.querySelectorAll('figure.chart[data-meta]').forEach(fig=>{
  const meta=JSON.parse(fig.dataset.meta),svg=fig.querySelector('svg'),tip=fig.querySelector('.tip');
  const hit=svg.querySelector('.hit');
  const colors=[...svg.querySelectorAll('path.line')].map(p=>p.style.stroke);
  hit.addEventListener('mousemove',e=>{
    const r=svg.getBoundingClientRect(),sx=(e.clientX-r.left)*W/r.width;
    const t=Math.max(0,Math.min(TM,(sx-ML)/(W-ML-MR)*TM));
    let best=S[0];for(const s of S){if(Math.abs(s.t-t)<Math.abs(best.t-t))best=s}
    const bx=ML+(best.t/TM)*(W-ML-MR);
    document.querySelectorAll('line.cross').forEach(c=>{c.setAttribute('x1',bx);c.setAttribute('x2',bx);c.setAttribute('visibility','visible')});
    tip.innerHTML='<b>'+best.t.toFixed(1)+' s</b><br>'+meta.keys.map((k,i)=>'<i style="background:'+colors[i]+'"></i>'+k[1]+': '+(best[k[0]]==null?'n/a':best[k[0]].toFixed(1)+' '+meta.unit)).join('<br>');
    tip.hidden=false;const fr=fig.getBoundingClientRect();
    let left=e.clientX-fr.left+14;if(left>fr.width-tip.offsetWidth-8)left=e.clientX-fr.left-tip.offsetWidth-14;
    tip.style.left=left+'px';tip.style.top=(e.clientY-fr.top+10)+'px';
  });
  hit.addEventListener('mouseleave',()=>{tip.hidden=true;document.querySelectorAll('line.cross').forEach(c=>c.setAttribute('visibility','hidden'))});
});
""" % (ML, MR, W)


def render_html(r: dict) -> str:
    t = r.get("telemetry", {})
    samples = t.get("samples") or [{"t": 0}]
    t_max = max(s["t"] for s in samples) or 1.0
    names = {"npu": "NPU vision", "igpu": "iGPU batch", "llm": "LLM"}
    windows = []
    for k, st in r["stages"].items():
        if not st.get("window"):
            continue
        pw = st.get("phase_windows") or {}
        if pw.get("compile") and pw.get("inference") and pw["compile"]["end"] - pw["compile"]["start"] > 1.0:
            short = names[k].split()[0]
            windows.append({"label": f"{short} compile", **st["window"], "end": pw["compile"]["end"]})
            windows.append({"label": f"{short} inference", "start": pw["compile"]["end"], "end": st["window"]["end"]})
        else:
            windows.append({"label": names[k], **st["window"]})
    charts = "".join([
        line_chart("npu", "NPU utilisation", "%", [("npu_util_pipeline", "This pipeline", "--series-1"),
                                                   ("npu_util", "All processes", "--series-2")],
                   samples, windows, t_max, 100),
        line_chart("igpu", "iGPU utilisation", "%", [("igpu_util_pipeline", "This pipeline", "--series-1"),
                                                     ("igpu_util", "All processes", "--series-2")],
                   samples, windows, t_max, 100),
        line_chart("power", "Power", "W", [("platform_w", "Platform", "--series-1"),
                                           ("package_w", "SoC package", "--series-2")], samples, windows, t_max),
        line_chart("mem", "Memory", "MB", [("rss_mb", "Pipeline RSS", "--series-1"),
                                           ("llm_server_rss_mb", "LLM server RSS", "--series-2")],
                   samples, windows, t_max),
    ])
    llm = r["stages"].get("llm", {})
    llm_block = (f'<div class="card"><p class="sub">{esc(llm.get("model"))} · {esc(llm.get("device"))} · '
                 f'{fmt(llm.get("output_tokens"), "d")} tokens</p><pre class="llm">{esc(llm.get("text"))}</pre></div>'
                 if llm.get("text") else f'<p class="na">{esc(llm.get("reason") or llm.get("error") or "No LLM output.")}</p>')
    base = t.get("baseline") or {}
    slim = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()} for s in samples]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hybrid NPU + iGPU pipeline report</title><style>{CSS}</style></head>
<body><div class="viz-root">
<h1>Hybrid NPU + iGPU AI pipeline</h1>
<p class="sub">{esc(r.get("devices", {}).get("cpu"))} · {esc(r.get("started_utc"))} · {esc(r.get("tool"))}{" · strict" if r.get("strict") else ""}</p>
<h2>Execution pipeline</h2>{stage_cards(r)}{kpis(r)}
<h2>Telemetry</h2>
<p class="sub">Shaded bands mark each stage. Idle baseline: platform {fmt(base.get("platform_w"), ".1f", " W")},
package {fmt(base.get("package_w"), ".1f", " W")}. Utilisation comes from the Windows GPU Engine counters (as in Task Manager):
"This pipeline" counts only the orchestrator, its stage workers and the LLM backend; "All processes" is the whole adapter.
Power is system-wide.</p>
<div class="charts">{charts}</div>
<h2>Per-stage metrics</h2>{stage_table(r)}
<h2>Predictions and device cross-check</h2>{predictions_table(r)}
<h2>LLM output</h2>{llm_block}
<h2>System</h2><div class="card">{device_block(r)}</div>
</div>
<script>window.__SAMPLES__={json.dumps(slim)};window.__TMAX__={t_max};</script>
<script>{JS}</script>
</body></html>"""


def write_report(result: dict, path: Path) -> Path:
    path.write_text(render_html(result), encoding="utf-8")
    return path
