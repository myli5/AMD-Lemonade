"""Deterministic HTML report rendering: the model supplies words and SQL, Loom
supplies layout, tables and charts, so even a small local model ships a clean page."""
from __future__ import annotations

import datetime as dt
import html
import re
from typing import Any

CSS = """
:root{--bg:#f7f7f5;--surface:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e4e4df;--bar:#257de0;--code:#f1f1ee}
@media (prefers-color-scheme:dark){:root{--bg:#121212;--surface:#191919;--ink:#ececea;--muted:#a3a39e;
--line:#2e2e2c;--bar:#338ced;--code:#222}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:40px 24px 80px}
header h1{font-size:28px;margin:0 0 4px}header .meta{color:var(--muted);font-size:13px}
.summary{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:18px 22px;margin:24px 0}
section{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:18px 22px;margin:18px 0}
section h2{font-size:18px;margin:0 0 10px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.chart{margin:12px 0 6px}.row{display:grid;grid-template-columns:minmax(90px,28%) 1fr;gap:10px;align-items:center;
margin:3px 0;font-size:13px}.row .lab{color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.track{display:flex;align-items:center;gap:8px}.bar{height:14px;background:var(--bar);border-radius:0 4px 4px 0;min-width:2px}
.row:hover .bar{filter:brightness(1.15)}.val{color:var(--muted);font-variant-numeric:tabular-nums}
details{margin-top:6px}summary{cursor:pointer;color:var(--muted);font-size:12.5px}
pre{background:var(--code);padding:10px;border-radius:6px;overflow:auto;font-size:12.5px}
.err{color:#d03b3b;font-size:13px}footer{color:var(--muted);font-size:12px;margin-top:30px}
"""


def _inline(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def md_to_html(text: str) -> str:
    out, bullets = [], []

    def flush():
        if bullets:
            out.append("<ul>" + "".join(f"<li>{_inline(b)}</li>" for b in bullets) + "</ul>")
            bullets.clear()

    for block in re.split(r"\n\s*\n", (text or "").strip()):
        for line in block.splitlines():
            s = line.strip()
            if re.match(r"^[-*•]\s+", s):
                bullets.append(re.sub(r"^[-*•]\s+", "", s))
            elif s.startswith("#"):
                flush()
                out.append(f"<h3>{_inline(s.lstrip('#').strip())}</h3>")
            elif s:
                flush()
                out.append(f"<p>{_inline(s)}</p>")
        flush()
    return "\n".join(out)


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, dt.datetime):
        return v.strftime("%Y-%m-%d") if v.time() == dt.time() else v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, float):
        return f"{v:,.2f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def table_html(cols: list[str], rows: list[tuple], limit: int = 50) -> str:
    numeric = [all(_is_num(r[i]) or r[i] is None for r in rows) and rows for i in range(len(cols))]
    head = "".join(f'<th class="{"num" if numeric[i] else ""}">{html.escape(str(c))}</th>' for i, c in enumerate(cols))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"num" if numeric[i] else ""}">{html.escape(_fmt(v))}</td>'
                         for i, v in enumerate(r)) + "</tr>" for r in rows[:limit])
    more = f'<p class="val">Showing {limit} of {len(rows)} rows.</p>' if len(rows) > limit else ""
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{more}"


def bar_chart_html(cols: list[str], rows: list[tuple], limit: int = 15) -> str:
    """Single-series horizontal bars (label, value): one hue, value labels in text ink,
    native tooltip on hover."""
    data = [(_fmt(r[0]), float(r[1]), _fmt(r[1])) for r in rows[:limit] if r[1] is not None]
    if not data or max(abs(v) for _, v, _ in data) == 0:
        return ""
    top = max(abs(v) for _, v, _ in data)
    out = [f'<div class="chart" role="img" aria-label="Bar chart of {html.escape(cols[1])} by {html.escape(cols[0])}">']
    for lab, v, shown in data:
        w = max(abs(v) / top * 100, 0.5)
        tip = html.escape(f"{lab}: {shown} {cols[1]}")
        out.append(f'<div class="row" title="{tip}"><span class="lab">{html.escape(lab)}</span>'
                   f'<span class="track"><span class="bar" style="width:{w * 0.85:.1f}%"></span>'
                   f'<span class="val">{html.escape(shown)}</span></span></div>')
    out.append("</div>")
    return "".join(out)


def sections_from_sql_file(text: str) -> list[dict[str, str]]:
    """Split a .sql file into report sections. A comment line right before a query
    ('-- name: Revenue by month' or '-- Revenue by month') becomes its heading."""
    out, comment, buf = [], [], []
    for line in text.splitlines():
        s = line.strip()
        if not s and not buf:
            continue
        if s.startswith("--") and not buf:
            comment.append(re.sub(r"^--\s*(name:)?\s*", "", s, flags=re.I))
            continue
        buf.append(line)
        if s.endswith(";"):
            sql = "\n".join(buf).strip().rstrip(";").strip()
            if re.match(r"(?is)^\s*(select|with)\b", sql):
                heading = next((c for c in comment if c), "") or f"Query {len(out) + 1}"
                out.append({"heading": heading, "text": " ".join(comment[1:]) if len(comment) > 1 else "", "sql": sql})
            comment, buf = [], []
    tail = "\n".join(buf).strip().rstrip(";")
    if tail and re.match(r"(?is)^\s*(select|with)\b", tail):
        out.append({"heading": next((c for c in comment if c), f"Query {len(out) + 1}"), "text": "", "sql": tail})
    return out


def render_report(ws, title: str, summary: str, sections: list[dict[str, Any]],
                  database: str = "analytics.duckdb", sql_file: str | None = None) -> tuple[str, list[str]]:
    notes: list[str] = []
    sections = list(sections or [])
    if sql_file:
        sp = ws.path(sql_file)
        if sp.is_file():
            extra = sections_from_sql_file(sp.read_text(encoding="utf-8"))
            have = {(s.get("sql") or "").strip().rstrip(";") for s in sections if isinstance(s, dict)}
            sections += [s for s in extra if s["sql"] not in have]
            if not extra:
                notes.append(f"{sql_file}: no SELECT queries found")
        else:
            notes.append(f"sql_file {sql_file} not found")
    con = None
    if any((s or {}).get("sql") for s in sections or []):
        from .tools import ws_duckdb
        dbp = ws.path(database)
        if not dbp.exists():
            notes.append(f"database {database} not found; SQL sections will show errors")
        else:
            con = ws_duckdb(ws, dbp, read_only=True)
    parts = []
    try:
        for i, sec in enumerate(sections or []):
            if isinstance(sec, str):
                sec = {"heading": f"Section {i + 1}", "text": sec}
            body = [md_to_html(sec.get("text", ""))]
            sql = (sec.get("sql") or "").strip()
            if sql:
                try:
                    if con is None:
                        raise RuntimeError("no database")
                    cur = con.execute(sql)
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                    if not rows:
                        notes.append(f"section {sec.get('heading')!r}: query returned no rows")
                    chart = ""
                    if len(cols) == 2 and len(rows) > 1 and all(_is_num(r[1]) or r[1] is None for r in rows):
                        chart = bar_chart_html(cols, rows)
                    if chart:  # chart first; the table stays available as the accessible table view
                        body.append(chart)
                        body.append(f"<details><summary>Table view</summary>{table_html(cols, rows)}</details>")
                    else:
                        body.append(table_html(cols, rows))
                except Exception as e:
                    notes.append(f"section {sec.get('heading')!r}: SQL error: {e}")
                    body.append(f'<p class="err">Query failed: {html.escape(str(e))}</p>')
                body.append(f"<details><summary>SQL</summary><pre>{html.escape(sql)}</pre></details>")
            parts.append(f"<section><h2>{html.escape(sec.get('heading', ''))}</h2>{''.join(body)}</section>")
    finally:
        if con is not None:
            con.close()
    if not any("<table>" in p for p in parts):
        notes.append("the report contains NO data tables: give sections an 'sql' query, or pass sql_file "
                     "(e.g. analytics.sql) so every query becomes a section with its results")
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="generator" content="loom-report">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><main>
<header><h1>{html.escape(title)}</h1><div class="meta">Generated {now} by Loom · local inference</div></header>
<div class="summary">{md_to_html(summary)}</div>
{''.join(parts)}
<footer>Produced end-to-end by the Loom agent harness with a locally hosted model.</footer>
</main></body></html>"""
    return doc, notes
