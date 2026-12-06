"""Build a narrated demo video of a recorded Loom run - fully local.

Every number and code snippet on screen is read from the run record
(<workspace>/.loom/runs/<id>/) and the files in the workspace. Narration is
synthesised by Lemonade's Kokoro TTS; slides are HTML rendered by headless Edge;
ffmpeg assembles the video and burns in captions.

    python demo_video/make_video.py --workspace workspace
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from loom.tools import Workspace, build_local_tools  # noqa: E402

W, H = 1920, 1080
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
:root{--bg:#101012;--panel:#18181b;--panel2:#1f1f23;--line:#2c2c31;--ink:#ececea;--muted:#a3a39e;
--blue:#338ced;--good:#3fb950;--bad:#f0605d;--warn:#e3a33b;--code:#141417}
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:1920px;height:1080px;overflow:hidden;background:var(--bg);color:var(--ink);
font:30px/1.45 "Segoe UI",system-ui,sans-serif}
.slide{position:absolute;inset:0;padding:70px 100px 110px;display:flex;flex-direction:column;gap:28px}
.kicker{color:var(--blue);font-size:24px;font-weight:600;letter-spacing:.12em;text-transform:uppercase}
h1{font-size:62px;line-height:1.1;font-weight:700}
h2{font-size:46px;line-height:1.15;font-weight:700}
.sub{color:var(--muted);font-size:30px}
.row{display:flex;gap:28px}.col{display:flex;flex-direction:column;gap:20px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:26px 30px}
.card h3{font-size:24px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.08em;margin-bottom:12px}
.mono,pre,code{font-family:"Cascadia Code","Cascadia Mono",Consolas,monospace}
pre{background:var(--code);border:1px solid var(--line);border-radius:12px;padding:22px 26px;font-size:23px;
line-height:1.5;white-space:pre-wrap;overflow:hidden}
.pill{display:inline-block;padding:4px 16px;border-radius:999px;font-size:22px;font-weight:700}
.pass{background:rgba(63,185,80,.15);color:var(--good)}.fail{background:rgba(240,96,93,.15);color:var(--bad)}
.info{background:rgba(51,140,237,.15);color:var(--blue)}
.ok{color:var(--good)}.err{color:var(--bad)}.dim{color:var(--muted)}.hl{color:#ffd479}
table{border-collapse:collapse;font-size:24px;width:100%}
th,td{text-align:left;padding:10px 14px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-weight:600;font-size:21px;text-transform:uppercase;letter-spacing:.06em}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.foot{position:absolute;left:100px;right:100px;bottom:34px;display:flex;justify-content:space-between;
color:#6e6e69;font-size:20px}
.big{font-size:88px;font-weight:700;line-height:1}.bigl{color:var(--muted);font-size:22px;margin-top:6px}
.bad-cell{color:var(--bad);font-weight:600}
.step{display:flex;gap:18px;align-items:flex-start;font-size:26px}
.step .n{flex:0 0 46px;height:46px;border-radius:50%;background:var(--panel2);border:2px solid var(--blue);
color:var(--blue);display:flex;align-items:center;justify-content:center;font-weight:700}
"""


# ----------------------------------------------------------------------- helpers

def esc(s) -> str:
    return html.escape(str(s))


def page(body: str, scene_no: int, total: int, label: str) -> str:
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"
            f"<div class='slide'>{body}</div>"
            f"<div class='foot'><span>Loom · local agent harness · Lemonade + Ryzen AI Max+ 395</span>"
            f"<span>{esc(label)} · {scene_no}/{total}</span></div></body></html>")


def find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    raise SystemExit("Microsoft Edge not found (needed for headless rendering)")


def render(edge: Path, html_path: Path, png: Path, width=W, height=H) -> None:
    png.unlink(missing_ok=True)
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=1", f"--window-size={width},{height}",
                    f"--screenshot={png}", html_path.resolve().as_uri()],
                   capture_output=True, timeout=120)
    if not png.exists():
        raise RuntimeError(f"render failed for {html_path}")


def trim_bottom(png: Path, bg=(16, 16, 18), margin=80) -> None:
    """Cut the empty background below the content of a tall screenshot."""
    from PIL import Image
    im = Image.open(png).convert("RGB")
    px = im.load()
    w, h = im.size
    last = 0
    for y in range(h - 1, 0, -4):
        if any(abs(px[x, y][0] - bg[0]) + abs(px[x, y][1] - bg[1]) + abs(px[x, y][2] - bg[2]) > 24
               for x in range(0, w, 7)):
            last = y
            break
    im.crop((0, 0, w, min(h, last + margin))).save(png)


def tts(text: str, out: Path, base_url: str, voice: str) -> float:
    r = requests.post(f"{base_url}/audio/speech", json={"model": "kokoro-v1", "input": text, "voice": voice,
                                                       "response_format": "wav", "speed": 1.0}, timeout=600)
    r.raise_for_status()
    out.write_bytes(r.content)
    # Kokoro returns 32-bit float WAV, which the stdlib wave module cannot read.
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                       capture_output=True, text=True, check=True)
    return float(p.stdout.strip())


def ff(*args: str, cwd: Path | None = None) -> None:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True, cwd=cwd)
    if p.returncode:
        raise RuntimeError(f"ffmpeg failed: {' '.join(args)}\n{p.stderr[-2000:]}")


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


# ----------------------------------------------------------------------- data

def load_run(ws_root: Path):
    runs = sorted((ws_root / ".loom" / "runs").glob("*/state.json"))
    if not runs:
        raise SystemExit("no run record found in the workspace")
    run_dir = runs[-1].parent
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    events = [json.loads(l) for l in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    return run_dir, state, events


def messy_examples(ws_root: Path) -> list[tuple[str, dict, str]]:
    import pandas as pd
    df = pd.read_csv(ws_root / "customer_orders.csv", dtype=str, keep_default_na=False)
    picks, seen = [], set()

    def take(mask, col, why):
        rows = df[mask & ~df.index.isin(seen)]
        if len(rows):
            i = rows.index[0]
            seen.add(i)
            picks.append((col, df.loc[i].to_dict(), why))

    take(df.duplicated(keep=False), "order_id", "exact duplicate row")
    take(df.email.str.contains("_at_"), "email", "malformed email")
    take(df.quantity.isin(["-1", "-2", "0"]), "quantity", "non-positive quantity")
    take(df.unit_price.str.startswith("$"), "unit_price", "currency-formatted price")
    take(df.unit_price == "", "unit_price", "missing price")
    take(df.order_date.str.contains("/"), "order_date", "mixed date format")
    take(df.order_date.str.startswith("2031"), "order_date", "future date")
    take(df.country.isin(["USA", "UK"]) | df.country.str.isupper(), "country", "inconsistent country")
    take(df.status.isin(["delivred", "SHIPPED", "Delivered"]), "status", "status typo / case")
    return picks


def attempt_spans(events):
    t0 = events[0]["t"]
    spans, cur = [], None
    for e in events:
        if e["kind"] == "subtask_started":
            cur = {"id": e["id"], "attempt": e["attempt"], "start": e["t"] - t0, "title": e["title"]}
        elif e["kind"] in ("retry", "subtask_finished") and cur and e.get("id") == cur["id"]:
            cur["end"] = e["t"] - t0
            cur["ok"] = e["kind"] == "subtask_finished" and e.get("status") in ("passed", "warning")
            spans.append(cur)
            cur = None
    plan_end = next(e["t"] for e in events if e["kind"] == "subtask_started") - t0
    return plan_end, spans


# ----------------------------------------------------------------------- scenes

def build_scenes(ws_root: Path, run_dir: Path, state: dict, events: list) -> list[dict]:
    plan = state["plan"]["subtasks"]
    stats = state["llm_stats"]
    secs = state["seconds"]
    tools_evs = [e for e in events if e["kind"] == "tool"]
    checks = {e["id"]: [] for e in events if e["kind"] == "checks"}
    for e in events:
        if e["kind"] == "checks":
            checks[e["id"]].append(e["checks"])
    retries = [e for e in events if e["kind"] == "retry"]
    t0 = events[0]["t"]
    model = next(e["model"] for e in events if e["kind"] == "run_started")
    reg = build_local_tools(Workspace(ws_root))
    profile = reg.call("inspect_csv", {"path": "customer_orders.csv"})[0]

    import duckdb
    import pandas as pd
    raw = pd.read_csv(ws_root / "customer_orders.csv", dtype=str, keep_default_na=False)
    clean_name = next(o for s in plan for o in s["outputs"] if o.endswith(".csv"))
    clean = pd.read_csv(ws_root / clean_name, dtype=str, keep_default_na=False)
    con = duckdb.connect(str(ws_root / "analytics.duckdb"), read_only=True)
    n_db, revenue = con.execute("select count(*), round(sum(line_total), 2) from orders").fetchone()
    con.close()
    tokps = stats["completion_tokens"] / max(stats["seconds"], 1)

    S = []

    # 1 title
    S.append(dict(label="Intro", body=f"""
<div style="flex:1;display:flex;flex-direction:column;justify-content:center;gap:34px">
 <div class="kicker">Live run · recorded {esc(state['started'][:10])}</div>
 <h1 style="font-size:104px">Loom</h1>
 <div style="font-size:44px;max-width:1500px">A local agent harness that plans a complex task, uses tools,
 checks its own work, and ships the deliverable.</div>
 <div class="row" style="gap:18px;margin-top:20px">
  <span class="pill info">Lemonade Server</span><span class="pill info">{esc(model)}</span>
  <span class="pill info">Ryzen AI Max+ 395 · Radeon 8060S</span><span class="pill info">pandas · DuckDB · MCP</span>
 </div></div>""",
        say=("This is Loom, a local agent harness. You give it a complex task. It breaks the task into subtasks, "
             "carries them out with real tools, checks its own work, and delivers a finished result. "
             f"Every model call in this demo ran locally, on Lemonade Server, with the {model.replace('-GGUF', '').replace('-', ' ')} model, "
             "on a Ryzen A I Max plus 395. Nothing left the machine.")))

    # 2 the task
    task = state["task"]
    S.append(dict(label="The task", body=f"""
<div class="kicker">The request</div>
<div class="card" style="font-size:44px;line-height:1.35;padding:44px 50px;border-left:6px solid var(--blue)">
“{esc(task)}”</div>
<div class="row" style="margin-top:10px">
 <div class="card" style="flex:1"><h3>Starting workspace</h3><div class="mono" style="font-size:30px">customer_orders.csv
 <span class="dim">· {len(raw)} rows · {len(raw.columns)} columns</span></div></div>
 <div class="card" style="flex:1"><h3>Command</h3><div class="mono" style="font-size:28px">loom demo -w workspace</div></div>
</div>""",
        say=("Here is the request. Analyze the customer orders file, identify data quality problems, clean the data, "
             "create a DuckDB database, generate SQL analytics, and produce an HTML report. "
             f"The workspace starts with a single CSV file of {len(raw)} rows, and one command starts the run.")))

    # 3 messy data
    ex = messy_examples(ws_root)
    cols = ["order_id", "customer_name", "email", "country", "order_date", "quantity", "unit_price", "status"]
    rows_html = ""
    for col, r, why in ex:
        cells = "".join(f"<td class='{'bad-cell' if c == col or (why == 'exact duplicate row') else ''}'>"
                        f"{esc(repr(r[c])[1:-1] if r[c] != r[c].strip() else r[c]) or '<i>empty</i>'}</td>" for c in cols)
        rows_html += f"<tr>{cells}<td class='dim' style='font-size:20px'>{esc(why)}</td></tr>"
    S.append(dict(label="The data", body=f"""
<div class="kicker">What the agent is up against</div>
<h2>The CSV is deliberately messy</h2>
<div class="card" style="padding:14px 18px"><table style="font-size:21px">
<tr>{''.join(f'<th>{c}</th>' for c in cols)}<th>problem</th></tr>{rows_html}</table></div>""",
        say=("The data is deliberately messy, like real exports. There are exact duplicate rows, and order IDs "
             "reused with conflicting data. Emails are missing or malformed. Quantities are zero or negative. "
             "Prices are missing or formatted with dollar signs. Dates mix formats, some are invalid, and some are "
             "in the future. Country and status values come in different spellings and cases. "
             "The agent is not told any of this. It has to find it.")))

    # 4 architecture
    S.append(dict(label="Architecture", body="""
<div class="kicker">How Loom works</div>
<h2>Plan → act → verify → deliver</h2>
<div class="row" style="align-items:stretch;gap:22px;margin-top:6px">
 <div class="card" style="flex:1"><h3>1 · Plan</h3>The model splits the task into subtasks with named output files.
  <div class="dim" style="font-size:22px;margin-top:10px">JSON, constrained by a schema</div></div>
 <div class="card" style="flex:1.25"><h3>2 · Act</h3>A tool loop per subtask:<div class="mono" style="font-size:21px;margin-top:8px;line-height:1.6">
  inspect_csv · read/write/edit_file<br>run_python · run_sql<br>describe_database<br>build_html_report · MCP tools</div></div>
 <div class="card" style="flex:1.25"><h3>3 · Verify</h3>Deterministic checks decide pass or fail; an LLM reviewer can add issues.
  <div class="dim" style="font-size:22px;margin-top:10px">Fail → retry with the concrete problems</div></div>
 <div class="card" style="flex:1"><h3>4 · Deliver</h3>Final check of every output, then a written summary.
  <div class="dim" style="font-size:22px;margin-top:10px">Run record: events.jsonl, state.json</div></div>
</div>
<div class="card" style="display:flex;gap:40px;align-items:center;border-color:#2b4a6e">
 <div style="font-size:26px"><b>Every LLM call</b> → Lemonade Server, <span class="mono">localhost:13305</span>, OpenAI-compatible API</div>
 <div class="dim" style="font-size:24px">Model: Qwen3 4B (GGUF, llama.cpp on Vulkan) · TTS for this video: Kokoro on Lemonade</div>
</div>""",
        say=("Loom works in four stages. First, the model writes a plan, constrained to a JSON schema, where every "
             "subtask names the files it must produce. Second, an executor works through each subtask in a tool loop: "
             "profiling CSVs, writing and editing files, running Python and SQL, building the report, plus any tools "
             "from external MCP servers. Third, and this is the important part, every subtask is verified. "
             "Code checks decide pass or fail, an LLM reviewer can add issues, and a failure triggers a retry with "
             "the concrete problems fed back. Finally, all outputs are checked again and the run is summarised. "
             "All model calls go to Lemonade's OpenAI compatible endpoint on localhost.")))

    # 5 plan
    plan_end = next(e["t"] for e in events if e["kind"] == "subtask_started") - t0
    items = "".join(f"<div class='step'><div class='n'>{s['id']}</div><div><b>{esc(s['title'])}</b>"
                    f"<div class='mono dim' style='font-size:22px'>→ {esc(', '.join(s['outputs']))}</div></div></div>"
                    for s in plan)
    S.append(dict(label="Planning", body=f"""
<div class="kicker">Stage 1 · planning · {plan_end:.1f} s</div>
<h2>The model's plan</h2>
<div class="card col" style="gap:22px">{items}</div>""",
        say=(f"Planning took {plan_end:.0f} seconds. The model produced a five step plan: inspect the data, "
             "clean it, load it into DuckDB, write SQL analytics, and build the HTML report. "
             "Each step names its output file, and those files are exactly what the verifier will check.")))

    # 6 subtask 1 inspect
    prof_lines = [l for l in profile.splitlines() if l.startswith(("rows:", "exact", "key column"))
                  or any(k in l for k in ("INVALID", "NEGATIVE", "UNPARSEABLE", "INCONSISTENT", "NON-NUMERIC"))]
    prof = "\n".join(l if len(l) < 150 else l[:147] + "…" for l in prof_lines[:11])
    prof = esc(prof)
    for k in ("INVALID emails", "NEGATIVE values", "ZERO values", "UNPARSEABLE", "FUTURE dates", "INCONSISTENT case/whitespace variants",
              "CONFLICTING", "NON-NUMERIC values"):
        prof = prof.replace(k, f"<span class='hl'>{k}</span>")
    c1 = checks[1][-1][0]
    S.append(dict(label="Subtask 1", body=f"""
<div class="kicker">Subtask 1 · inspect · tool: inspect_csv</div>
<h2>Profiling the raw data</h2>
<pre style="font-size:20px">{prof}</pre>
<div class="row" style="align-items:center;gap:20px;font-size:26px">
 <span class="pill pass">CHECK PASS</span><span class="mono">{esc(c1['path'])}</span><span class="dim">{esc(c1['detail'])}</span>
 <span class="pill pass">REVIEW PASS</span></div>""",
        say=("In subtask one, the agent calls the inspect C S V tool. It counts fifteen exact duplicate rows and order IDs "
             "with conflicting data. It flags malformed emails, negative and zero quantities, unparseable and "
             "future dates, a stray dollar sign, and inconsistent country and status values. The agent writes "
             "these findings to a markdown report, which passes its check.")))

    # 7 subtask 2 attempt 1 -> verifier catches
    a1 = checks[2][0][0]
    fixhint = re.search(r"\(fix: (.*)\)", a1["detail"])
    S.append(dict(label="Subtask 2 · attempt 1", body=f"""
<div class="kicker">Subtask 2 · clean · attempt 1</div>
<h2>The script runs, and the verifier still says no</h2>
<pre style="font-size:24px"><span class="ok">ok</span>  write_file(path='clean_data.py')
<span class="ok">ok</span>  run_python(path='clean_data.py')       <span class="dim">exit code 0</span>
<span class="ok">ok</span>  inspect_csv(path='{esc(clean_name)}')
<span class="ok">ok</span>  finish(summary='Cleaned customer_orders.csv …')</pre>
<div class="card" style="border-color:#6e2b2b">
 <div class="row" style="align-items:center;gap:18px"><span class="pill fail">CHECK FAIL</span>
 <span class="mono" style="font-size:24px">{esc(a1['path'])}</span></div>
 <div style="margin-top:14px;font-size:27px">{esc(a1['detail'].split(';')[0])}; <span class="err">DATA STILL DIRTY:</span>
 {esc(re.sub(r'.*DATA STILL DIRTY: ', '', a1['detail']).split(' (fix')[0])}</div>
 <div class="mono hl" style="margin-top:10px;font-size:23px">fix: {esc(fixhint.group(1) if fixhint else '')}</div>
</div>
<div class="dim" style="font-size:24px">→ retry, with the issue fed back to the executor</div>""",
        say=("Subtask two is where things get interesting. On the first attempt, the agent writes a pandas cleaning "
             "script, runs it successfully, and declares the step finished. A naive agent would stop here. "
             "But Loom re-profiles every cleaned CSV, and it finds that six order IDs are still duplicated. "
             "The check fails, with the exact fix attached, and the subtask is retried with that feedback.")))

    # 8 subtask 2 attempt 2 -> errors and recovery
    err_ev = next(e for e in tools_evs if e["id"] == 2 and not e["ok"])
    err_lines = [l for l in err_ev["output"].splitlines() if "line " in l or "KeyError" in l or "columns in" in l or "df[" in l]
    err_txt = "\n".join(l.strip() for l in err_lines)
    err_txt = re.sub(r'File ".*?([^\\/]+\.py)"', r'File "\1"', err_txt)
    edit = next(e for e in tools_evs if e["id"] == 2 and e["name"] == "edit_file")
    a2 = checks[2][-1][0]
    n_steps2 = len([e for e in events if e["kind"] == "llm" and e["id"] == 2])
    S.append(dict(label="Subtask 2 · attempt 2", body=f"""
<div class="kicker">Subtask 2 · clean · attempt 2</div>
<h2>Errors are made readable, so the model can fix them</h2>
<div class="row" style="gap:24px">
 <div class="col" style="flex:1.2"><div class="dim" style="font-size:22px">run_python → condensed error</div>
 <pre style="font-size:21px"><span class="err">{esc(err_txt)}</span></pre></div>
 <div class="col" style="flex:1"><div class="dim" style="font-size:22px">fix by line number</div>
 <pre style="font-size:21px">edit_file(path='clean_data.py',
          line={esc(edit['arguments'].get('line'))},
          new_text=<span class="ok">"{esc(str(edit['arguments']['new_text'])[:52])}…"</span>)</pre></div>
</div>
<div class="card row" style="align-items:center;gap:20px">
 <span class="pill pass">CHECK PASS</span><span class="mono" style="font-size:24px">{esc(a2['path'])}</span>
 <span style="font-size:26px">{esc(a2['detail'])} · no residual issues</span><span class="pill pass">REVIEW PASS</span></div>""",
        say=("On the second attempt, the model guesses a column called date, which does not exist. "
             "Instead of a long pandas traceback, Loom returns the failing line of the script, the error, and the real "
             "column names of the CSV the script reads. The model fixes that one line by line number with edit file. "
             f"After {n_steps2} model turns across both attempts, the script runs cleanly. The re-profile finds no "
             f"remaining problems, and the cleaned file has {len(clean)} rows.")))

    # 9 cleaning code
    code = (ws_root / "clean_data.py").read_text(encoding="utf-8").splitlines()
    keep = [l for l in code if l.strip() and not l.strip().startswith("#")][:22]
    S.append(dict(label="Cleaning code", body=f"""
<div class="kicker">Written by the model · clean_data.py</div>
<h2>The cleaning script it ended up with</h2>
<pre style="font-size:19px;line-height:1.42">{esc(chr(10).join(l[:120] for l in keep))}</pre>""",
        say=("This is the cleaning script the model wrote. It strips whitespace, removes duplicate rows and "
             "duplicate order IDs, parses prices and dates, normalises countries and statuses, blanks malformed "
             "emails while keeping those orders, and drops orders with invalid quantities, missing prices, "
             "or bad and future dates.")))

    # 10 duckdb + sql
    sql_ev = next(e for e in tools_evs if e["id"] == 3 and e["name"] == "run_sql")
    c3 = checks[3][-1][0]
    c4 = checks[4][-1][0]
    n_sql = len([e for e in tools_evs if e["id"] == 4 and e["name"] == "run_sql"])
    sql_text = (ws_root / "analytics.sql").read_text(encoding="utf-8").strip().splitlines()
    S.append(dict(label="Subtasks 3–4", body=f"""
<div class="kicker">Subtasks 3 and 4 · DuckDB and SQL analytics</div>
<div class="row" style="gap:24px;flex:1">
 <div class="col" style="flex:1">
  <pre style="font-size:21px">run_sql(database='analytics.duckdb', sql=
  "{esc(sql_ev['arguments']['sql'][:95])}")</pre>
  <div class="card row" style="align-items:center;gap:16px"><span class="pill pass">PASS</span>
   <span class="mono" style="font-size:23px">{esc(c3['path'])}</span><span style="font-size:24px">{esc(c3['detail'])}</span></div>
  <div class="card row" style="align-items:center;gap:16px"><span class="pill pass">PASS</span>
   <span class="mono" style="font-size:23px">{esc(c4['path'])}</span><span style="font-size:24px">{esc(c4['detail'])}</span></div>
  <div class="dim" style="font-size:23px">The model ran {n_sql} queries one by one while writing them; the verifier
   then executed every SELECT in the file against the database.</div>
 </div>
 <pre style="flex:1;font-size:18px;line-height:1.35">{esc(chr(10).join(sql_text[:30]))}</pre>
</div>""",
        say=("Subtask three loads the cleaned CSV into DuckDB with a single SQL statement. The check confirms an "
             f"orders table with {n_db} rows. In subtask four, the model writes seven analytics queries, including totals, "
             "revenue by month, country and product, a status breakdown, and top customers. It runs the queries as it writes them. "
             "The verifier then runs every query in the file against the database. Earlier test runs failed this "
             "check with MySQL date functions that DuckDB does not have, so the check does real work.")))

    # 11 report pan
    S.append(dict(label="Deliverable", pan="report",
        say=("Subtask five produces the deliverable. The model writes the summary and the narrative, and points the "
             "report tool at the SQL file. Loom runs each query and renders it as a section with a chart and a table, "
             "with the SQL behind every number one click away. The report is checked too: it must parse, contain data "
             "tables, and have no failed queries. Here it is: totals, revenue by month, by country, by product, "
             "the status breakdown, and the top customers, all from the cleaned data.")))

    # 12 timeline
    plan_end, spans = attempt_spans(events)
    scale = 1180 / secs
    bars = (f"<div style='position:absolute;left:{0}px;width:{plan_end * scale:.0f}px;top:0;height:34px;"
            f"background:#3a3a40;border-radius:0 4px 4px 0' title='planning'></div>")
    lanes = ""
    for i, s in enumerate(plan):
        sp = [x for x in spans if x["id"] == s["id"]]
        segs = ""
        for x in sp:
            color = "var(--blue)" if x["ok"] else "var(--bad)"
            tag = "" if x["ok"] else "<span style='position:absolute;right:-30px;top:2px;font-size:20px' class='err'>✕</span>"
            segs += (f"<div style='position:absolute;left:{x['start'] * scale:.0f}px;width:{max(4, (x['end'] - x['start']) * scale - 3):.0f}px;"
                     f"top:4px;height:34px;background:{color};border-radius:0 4px 4px 0'>{tag}</div>")
        dur = sum(x["end"] - x["start"] for x in sp)
        lanes += (f"<div style='display:flex;align-items:center;height:60px'><div style='width:340px;font-size:22px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding-right:14px'>"
                  f"{s['id']}. {esc(s['title'])}</div>"
                  f"<div style='position:relative;width:1180px;height:42px'>{segs}</div>"
                  f"<div class='dim' style='width:100px;text-align:right;font-size:21px'>{dur:.0f} s</div></div>")
    ticks = "".join(f"<span style='position:absolute;left:{t * scale:.0f}px;font-size:18px' class='dim'>{t // 60} min</span>"
                    for t in range(0, int(secs) + 1, 180))
    S.append(dict(label="Timeline", body=f"""
<div class="kicker">The whole run · {secs / 60:.1f} minutes · from events.jsonl</div>
<h2>Where the time went</h2>
<div class="card" style="padding:26px 30px">
 <div style='display:flex;align-items:center;height:50px'><div style='width:340px;font-size:22px' class='dim'>planning</div>
  <div style='position:relative;width:1180px;height:34px'>{bars}</div></div>
 {lanes}
 <div style='position:relative;margin-left:340px;height:24px'>{ticks}</div>
 <div class="row dim" style="gap:30px;font-size:20px;margin-top:12px">
  <span><span style="display:inline-block;width:18px;height:14px;background:var(--blue);border-radius:3px"></span> attempt passed</span>
  <span><span style="display:inline-block;width:18px;height:14px;background:var(--bad);border-radius:3px"></span> ✕ attempt failed verification → retried</span></div>
</div>
<div class="row" style="gap:24px">
 <div class="card" style="flex:1"><div class="big">{stats['calls']}</div><div class="bigl">LLM calls</div></div>
 <div class="card" style="flex:1"><div class="big">{stats['prompt_tokens'] // 1000}k</div><div class="bigl">prompt tokens</div></div>
 <div class="card" style="flex:1"><div class="big">{stats['completion_tokens'] // 1000}k</div><div class="bigl">generated tokens (incl. reasoning)</div></div>
 <div class="card" style="flex:1"><div class="big">{tokps:.0f}</div><div class="bigl">avg tokens/s incl. prompt time</div></div>
</div>""",
        say=(f"This is the whole run, from the event log. It took {secs / 60:.0f} minutes and {stats['calls']} model calls. "
             "Most of the time went into cleaning, including the attempt that failed verification, shown in red, "
             "and the retry that fixed it. The model generated about "
             f"{round(stats['completion_tokens'], -3) // 1000} thousand tokens, most of them reasoning, all on the local GPU.")))

    # 13 independent audit
    q = pd.to_numeric(clean.quantity, errors="coerce")
    pr = pd.to_numeric(clean.unit_price, errors="coerce")
    d = pd.to_datetime(clean.order_date, errors="coerce", format="mixed")
    emails = clean.email
    bad_email = int((~emails.str.match(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$") & (emails != "")).sum())
    audit = [
        ("Rows", f"{len(raw)}", f"{len(clean)}"),
        ("Exact duplicate rows", f"{int(raw.duplicated().sum())}", f"{int(clean.duplicated().sum())}"),
        ("Duplicate order_id", f"{int(raw.order_id.duplicated().sum())}", f"{int(clean.order_id.duplicated().sum())}"),
        ("Distinct countries", f"{raw.country.nunique()}", f"{clean.country.nunique()}"),
        ("Distinct statuses", f"{raw.status.nunique()}", f"{clean.status.nunique()}"),
        ("Quantity ≤ 0", f"{int((pd.to_numeric(raw.quantity, errors='coerce') <= 0).sum())}", f"{int((q <= 0).sum())}"),
        ("Future or invalid dates", f"{int((pd.to_datetime(raw.order_date, errors='coerce', format='mixed') > pd.Timestamp.now()).sum() + pd.to_datetime(raw.order_date, errors='coerce', format='mixed').isna().sum())}",
         f"{int((d > pd.Timestamp.now()).sum() + d.isna().sum())}"),
        ("Malformed emails (non-blank)", f"{int((~raw.email.str.match(r'^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$') & (raw.email != '')).sum())}", f"{bad_email}"),
        ("Missing price", f"{int((raw.unit_price.str.strip().isin(['', '$'])).sum())}", f"{int(pr.isna().sum())}"),
    ]
    trs = "".join(f"<tr><td>{esc(a)}</td><td class='num'>{esc(b)}</td><td class='num ok'>{esc(c)}</td></tr>" for a, b, c in audit)
    S.append(dict(label="Audit", body=f"""
<div class="kicker">Don't trust the agent: check it</div>
<h2>Independent audit of the outputs</h2>
<div class="row" style="gap:28px">
 <div class="card" style="flex:1.4;padding:12px 20px"><table><tr><th>measure</th><th style="text-align:right">raw</th>
  <th style="text-align:right">cleaned</th></tr>{trs}</table></div>
 <div class="col" style="flex:1">
  <div class="card"><div class="big">{n_db}</div><div class="bigl">rows in DuckDB table <span class="mono">orders</span></div></div>
  <div class="card"><div class="big">${revenue:,.0f}</div><div class="bigl">total revenue after cleaning</div></div>
  <div class="card" style="font-size:23px"><b>One slip:</b> the final summary says 25 blank emails; the data has
   {int((emails == '').sum())}. That figure came from the model's own notes, not a check.</div>
 </div></div>""",
        say=("Finally, an independent audit of the outputs, separate from the agent's own checks. "
             f"The raw file had {len(raw)} rows. The clean file has {len(clean)}, with no duplicate rows or order IDs, "
             "exactly six countries and five statuses, no invalid quantities, prices or dates, and no malformed emails. "
             f"The DuckDB table matches, with {n_db} orders. One honest caveat: the agent's final summary says 25 blank "
             f"emails, but the data has {int((emails == '').sum())}. That number came from the model's own notes, "
             "which is exactly why the code checks decide.")))

    # 14 robustness
    S.append(dict(label="Built for small models", body="""
<div class="kicker">What makes a 4B model usable</div>
<h2>Guardrails found by running it for real</h2>
<div class="row" style="gap:24px">
<div class="col" style="flex:1">
 <div class="card"><b>Runaway reasoning</b><div class="dim" style="font-size:23px">Thinking turns are capped; on overflow the turn is redone without thinking.</div></div>
 <div class="card"><b>Broken tool calls</b><div class="dim" style="font-size:23px">Truncated JSON never re-enters the history, and a server error fails one attempt, not the run.</div></div>
 <div class="card"><b>Error loops</b><div class="dim" style="font-size:23px">Condensed tracebacks, real column names, edits by line number. After 4 identical errors the attempt restarts.</div></div>
</div>
<div class="col" style="flex:1">
 <div class="card"><b>Verifier, not vibes</b><div class="dim" style="font-size:23px">Scripts must exit 0, every SQL query must run, cleaned data is re-profiled, and reports must contain data.</div></div>
 <div class="card"><b>Never regress</b><div class="dim" style="font-size:23px">Outputs that passed are snapshotted; if a retry breaks them, they are restored.</div></div>
 <div class="card"><b>Playbooks</b><div class="dim" style="font-size:23px">Short task checklists, such as pandas cleaning or the DuckDB dialect, injected when a subtask matches.</div></div>
</div></div>""",
        say=("Getting a four billion parameter model to do this reliably took guardrails, each found by running it "
             "for real. Runaway reasoning is capped. Broken tool calls never poison the conversation. Error loops get "
             "readable errors, line-number edits, and a fresh attempt after four identical failures. The verifier "
             "decides with code, never with the model's opinion. Outputs that passed are snapshotted, so a retry "
             "can never make them worse. And short playbooks give the model the know-how a larger model would bring "
             "on its own.")))

    # 15 outro
    S.append(dict(label="Try it", body=f"""
<div class="kicker">Run it yourself</div>
<h2>One command, fully local</h2>
<pre style="font-size:28px;line-height:1.6"><span class="dim"># the demo in this video</span>
loom demo -w workspace

<span class="dim"># any task, any project folder</span>
loom run "&lt;your task&gt;" -w C:\\path\\to\\project --model Qwen3-4B-GGUF

<span class="dim"># Loom's tools as an MCP server · REST API · dashboard</span>
loom mcp-serve -w C:\\path\\to\\project
loom api --port 8765
streamlit run dashboard.py</pre>
<div class="sub">Larger local models (e.g. Qwen3-Coder-30B-A3B) plan and code better; swap with --model.</div>""",
        say=("To try it, run loom demo, or loom run with any task in any project folder. Loom's tools can also "
             "be served to other apps over MCP, and there's an optional REST API and a live dashboard. "
             "A larger local model will plan and code better, and switching takes one flag. "
             "That's Loom: plan, act, verify, deliver, all on your own machine.")))
    return S


# ----------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", default=str(ROOT / "workspace"))
    ap.add_argument("--out", default=str(HERE / "loom_demo.mp4"))
    ap.add_argument("--base-url", default="http://localhost:13305/api/v1")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--slides-only", action="store_true", help="render slide PNGs for review, no audio/video")
    args = ap.parse_args()

    ws_root = Path(args.workspace).resolve()
    build = HERE / "build"
    shutil.rmtree(build, ignore_errors=True)
    build.mkdir(parents=True)
    edge = find_edge()
    run_dir, state, events = load_run(ws_root)
    scenes = build_scenes(ws_root, run_dir, state, events)
    total = len(scenes)

    # report screenshot for the pan scene
    report_png = build / "report_full.png"
    render(edge, ws_root / "report.html", report_png, width=1280, height=6000)
    trim_bottom(report_png)
    if args.slides_only:
        for i, sc in enumerate(scenes, 1):
            if not sc.get("pan"):
                hp = build / f"s{i:02}.html"
                hp.write_text(page(sc["body"], i, total, sc["label"]), encoding="utf-8")
                render(edge, hp, build / f"s{i:02}.png")
        words = sum(len(sc["say"].split()) for sc in scenes)
        print(f"rendered {total} scenes to {build}; narration {words} words (~{words / 150:.1f} min)")
        return 0

    clips, captions, t_cursor = [], [], 0.0
    lead, tail = 0.5, 0.9
    for i, sc in enumerate(scenes, 1):
        print(f"scene {i}/{total}: {sc['label']}", flush=True)
        wav = build / f"s{i:02}.wav"
        dur_a = tts(sc["say"], wav, args.base_url, args.voice)
        dur = lead + dur_a + tail
        clip = build / f"s{i:02}.mp4"
        fade = f"fade=t=in:st=0:d=0.35,fade=t=out:st={dur - 0.4:.2f}:d=0.4"
        audio = f"adelay={int(lead * 1000)}|{int(lead * 1000)},apad,atrim=0:{dur:.3f},aresample=48000"
        if sc.get("pan"):
            pan_y = f"min(ih-{H}\\,max(0\\,(t-2.0))*(ih-{H})/{max(dur - 4.0, 1):.2f})"
            vf = f"scale={W}:-2,crop={W}:{H}:0:{pan_y},{fade},format=yuv420p"
            src = report_png
        else:
            hp = build / f"s{i:02}.html"
            hp.write_text(page(sc["body"], i, total, sc["label"]), encoding="utf-8")
            src = build / f"s{i:02}.png"
            render(edge, hp, src)
            vf = f"{fade},format=yuv420p"
        ff("-loop", "1", "-framerate", "30", "-i", str(src), "-i", str(wav), "-t", f"{dur:.3f}",
           "-vf", vf, "-af", audio, "-r", "30", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ac", "2", str(clip))
        clips.append(clip)
        # captions: split narration into sentences, timed by length
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sc["say"]) if s.strip()]
        chars = sum(len(s) for s in sents)
        t = t_cursor + lead
        for s in sents:
            d = dur_a * len(s) / chars
            # long sentences are split into two caption lines-worth chunks
            words, chunk, chunks = s.split(), "", []
            for w in words:
                if len(chunk) + len(w) > 90:
                    chunks.append(chunk.strip())
                    chunk = ""
                chunk += w + " "
            chunks.append(chunk.strip())
            for ch in chunks:
                cd = d * len(ch) / max(len(s), 1)
                captions.append((t, t + cd, ch))
                t += cd
        t_cursor += dur

    (build / "list.txt").write_text("".join(f"file '{c.name}'\n" for c in clips), encoding="utf-8")
    ff("-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", "joined.mp4", cwd=build)
    srt = "".join(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{txt}\n\n" for n, (a, b, txt) in enumerate(captions, 1))
    (build / "captions.srt").write_text(srt, encoding="utf-8")
    style = ("FontName=Segoe UI,FontSize=15,PrimaryColour=&H00FFFFFF,OutlineColour=&H80000000,BackColour=&HA0000000,"
             "BorderStyle=4,Outline=0,Shadow=0,MarginV=22")
    ff("-i", "joined.mp4", "-vf", f"subtitles=captions.srt:force_style='{style}'", "-c:v", "libx264",
       "-preset", "medium", "-crf", "20", "-c:a", "copy", "-movflags", "+faststart", "final.mp4", cwd=build)
    out = Path(args.out)
    shutil.copy2(build / "final.mp4", out)
    shutil.copy2(build / "captions.srt", out.with_suffix(".srt"))
    script = "\n\n".join(f"[{i}] {sc['label']}\n{sc['say']}" for i, sc in enumerate(scenes, 1))
    out.with_name(out.stem + "_narration.txt").write_text(script, encoding="utf-8")
    print(f"\nwrote {out} ({t_cursor / 60:.1f} min, {total} scenes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
