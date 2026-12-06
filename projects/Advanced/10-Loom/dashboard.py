"""Optional Streamlit dashboard for Loom runs.

    streamlit run dashboard.py
Starts runs as `python -m loom.cli run ...` subprocesses and live-reads
<workspace>/.loom/runs/<id>/{state.json,events.jsonl}.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from loom.demo import DEMO_TASK

st.set_page_config(page_title="Loom", layout="wide")
st.title("Loom · local agent runs")

ws = Path(st.sidebar.text_input("Workspace", str(Path("workspace").resolve()))).resolve()
model = st.sidebar.text_input("Model", "Qwen3-4B-GGUF")
auto_refresh = st.sidebar.toggle("Auto-refresh while a run is active",
                                 value=os.environ.get("LOOM_DASHBOARD_REFRESH", "1") == "1")
runs_dir = ws / ".loom" / "runs"

with st.sidebar.expander("New run", expanded=True):
    task = st.text_area("Task", DEMO_TASK, height=140)
    if st.button("Make demo CSV"):
        from loom.demo import make_orders
        st.success(f"created {make_orders(ws / 'customer_orders.csv')}")
    if st.button("Start run", type="primary"):
        ws.mkdir(parents=True, exist_ok=True)
        log = open(ws / ".loom_last_run.log", "w", encoding="utf-8")
        subprocess.Popen([sys.executable, "-m", "loom.cli", "run", task, "-w", str(ws), "--model", model],
                         stdout=log, stderr=subprocess.STDOUT, cwd=Path(__file__).parent)
        time.sleep(2)
        st.rerun()

runs = sorted(runs_dir.glob("*/state.json"), reverse=True) if runs_dir.exists() else []
if not runs:
    st.info("No runs yet. Start one from the sidebar.")
    st.stop()

states = [json.loads(p.read_text(encoding="utf-8")) for p in runs]
labels = [f"{s['run_id']} · {s['status']}" for s in states]
state = states[labels.index(st.sidebar.selectbox("Run", labels))]
run_dir = runs_dir / state["run_id"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Status", state["status"])
plan = (state.get("plan") or {}).get("subtasks") or []
c2.metric("Subtasks passed", f"{sum(s['status'] in ('passed', 'warning') for s in plan)}/{len(plan)}")
c3.metric("Duration", f"{state.get('seconds', '…')} s")
c4.metric("LLM calls", (state.get("llm_stats") or {}).get("calls", "…"))
st.caption(state["task"])

st.subheader("Plan")
icon = {"passed": "✅", "warning": "⚠️", "failed": "❌", "running": "⏳", "pending": "·"}
for s in plan:
    with st.expander(f"{icon.get(s['status'], '')} {s['id']}. {s['title']} — {s['status']} "
                     f"(attempts {s['attempts']})", expanded=s["status"] == "running"):
        st.markdown(f"**Instructions:** {s['instructions']}")
        st.markdown(f"**Outputs:** {', '.join(s['outputs']) or '-'}")
        if s["summary"]:
            st.markdown(f"**Summary:** {s['summary']}")
        if s["issues"]:
            st.warning("\n".join(f"- {i}" for i in s["issues"]))

tab_sum, tab_report, tab_events = st.tabs(["Summary", "Report", "Event log"])
with tab_sum:
    st.markdown(state.get("summary") or "_Run in progress…_")
with tab_report:
    htmls = [d for d in state.get("deliverables", []) if d.endswith(".html")]
    if htmls:
        components.html((ws / htmls[0]).read_text(encoding="utf-8"), height=900, scrolling=True)
    else:
        st.write("No HTML deliverable yet.")
with tab_events:
    ev_path = run_dir / "events.jsonl"
    events = [json.loads(l) for l in ev_path.read_text(encoding="utf-8").splitlines()] if ev_path.exists() else []
    for ev in events[-200:]:
        if ev["kind"] == "tool":
            st.text(f"[{ev['id']}] {'ok ' if ev['ok'] else 'ERR'} {ev['name']}  {json.dumps(ev['arguments'])[:160]}")
        elif ev["kind"] in ("subtask_started", "subtask_finished", "review", "retry", "phase", "warning", "error"):
            st.text(f"--- {ev['kind']}: {json.dumps({k: v for k, v in ev.items() if k not in ('t', 'kind', 'trace')})[:300]}")

if state["status"] == "running" and auto_refresh:
    time.sleep(3)
    st.rerun()
