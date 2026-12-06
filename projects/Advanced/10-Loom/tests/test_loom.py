import json
import sys
from pathlib import Path

import pytest

from loom.agent import AgentConfig, Loom, Plan
from loom.demo import make_orders
from loom.llm import LLMError, LLMReply, ToolCall, extract_json
from loom.mcp import MCPClient, attach_mcp_servers
from loom.tools import ToolRegistry, Workspace, build_local_tools
from loom.verify import check_file


@pytest.fixture
def ws(tmp_path):
    w = Workspace(tmp_path)
    make_orders(tmp_path / "customer_orders.csv")
    return w


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('<think>hmm</think> sure: {"a": [1,2]} done') == {"a": [1, 2]}


def test_sandbox(ws):
    reg = build_local_tools(ws)
    out, ok = reg.call("read_file", {"path": "../outside.txt"})
    assert not ok and "outside the workspace" in out


def test_inspect_csv_finds_problems(ws):
    out, ok = build_local_tools(ws).call("inspect_csv", {"path": "customer_orders.csv"})
    assert ok
    assert "exact duplicate rows: 15" in out
    assert "INVALID emails" in out and "NEGATIVE" in out and "UNPARSEABLE" in out


def test_python_sql_report_and_checks(ws):
    reg = build_local_tools(ws)
    reg.call("write_file", {"path": "clean.py", "content":
             "import pandas as pd, duckdb\n"
             "df = pd.read_csv('customer_orders.csv').drop_duplicates()\n"
             "df.to_csv('clean.csv', index=False)\n"
             "con = duckdb.connect('analytics.duckdb')\n"
             "con.execute(\"create or replace table orders as select * from read_csv_auto('clean.csv')\")\n"
             "print(len(df))\n"})
    out, ok = reg.call("run_python", {"path": "clean.py"})
    assert ok and "exit code: 0" in out
    assert check_file(ws, "clean.py")["ok"]
    assert check_file(ws, "analytics.duckdb")["ok"]
    out, ok = reg.call("run_sql", {"sql": "select country, count(*) n from orders group by 1 order by 2 desc"})
    assert ok and "row(s)" in out
    # relative CSV paths in SQL resolve against the workspace, not the process cwd
    out, ok = reg.call("run_sql", {"sql": "select count(*) as n from read_csv_auto('customer_orders.csv')"})
    assert ok and "621" in out, out
    out, ok = reg.call("run_python", {"path": "missing_dep.py"})
    assert not ok
    reg.call("write_file", {"path": "bad.py", "content": "import pandas as pd\nx = 1\npd.Series(['a']).astype(float)\n"})
    out, ok = reg.call("run_python", {"path": "bad.py"})
    assert not ok and "bad.py" in out and "line 3" in out and "ValueError" in out
    assert "site-packages" not in out, out
    # a stray top-level leading space is auto-fixed on write; real block indentation is untouched
    out, ok = reg.call("write_file", {"path": "ind.py", "content": "import os\n\n x = 1\nprint(x)\n"})
    assert ok and "auto-fixed 1" in out, out
    from loom.tools import fix_stray_indent
    good = "def f():\n    return 1\nx = (1,\n 2)\n"
    assert fix_stray_indent(good) == (good, 0)
    # an indentation error that is not a stray space is reported with the exact line
    (ws.root / "ind2.py").write_text("if True:\nx = 1\n")
    out, ok = reg.call("run_python", {"path": "ind2.py"})
    assert not ok and "'x = 1'" in out, out
    out, ok = reg.call("run_python", {"path": "ind.py"})
    assert ok and "1" in out
    out, ok = reg.call("edit_file", {"path": "ind.py", "old_text": "nope", "new_text": "x"})
    assert not ok
    out, ok = reg.call("edit_file", {"path": "ind.py", "line": 4, "new_text": "print(x + 1)"})
    assert ok and "was:\nprint(x)" in out, out
    assert "2" in reg.call("run_python", {"path": "ind.py"})[0]
    assert not reg.call("edit_file", {"path": "ind.py", "line": 99, "new_text": "x"})[1]
    # .sql outputs are executed against the workspace database
    (ws.root / "a.sql").write_text("-- name: total\nSELECT count(*) FROM orders;\n-- name: bad\nSELECT * FROM nope;")
    c = check_file(ws, "a.sql")
    assert not c["ok"] and "1 FAILED" in c["detail"], c
    (ws.root / "a.sql").write_text("-- name: total\nSELECT count(*) FROM orders;")
    assert check_file(ws, "a.sql")["ok"]
    out, ok = reg.call("build_html_report", {
        "path": "report.html", "title": "T", "summary": "- a\n- b",
        "sections": [{"heading": "By country", "text": "Counts.", "sql": "select country, count(*) n from orders group by 1"},
                     {"heading": "Notes", "text": "Plain text"}]})
    assert ok, out
    html = (ws.root / "report.html").read_text(encoding="utf-8")
    assert 'class="bar"' in html and "<table>" in html
    assert check_file(ws, "report.html")["ok"]


def test_sql_file_sections_and_residual_check(ws):
    from loom.report import sections_from_sql_file
    secs = sections_from_sql_file("-- name: A\nSELECT 1;\n\n-- name: B\nSELECT\n  2;\n\nCREATE TABLE x(i int);\n-- C\nSELECT 3")
    assert [s["heading"] for s in secs] == ["A", "B", "C"]
    # the raw demo file is dirty; a "clean" copy of it must fail verification with concrete issues
    (ws.root / "orders_clean.csv").write_bytes((ws.root / "customer_orders.csv").read_bytes())
    c = check_file(ws, "orders_clean.csv")
    assert not c["ok"] and "duplicate" in c["detail"] and "case variants" in c["detail"], c


def test_unrun_script_fails_check(ws):
    (ws.root / "x.py").write_text("print(1)")
    assert not check_file(ws, "x.py")["ok"]


class ScriptedLLM:
    """Plays back executor turns; the reviewer and summary calls get fixed answers."""
    model = "fake"
    supports_no_think = False

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []
        self.stats = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0}

    def chat(self, messages, tools=None, **kw):
        self.stats["calls"] += 1
        if tools is None:
            return LLMReply("## Result\nDone.")
        self.seen.append(json.dumps(messages))
        name, args = self.turns.pop(0)
        if name == "__error__":
            raise LLMError("HTTP 500: Failed to parse tool call arguments as JSON")
        if name == "__truncated__":
            return LLMReply("", [ToolCall("t1", "write_file", {}, '{"path": "x.py", "content": "imp',
                                          parse_error="arguments are not valid JSON")], finish_reason="length")
        return LLMReply("", [ToolCall(f"c{len(self.turns)}", name, args, json.dumps(args))])

    reviews: list = []

    def json(self, system, user, schema, **kw):
        if self.reviews:
            return self.reviews.pop(0)
        return {"passed": True, "issues": []}


def test_agent_loop_with_retry(ws):
    turns = [
        # subtask 1, attempt 1: finishes without running the script -> check fails -> retry
        ("write_file", {"path": "s.py", "content": "open('out.txt','w').write('hi')"}),
        ("finish", {"summary": "wrote script"}),
        # attempt 2: runs it
        ("run_python", {"path": "s.py"}),
        ("finish", {"summary": "ran script, out.txt written"}),
        # subtask 2
        ("read_file", {"path": "out.txt"}),
        ("finish", {"summary": "verified"}),
    ]
    plan = Plan.from_dict({"goal": "g", "subtasks": [
        {"title": "make", "instructions": "write and run s.py", "outputs": ["s.py"]},
        {"title": "check", "instructions": "read out.txt", "outputs": []}]})
    events = []
    loom = Loom(ScriptedLLM(turns), ws, build_local_tools(ws), AgentConfig(max_attempts=2),
                on_event=events.append)
    state = loom.run("task", plan=plan)
    assert state["status"] == "passed", state
    assert plan.subtasks[0].attempts == 2
    assert any(e["kind"] == "retry" for e in events)
    run_dir = ws.root / ".loom" / "runs" / state["run_id"]
    assert (run_dir / "events.jsonl").exists() and (run_dir / "summary.md").exists()


def test_truncated_call_and_llm_error_recovery(ws):
    turns = [
        ("__truncated__", None),   # cut off mid tool call -> turn redone without thinking
        ("__error__", None),       # server 500 -> attempt aborted, not the run
        # attempt 2, fresh conversation
        ("write_file", {"path": "a.txt", "content": "ok"}),
        ("finish", {"summary": "wrote a.txt"}),
    ]
    plan = Plan.from_dict({"goal": "g", "subtasks": [
        {"title": "write", "instructions": "write a.txt", "outputs": ["a.txt"]},
        {"title": "noop", "instructions": "nothing", "outputs": []}]})
    llm = ScriptedLLM(turns + [("finish", {"summary": "nothing to do"})])
    state = Loom(llm, ws, build_local_tools(ws), AgentConfig(max_attempts=2)).run("t", plan=plan)
    assert state["status"] == "passed", state
    assert plan.subtasks[0].attempts == 2
    assert not any('"imp' in s for s in llm.seen), "malformed arguments were echoed into history"


def test_repeated_error_stops_attempt(ws):
    (ws.root / "s.py").write_text("x = 1\n")
    bad = ("edit_file", {"path": "s.py", "old_text": "y = 2", "new_text": "y = 3"})
    turns = [bad] * 4 + [("write_file", {"path": "out.txt", "content": "ok"}), ("finish", {"summary": "done"})]
    plan = Plan.from_dict({"goal": "g", "subtasks": [
        {"title": "t", "instructions": "make out.txt", "outputs": ["out.txt"]}]})
    events = []
    llm = ScriptedLLM(turns)
    state = Loom(llm, ws, build_local_tools(ws), AgentConfig(max_attempts=2, max_steps=10),
                 on_event=events.append).run("t", plan=plan)
    assert state["status"] == "passed"
    assert plan.subtasks[0].attempts == 2  # attempt 1 cut off after 4 identical errors
    assert any("attempt stopped" in e.get("message", "") for e in events)


def test_retry_never_regresses_good_outputs(ws):
    turns = [
        ("write_file", {"path": "out.txt", "content": "good result"}),
        ("finish", {"summary": "wrote good result"}),
        # reviewer objects -> one retry, which breaks the file
        ("write_file", {"path": "out.txt", "content": ""}),
        ("finish", {"summary": "rewrote"}),
    ]
    plan = Plan.from_dict({"goal": "g", "subtasks": [
        {"title": "t", "instructions": "write out.txt", "outputs": ["out.txt"]}]})
    llm = ScriptedLLM(turns)
    llm.reviews = [{"passed": False, "issues": ["could be better"]}]
    events = []
    Loom(llm, ws, build_local_tools(ws), AgentConfig(max_attempts=3), on_event=events.append).run("t", plan=plan)
    st = plan.subtasks[0]
    assert st.status == "warning" and st.attempts == 2
    assert (ws.root / "out.txt").read_text() == "good result"
    assert any(e["kind"] == "restored" for e in events)


def test_api_routes(ws):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from loom.api import app
    c = TestClient(app)
    assert c.get("/runs", params={"workspace": str(ws.root)}).json() == []
    assert c.get("/files/..%2Fsecret", params={"workspace": str(ws.root)}).status_code == 400
    assert c.get("/files/customer_orders.csv", params={"workspace": str(ws.root)}).status_code == 200


def test_mcp_roundtrip(ws, tmp_path):
    cfg = tmp_path / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"loomtools": {
        "command": sys.executable, "args": ["-m", "loom.cli", "mcp-serve", "-w", str(ws.root)],
        "cwd": str(Path(__file__).resolve().parents[1])}}}))
    reg = ToolRegistry()
    clients = attach_mcp_servers(reg, cfg)
    try:
        assert "loomtools__inspect_csv" in reg.tools
        out, ok = reg.call("loomtools__inspect_csv", {"path": "customer_orders.csv"})
        assert ok and "exact duplicate rows" in out
        out, ok = reg.call("loomtools__read_file", {"path": "missing.txt"})
        assert not ok
    finally:
        for c in clients:
            c.close()
