"""Loom orchestrator: decompose -> execute each subtask with tools -> verify -> retry
-> summarize. Every step is recorded to <workspace>/.loom/runs/<run_id>/."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import playbooks
from .llm import LLM, LLMError
from .tools import ToolRegistry, Workspace, clip, ws_duckdb
from .verify import check_outputs

# ------------------------------------------------------------------ data model


@dataclass
class Subtask:
    id: int
    title: str
    instructions: str
    outputs: list[str] = field(default_factory=list)
    status: str = "pending"  # pending | running | passed | warning | failed
    attempts: int = 0
    summary: str = ""
    issues: list[str] = field(default_factory=list)


@dataclass
class Plan:
    goal: str
    subtasks: list[Subtask]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Plan":
        subs = []
        for i, s in enumerate(d.get("subtasks") or [], 1):
            outs = s.get("outputs") or []
            if isinstance(outs, str):
                outs = [outs]
            subs.append(Subtask(id=i, title=str(s.get("title") or f"Step {i}").strip(),
                                instructions=str(s.get("instructions") or s.get("title") or "").strip(),
                                outputs=[str(o).strip() for o in outs if str(o).strip()]))
        if not subs:
            raise ValueError("plan has no subtasks")
        return cls(goal=str(d.get("goal") or ""), subtasks=subs)


PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "goal": {"type": "string"},
        "subtasks": {
            "type": "array", "minItems": 2, "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "instructions": {"type": "string"},
                    "outputs": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "instructions", "outputs"],
            },
        },
    },
    "required": ["goal", "subtasks"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {"passed": {"type": "boolean"}, "issues": {"type": "array", "items": {"type": "string"}}},
    "required": ["passed", "issues"],
}

PLANNER_SYSTEM = """You are the planner of Loom, a local agent that works inside a project workspace.
Break the user's task into 3-9 sequential subtasks that an executor will carry out with these tools:
{tools}

Rules:
- Each subtask is one concrete step with a clear result. Name the workspace files it must produce in
  "outputs" (relative paths such as clean_orders.py, customer_orders_clean.csv, analytics.duckdb,
  analytics.sql, report.html). Inspection-only steps may write their findings to a .md file.
- Python work: the executor writes a script with write_file, then runs it with run_python.
- Instructions must be specific: which input files, what to compute, what to save where.
- Later subtasks build on earlier outputs; keep file names consistent across subtasks.
- The last subtask produces the final deliverable the user asked for.
Return JSON only."""

EXECUTOR_SYSTEM = """You are the executor of Loom, an agent working inside a local project workspace.
You complete ONE subtask at a time by calling tools. Rules:
- Act, don't describe: call tools to inspect, write files, run scripts and run SQL.
- Paths are relative to the workspace root. Scripts run with the workspace as working directory.
- For Python: write the full script with write_file, then run it with run_python and read the result.
  If it fails, fix the reported line with edit_file(path, line=N, new_text=...) (do not rewrite the whole script) and run it again.
- In code you write, avoid backslashes (they get mangled in tool arguments): in regexes use [.] [0-9]
  [ ] instead of \\. \\d \\s, and use str.replace(old, new, regex=False) for literal characters.
- Check your work (re-read outputs, run a verification query) before finishing.
- Produce every expected output file of the subtask.
- When the subtask is complete, call the finish tool with a factual summary: what you did, the
  key numbers you observed, and the files produced. Do not finish before the outputs exist."""

FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "Declare the current subtask complete.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "what was done, key findings/numbers, files produced"},
            },
            "required": ["summary"],
        },
    },
}

REPEAT_HINTS = {
    "run_python": "Repeating the same fix is not working. Read the exact source line shown above, then fix only "
                  "that line with edit_file - or rewrite the script more simply, without backslashes.",
    "edit_file": "Stop using old_text: use edit_file(path, line=N, end_line=M, new_text=...) with the line numbers shown above, "
                 "or rewrite the whole script with write_file.",
    "run_sql": "Check the table and column names in the DUCKDB DATABASE section and simplify the query.",
    "*": "Change your approach instead of repeating the same call.",
}

REVIEWER_SYSTEM ="""You are the reviewer of Loom. Decide whether a subtask's instructions were
substantively carried out, based on the evidence: automated file checks, the output file contents,
and tool results. Fail ONLY for real defects: a required output missing or wrong, a script error,
numbers that contradict the tool results, or an instruction clearly not done. Do NOT fail for style,
level of detail, wording, abbreviated evidence, or requirements not in the instructions.
Errors from earlier tool calls that a LATER successful call fixed are not defects - judge the final state.
Return JSON: passed (bool) and issues (concrete, fixable problems; empty if passed)."""

SUMMARY_SYSTEM = """You write the final summary of an agent run for the user, in Markdown.
Sections: '## Result' (2-3 sentences), '## What was done' (one bullet per subtask, with key numbers),
'## Deliverables' (bullet list of files), '## Caveats' (only real problems or warnings; 'None' if none).
Only state facts present in the provided notes."""


# ------------------------------------------------------------------ recorder


class Recorder:
    """Writes events.jsonl + state.json for the CLI, the API and the dashboard."""

    def __init__(self, ws: Workspace, run_id: str, task: str, on_event: Callable[[dict], None] | None = None):
        self.dir = ws.root / ".loom" / "runs" / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = self.dir / "events.jsonl"
        self.on_event = on_event
        self.state: dict[str, Any] = {"run_id": run_id, "task": task, "status": "running",
                                      "started": dt.datetime.now().isoformat(timespec="seconds"),
                                      "plan": None, "summary": None, "deliverables": []}
        self.save()

    def emit(self, kind: str, **data: Any) -> None:
        ev = {"t": round(time.time(), 3), "kind": kind, **data}
        with self.events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        if self.on_event:
            self.on_event(ev)

    def save(self) -> None:
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(self.state, indent=2, default=str), encoding="utf-8")
        tmp.replace(self.dir / "state.json")


# ------------------------------------------------------------------ agent


@dataclass
class AgentConfig:
    max_steps: int = 16          # tool-calling turns per subtask attempt
    max_attempts: int = 3        # attempts per subtask (retry after failed verification)
    review: bool = True          # LLM reviewer on top of deterministic checks
    context_chars: int = 40000   # soft budget for a subtask conversation (long contexts decode slower)
    think: bool = True           # let reasoning models think on executor turns
    max_repeat_errors: int = 4   # same tool error this many times -> end the attempt (retry starts fresh)
    think_budget: int = 4096    # max tokens for a thinking turn; on overflow the turn is redone without thinking


class Loom:
    def __init__(self, llm: LLM, ws: Workspace, tools: ToolRegistry, config: AgentConfig | None = None,
                 on_event: Callable[[dict], None] | None = None):
        self.llm, self.ws, self.tools = llm, ws, tools
        self.cfg = config or AgentConfig()
        self.on_event = on_event

    # -------------------------------------------------- planning
    def plan(self, task: str, rec: Recorder | None = None) -> Plan:
        files = "\n".join(self.ws.listing()) or "(empty)"
        user = f"Task:\n{task}\n\nFiles currently in the workspace:\n{files}"
        sys_prompt = PLANNER_SYSTEM.format(tools=self.tools.describe())
        last: Exception | None = None
        for _ in range(2):
            try:
                plan = Plan.from_dict(self.llm.json(sys_prompt, user, PLAN_SCHEMA, max_tokens=3000))
                return plan
            except (LLMError, ValueError) as e:
                last = e
                if rec:
                    rec.emit("warning", message=f"planning attempt failed: {e}")
        # Fallback: one big subtask so the run can still proceed.
        if rec:
            rec.emit("warning", message=f"using single-step fallback plan ({last})")
        return Plan(goal=task, subtasks=[Subtask(1, "Complete the task", task)])

    # -------------------------------------------------- run
    def run(self, task: str, plan: Plan | None = None, run_id: str | None = None) -> dict[str, Any]:
        run_id = run_id or dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        rec = Recorder(self.ws, run_id, task, self.on_event)
        t0 = time.time()
        rec.emit("run_started", task=task, model=self.llm.model, workspace=str(self.ws.root))
        try:
            if plan is None:
                rec.emit("phase", name="planning")
                plan = self.plan(task, rec)
            rec.state["plan"] = asdict(plan)
            rec.save()
            rec.emit("plan", goal=plan.goal, subtasks=[asdict(s) for s in plan.subtasks])

            for st in plan.subtasks:
                try:
                    self._run_subtask(task, plan, st, rec)
                except Exception as e:  # keep going: later subtasks may still succeed
                    st.status, st.issues = "failed", [f"harness error: {type(e).__name__}: {e}"]
                    rec.emit("error", message=f"subtask {st.id} crashed: {e}", trace=traceback.format_exc())
                rec.state["plan"] = asdict(plan)
                rec.save()

            rec.emit("phase", name="final verification")
            final_checks = check_outputs(self.ws, sorted({o for s in plan.subtasks for o in s.outputs}))
            deliverables = [c["path"] for c in final_checks if c["ok"]]
            rec.state["deliverables"] = deliverables
            rec.emit("final_checks", checks=final_checks)

            rec.emit("phase", name="summarizing")
            summary = self._summarize(task, plan, final_checks)
            (rec.dir / "summary.md").write_text(summary, encoding="utf-8")
            statuses = {s.status for s in plan.subtasks}
            status = "failed" if statuses == {"failed"} else (
                "partial" if "failed" in statuses else ("passed_with_warnings" if "warning" in statuses else "passed"))
            rec.state.update(status=status, summary=summary)
        except Exception as e:
            rec.state.update(status="error", error=f"{type(e).__name__}: {e}")
            rec.emit("error", message=str(e), trace=traceback.format_exc())
            status = "error"
        rec.state["seconds"] = round(time.time() - t0, 1)
        rec.state["llm_stats"] = self.llm.stats
        rec.state["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        rec.save()
        rec.emit("run_finished", status=status, seconds=rec.state["seconds"], llm=self.llm.stats)
        return rec.state

    # -------------------------------------------------- subtask
    def _context(self, task: str, plan: Plan, st: Subtask) -> str:
        done = [f"[{s.id}] {s.title} -> {s.status}: {s.summary}" for s in plan.subtasks if s.id < st.id]
        upcoming = [f"[{s.id}] {s.title}" for s in plan.subtasks if s.id > st.id]
        files = "\n".join(self.ws.listing()) or "(empty)"
        parts = [f"OVERALL TASK:\n{task}",
                 "COMPLETED SUBTASKS:\n" + ("\n".join(done) or "(none yet)"),
                 "LATER SUBTASKS (not your job now):\n" + ("\n".join(upcoming) or "(none)"),
                 f"WORKSPACE FILES:\n{files}",
                 *self._db_schemas(),
                 f"CURRENT SUBTASK [{st.id}/{len(plan.subtasks)}]: {st.title}\n{st.instructions}",
                 "EXPECTED OUTPUT FILES: " + (", ".join(st.outputs) or "(none required)")]
        for name, body in playbooks.match(f"{st.title}\n{st.instructions}\n{' '.join(st.outputs)}", self.ws.root):
            parts.append(f"PLAYBOOK ({name}):\n{body}")
        if st.issues:
            parts.append(f"A PREVIOUS ATTEMPT ({st.summary[:400]}) FAILED VERIFICATION. Its files are still in the "
                         "workspace - read and fix them rather than starting over. Problems:\n- "
                         + "\n- ".join(st.issues))
        return "\n\n".join(parts)

    def _db_schemas(self) -> list[str]:
        """Live schema of every DuckDB file, so the model queries real table names."""
        out = []
        for db in sorted(self.ws.root.glob("*.duckdb"))[:3]:
            try:
                con = ws_duckdb(self.ws, db, read_only=True)
                try:
                    rows = con.execute(
                        "select table_name, string_agg(column_name || ' ' || data_type, ', ' order by ordinal_position) "
                        "from information_schema.columns where table_schema='main' group by 1 order by 1").fetchall()
                finally:
                    con.close()
                body = "\n".join(f"  table {t}: {cols}" for t, cols in rows) or "  (no tables)"
                out.append(f"DUCKDB DATABASE {db.name} (use database='{db.name}' and these exact table names):\n{body}")
            except Exception as e:
                out.append(f"DUCKDB DATABASE {db.name}: could not read schema ({e})")
        return out

    def _snapshot(self, rec: Recorder, st: Subtask) -> Path:
        snap = rec.dir / "snapshots" / f"subtask{st.id}_attempt{st.attempts}"
        for o in st.outputs:
            src = self.ws.root / o
            if src.is_file():
                dst = snap / o
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        return snap

    def _restore(self, snap: Path, st: Subtask) -> None:
        for o in st.outputs:
            src = snap / o
            if src.is_file():
                shutil.copy2(src, self.ws.root / o)

    def _run_subtask(self, task: str, plan: Plan, st: Subtask, rec: Recorder) -> None:
        best: dict[str, Any] | None = None  # last attempt whose outputs passed the hard checks
        review_retries = 0
        while st.attempts < self.cfg.max_attempts:
            st.attempts += 1
            st.status = "running"
            rec.state["plan"] = asdict(plan)
            rec.save()
            rec.emit("subtask_started", id=st.id, title=st.title, attempt=st.attempts)
            evidence: list[dict] = []
            summary = self._act(task, plan, st, rec, evidence)

            checks = check_outputs(self.ws, st.outputs)
            hard_fail = [f"{c['path']}: {c['detail']}" for c in checks if not c["ok"]]
            rec.emit("checks", id=st.id, checks=checks)

            review = {"passed": not hard_fail, "issues": []}
            if self.cfg.review:
                review = self._review(st, summary, checks, evidence)
                rec.emit("review", id=st.id, **review)

            st.summary = summary
            issues = hard_fail + [i for i in review.get("issues", []) if i]
            last = st.attempts >= self.cfg.max_attempts
            if not hard_fail:
                best = {"snap": self._snapshot(rec, st), "summary": summary, "issues": issues}
                if review.get("passed", True):
                    st.status, st.issues = "passed", []
                    break
                # Outputs pass the hard checks; only the LLM reviewer objects. That earns at most
                # one retry - a small reviewer is noisy, and retries can make good outputs worse.
                if last or review_retries >= 1:
                    st.status, st.issues = "warning", issues
                    break
                review_retries += 1
            elif best is not None:
                # This attempt broke outputs that an earlier attempt got right: never regress.
                self._restore(best["snap"], st)
                rec.emit("restored", id=st.id, snapshot=str(best["snap"]), reason=hard_fail)
                st.status, st.summary, st.issues = "warning", best["summary"], best["issues"]
                break
            elif last:
                st.status, st.issues = "failed", issues
                break
            st.issues = issues
            rec.emit("retry", id=st.id, issues=issues)
        rec.emit("subtask_finished", id=st.id, status=st.status, summary=st.summary, issues=st.issues)

    def _trim(self, messages: list[dict[str, Any]]) -> None:
        """Keep the conversation under budget by shrinking old tool results."""
        total = sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls", ""))) for m in messages)
        for m in messages[2:-6]:
            if total <= self.cfg.context_chars:
                break
            if m["role"] == "tool" and len(m["content"]) > 400:
                total -= len(m["content"]) - 300
                m["content"] = m["content"][:300] + "\n...[older output elided]"

    def _act(self, task: str, plan: Plan, st: Subtask, rec: Recorder, evidence: list[str]) -> str:
        tools = self.tools.schemas() + [FINISH_TOOL]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": EXECUTOR_SYSTEM},
            {"role": "user", "content": self._context(task, plan, st)},
        ]
        nudges = 0
        errors_seen: dict[tuple[str, str], int] = {}
        think = self.cfg.think
        for step in range(1, self.cfg.max_steps + 1):
            self._trim(messages)
            try:
                reply = self.llm.chat(messages, tools=tools, think=think,
                                      max_tokens=self.cfg.think_budget if think else None)
            except LLMError as e:
                # Fail this attempt (verification + retry with a fresh conversation), not the run.
                rec.emit("warning", message=f"subtask {st.id}: LLM request failed: {str(e)[:300]}")
                return f"(attempt aborted: LLM request failed: {str(e)[:200]})"
            rec.emit("llm", id=st.id, step=step, content=reply.content[:2000], reasoning=reply.reasoning[:1500],
                     tool_calls=[{"name": c.name, "arguments": c.arguments} for c in reply.tool_calls],
                     seconds=round(reply.seconds, 1), usage=reply.usage, think=think,
                     finish_reason=reply.finish_reason)
            if reply.finish_reason == "length" and any(c.parse_error for c in reply.tool_calls):
                rec.emit("warning", message=f"subtask {st.id}: tool call was cut off at the token limit"
                                            + ("; redoing the turn without thinking" if think else ""))
                if think:
                    think = False
                    continue
                messages.append({"role": "user", "content": "Your last tool call was cut off by the output "
                                 "limit. Write a shorter file, or split it into smaller files."})
                continue
            if not reply.tool_calls:
                if reply.finish_reason == "length":
                    if think:
                        # Reasoning ran away and used the whole token budget: redo this turn without it.
                        think = False
                        rec.emit("warning", message=f"subtask {st.id}: reply hit max_tokens while reasoning; "
                                                    "retrying the turn with thinking disabled")
                        continue
                    messages.append({"role": "user", "content": "Your reply was cut off. Make a smaller tool call "
                                                                "(e.g. write a shorter script)."})
                    continue
                nudges += 1
                if nudges > 2:
                    return reply.content or "(executor stopped without a summary)"
                messages.append(reply.as_message())
                messages.append({"role": "user", "content":
                                 "Continue by calling a tool. If the subtask is fully complete and every expected "
                                 "output file exists, call finish with your summary."})
                continue
            # Once reasoning has run away in this attempt, it stays off (it tends to repeat).
            messages.append(reply.as_message())
            finished: str | None = None
            stuck: str | None = None
            for call in reply.tool_calls:
                if call.name == "finish":
                    missing = [o for o in st.outputs if not (self.ws.root / o).exists()]
                    if missing and nudges < 3:
                        nudges += 1
                        out = f"Cannot finish yet: expected outputs missing: {', '.join(missing)}. Create them first."
                    else:
                        finished = str(call.arguments.get("summary") or reply.content or "done")
                        out = "Subtask marked complete."
                    ok = finished is not None
                elif call.parse_error:
                    out, ok = f"ERROR: {call.parse_error}. Send valid JSON arguments.", False
                else:
                    out, ok = self.tools.call(call.name, call.arguments)
                    if not ok:
                        sig = (call.name, _error_signature(out))
                        errors_seen[sig] = errors_seen.get(sig, 0) + 1
                        if errors_seen[sig] >= 2:
                            out += f"\n\nNOTE FROM LOOM: this exact error has now happened {errors_seen[sig]} times. "
                            out += REPEAT_HINTS.get(call.name, REPEAT_HINTS["*"])
                            rec.emit("warning", message=f"subtask {st.id}: repeated error x{errors_seen[sig]}: {sig[1]}")
                        if errors_seen[sig] >= self.cfg.max_repeat_errors:
                            stuck = f"(attempt stopped: same error {errors_seen[sig]} times: {sig[1]})"
                rec.emit("tool", id=st.id, step=step, name=call.name,
                         arguments={k: (v if len(str(v)) < 1500 else str(v)[:1500] + "...")
                                    for k, v in call.arguments.items()},
                         ok=ok, output=out[:3000])
                if call.name != "finish":
                    evidence.append({"name": call.name, "args": call.arguments, "ok": ok,
                                     "text": f"{call.name}({_short_args(call.arguments)}) -> "
                                             f"{'ok' if ok else 'ERROR'}\n{clip(out, 900)}"})
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": out})
            if finished is not None:
                return finished
            if stuck:
                rec.emit("warning", message=f"subtask {st.id}: {stuck}")
                return stuck
        return "(step limit reached before finish was called)"

    @staticmethod
    def _final_state_evidence(evidence: list[dict]) -> list[str]:
        """Drop failed calls that a later successful call of the same kind/target superseded
        (e.g. a script run that errored before the fix), so the reviewer judges the end state."""
        def key(e):
            a = e["args"]
            return (e["name"], a.get("path") or a.get("database") or "")
        kept = []
        for i, e in enumerate(evidence):
            if not e["ok"] and any(later["ok"] and key(later) == key(e) for later in evidence[i + 1:]):
                continue
            kept.append(e["text"])
        return kept

    def _review(self, st: Subtask, summary: str, checks: list[dict], evidence: list[dict]) -> dict[str, Any]:
        ev = "\n\n".join(self._final_state_evidence(evidence)[-8:]) or "(no tool calls)"
        contents = []
        for o in st.outputs:  # let the reviewer read what was actually produced
            p = self.ws.root / o
            if p.is_file() and p.suffix.lower() in (".md", ".txt", ".sql", ".py", ".json"):
                contents.append(f"--- {o} ---\n{clip(p.read_text(encoding='utf-8', errors='replace'), 3500)}")
            elif p.is_file() and p.suffix.lower() == ".csv":
                head = "".join(p.open(encoding="utf-8", errors="replace").readlines()[:6])
                contents.append(f"--- {o} (first lines) ---\n{head}")
        user = (f"SUBTASK: {st.title}\nINSTRUCTIONS: {st.instructions}\nEXPECTED OUTPUTS: {st.outputs}\n\n"
                f"AUTOMATED FILE CHECKS:\n{json.dumps(checks, indent=1)}\n\n"
                f"OUTPUT FILE CONTENTS:\n{chr(10).join(contents) or '(none readable)'}\n\n"
                f"EXECUTOR SUMMARY:\n{summary}\n\nLAST TOOL RESULTS (may be abbreviated):\n{clip(ev, 7000)}")
        try:
            r = self.llm.json(REVIEWER_SYSTEM, user, REVIEW_SCHEMA, max_tokens=800)
            return {"passed": bool(r.get("passed")), "issues": [str(i) for i in r.get("issues") or []][:6]}
        except LLMError as e:
            return {"passed": True, "issues": [], "note": f"review skipped: {e}"}

    def _summarize(self, task: str, plan: Plan, checks: list[dict]) -> str:
        notes = "\n".join(f"[{s.id}] {s.title} | status={s.status} | attempts={s.attempts}\n  summary: {s.summary}"
                          + (f"\n  issues: {s.issues}" if s.issues else "") for s in plan.subtasks)
        files = "\n".join(f"- {c['path']}: {'OK' if c['ok'] else 'MISSING/INVALID'} ({c['detail']})" for c in checks)
        user = f"TASK:\n{task}\n\nSUBTASK NOTES:\n{notes}\n\nOUTPUT FILE CHECKS:\n{files}"
        if self.llm.supports_no_think:
            user += "\n/no_think"
        try:
            reply = self.llm.chat([{"role": "system", "content": SUMMARY_SYSTEM}, {"role": "user", "content": user}],
                                  max_tokens=1500)
            if reply.content.strip():
                return reply.content.strip()
        except LLMError:
            pass
        return f"## Result\nRun finished.\n\n## Subtasks\n{notes}\n\n## Deliverables\n{files}"


def _error_signature(out: str) -> str:
    """The line that names the error (e.g. 'IndentationError: unexpected indent'), for
    detecting a model that keeps making the same mistake."""
    import re
    for line in reversed(out.splitlines()):
        if re.match(r"\s*\w*(Error|Exception)\b.*:", line):
            return line.strip()[:160]
    return out.strip().splitlines()[0][:160] if out.strip() else ""


def _short_args(args: dict[str, Any]) -> str:
    s = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in args.items())
    return s[:200]


def load_plan(path: str | Path) -> Plan:
    return Plan.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
