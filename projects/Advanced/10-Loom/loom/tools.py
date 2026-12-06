"""Local tools the agent can call. Every path is resolved inside the workspace."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_OUTPUT = 6000  # characters of tool output returned to the model


def clip(text: str, limit: int = MAX_OUTPUT) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n... [{len(text) - limit} chars truncated] ...\n{text[-tail:]}"


def condense_traceback(stderr: str, script_name: str) -> str:
    """Keep the frames from the user's script (with their code line) and the final
    exception; drop library internals a small model doesn't need."""
    lines = stderr.rstrip().splitlines()
    first_tb = min(i for i, l in enumerate(lines) if l.startswith("Traceback"))
    pre = [l for l in lines[:first_tb] if l.strip()][-5:]  # warnings printed before any traceback
    tb = lines[first_tb:]  # may hold chained tracebacks ("During handling of the above exception...")
    keep: list[str] = []
    for i, l in enumerate(tb):
        if l.strip().startswith("File ") and script_name in l and l.strip() not in keep:
            keep.append(l.strip())
            if i + 1 < len(tb) and not tb[i + 1].strip().startswith("File "):
                keep.append("    " + tb[i + 1].strip())
    tail = [l for l in tb[-4:] if l.strip() and not l.strip().startswith(("File ", "^", "~"))]
    err = tail[-1] if tail else tb[-1]
    return "\n".join(pre + keep + [err])


def fix_stray_indent(src: str) -> tuple[str, int]:
    """Small models sometimes emit ' x = 1' (one stray space) at top level. If the source
    fails to compile with an indentation error, drop single leading spaces on lines that
    follow a top-level, non-block line; keep the result only if it then compiles."""
    try:
        compile(src, "<check>", "exec")
        return src, 0
    except IndentationError:
        pass
    except SyntaxError:
        return src, 0
    lines = src.split("\n")
    fixed, prev, n = [], "", 0
    for l in lines:
        if (re.match(r"^ \S", l) and prev and not prev[0].isspace()
                and not prev.rstrip().endswith((":", "\\", ",", "(", "[", "{"))):
            l, n = l[1:], n + 1
        fixed.append(l)
        if l.strip() and not l.lstrip().startswith("#"):
            prev = l
    out = "\n".join(fixed)
    try:
        compile(out, "<check>", "exec")
        return out, n
    except SyntaxError:
        return src, 0


class ToolError(Exception):
    """An error reported back to the model (not a harness crash)."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., str]
    source: str = "local"

    def schema(self) -> dict[str, Any]:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


@dataclass
class Workspace:
    root: Path
    # Results of run_python, keyed by workspace-relative script path -> last exit code.
    script_runs: dict[str, int] = field(default_factory=dict)
    sql_runs: int = 0

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, rel: str) -> Path:
        if not rel or not str(rel).strip():
            raise ToolError("path is empty")
        p = (self.root / str(rel).strip()).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"path {rel!r} is outside the workspace")
        return p

    def rel(self, p: Path) -> str:
        return p.resolve().relative_to(self.root).as_posix()

    def listing(self, max_items: int = 200) -> list[str]:
        out = []
        for p in sorted(self.root.rglob("*")):
            r = self.rel(p)
            if r.startswith(".loom") or "__pycache__" in r or not p.is_file():
                continue
            out.append(f"{r} ({p.stat().st_size} bytes)")
            if len(out) >= max_items:
                break
        return out


def ws_duckdb(ws: "Workspace", path: Path, read_only: bool = False):
    """DuckDB connection whose relative file paths (read_csv_auto('x.csv'), COPY ... TO)
    resolve against the workspace instead of the process working directory."""
    import duckdb
    con = duckdb.connect(str(path), read_only=read_only)
    root = str(ws.root).replace("'", "''")
    con.execute(f"SET file_search_path = '{root}'")
    return con


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    def describe(self) -> str:
        return "\n".join(f"- {t.name}: {t.description.splitlines()[0]}" for t in self.tools.values())

    def call(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Returns (output, ok). Never raises for tool-level errors."""
        tool = self.tools.get(name)
        if tool is None:
            return f"ERROR: unknown tool {name!r}. Available: {', '.join(self.tools)}", False
        try:
            return clip(str(tool.fn(**args))), True
        except ToolError as e:
            return f"ERROR: {e}", False
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}. Expected schema: {json.dumps(tool.parameters)}", False
        except Exception as e:  # tool bug or library error: report it to the model
            return f"ERROR: {type(e).__name__}: {e}", False


# --------------------------------------------------------------------------- tools

def build_local_tools(ws: Workspace, python: str | None = None, exec_timeout: int = 300) -> ToolRegistry:
    import pandas as pd

    python = python or sys.executable
    reg = ToolRegistry()

    def list_files(path: str = ".") -> str:
        base = ws.path(path or ".")
        if not base.exists():
            raise ToolError(f"{path} does not exist")
        items = ws.listing() if base == ws.root else [
            f"{ws.rel(p)} ({p.stat().st_size} bytes)" for p in sorted(base.rglob("*")) if p.is_file()]
        return "\n".join(items) or "(empty)"

    def read_file(path: str, max_chars: int = 5000) -> str:
        p = ws.path(path)
        if not p.is_file():
            raise ToolError(f"{path} is not a file")
        text = p.read_text(encoding="utf-8", errors="replace")
        return clip(text, int(max_chars))

    def _autofix_py(p: Path) -> str:
        if p.suffix != ".py":
            return ""
        src = p.read_text(encoding="utf-8")
        fixed, n = fix_stray_indent(src)
        if n:
            p.write_text(fixed, encoding="utf-8")
            return f"\n(Loom auto-fixed {n} stray leading space(s) that caused an IndentationError)"
        return ""

    def write_file(path: str, content: str) -> str:
        p = ws.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        note = _autofix_py(p)
        return f"wrote {ws.rel(p)} ({p.stat().st_size} bytes, {content.count(chr(10)) + 1} lines)" + note

    def edit_file(path: str, new_text: str, old_text: str | None = None,
                  line: int | None = None, end_line: int | None = None) -> str:
        p = ws.path(path)
        if not p.is_file():
            raise ToolError(f"{path} not found")
        text = p.read_text(encoding="utf-8")
        if line is not None:  # line mode: replace lines line..end_line (1-based, inclusive)
            lines = text.splitlines()
            a, b = int(line), int(end_line or line)
            if not (1 <= a <= b <= len(lines)):
                raise ToolError(f"line range {a}-{b} is outside the file (1-{len(lines)})")
            old = lines[a - 1:b]
            lines[a - 1:b] = new_text.splitlines()
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return (f"edited {ws.rel(p)}: replaced line(s) {a}-{b}\nwas:\n" + "\n".join(old) +
                    "\nnow:\n" + new_text + _autofix_py(p))
        if not old_text:
            raise ToolError("give old_text (exact snippet) or line (+ optional end_line)")
        n = text.count(old_text)
        if n == 0:
            import difflib
            lines = text.splitlines()
            first = (old_text.strip().splitlines() or [""])[0]
            close = difflib.get_close_matches(first, [l.strip() for l in lines], n=2, cutoff=0.3)
            hint = ""
            if close:
                idx = [i for i, l in enumerate(lines) if l.strip() in close][:2]
                hint = "\nClosest actual line(s), exactly as in the file:\n" + "\n".join(
                    f"  line {i + 1}: {lines[i]!r}" for i in idx)
                hint += (f"\nEasiest fix: edit_file(path, line={idx[0] + 1}, new_text=<the corrected line>) - "
                         "line mode needs no old_text.")
            raise ToolError("old_text not found in the file (it must match exactly, including spaces)." + hint)
        if n > 1:
            raise ToolError(f"old_text occurs {n} times; include more surrounding text so it is unique")
        p.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"edited {ws.rel(p)}: replaced {len(old_text)} chars with {len(new_text)} chars" + _autofix_py(p)

    def inspect_csv(path: str, max_unique: int = 20) -> str:
        p = ws.path(path)
        if not p.is_file():
            raise ToolError(f"{path} not found")
        raw = pd.read_csv(p, dtype=str, keep_default_na=False)
        n = len(raw)
        lines = [f"file: {ws.rel(p)}", f"rows: {n}, columns: {len(raw.columns)}",
                 f"exact duplicate rows: {int(raw.duplicated().sum())}"]
        for col in raw.columns:
            # Only key-like id columns (mostly unique) are duplicate checks; foreign keys
            # such as customer_id repeat by design.
            if re.search(r"(^|_)id$", col.lower()) and n and raw[col].nunique() / n >= 0.9:
                dup_keys = raw[col][raw[col].duplicated(keep=False)]
                exact = raw[raw.duplicated(keep=False)][col]
                conflicting = dup_keys[~dup_keys.index.isin(exact.index)].nunique()
                lines.append(f"key column {col!r}: {dup_keys.nunique()} values appear more than once; "
                             f"{dup_keys.nunique() - conflicting} only as exact duplicate rows, "
                             f"{conflicting} with CONFLICTING data in other columns")
        lines.append("\ncolumn profile:")
        for col in raw.columns:
            s = raw[col].str.strip()
            blank = s.isin(["", "NA", "N/A", "null", "NULL", "None", "nan", "NaN"])
            vals = s[~blank]
            info = [f"missing/blank={int(blank.sum())}", f"unique={vals.nunique()}"]
            num = pd.to_numeric(vals.str.replace(r"[$,]", "", regex=True), errors="coerce")
            num_ok = num.notna().mean() if len(vals) else 0
            if num_ok >= 0.8:
                info.append(f"numeric: min={num.min():g} max={num.max():g} mean={num.mean():.2f}")
                if (num < 0).any():
                    info.append(f"NEGATIVE values={int((num < 0).sum())}")
                if (num == 0).any():
                    info.append(f"ZERO values={int((num == 0).sum())}")
                if num_ok < 1:
                    bad = vals[num.isna()].unique()[:5]
                    info.append(f"NON-NUMERIC values={int(num.isna().sum())} e.g. {list(bad)}")
                if vals.str.contains(r"[$,]").any():
                    info.append("contains currency symbols/commas")
            if "date" in col.lower() or "time" in col.lower():
                d = pd.to_datetime(vals, errors="coerce", format="mixed")
                info.append(f"date range={d.min()} .. {d.max()}, UNPARSEABLE={int(d.isna().sum())}")
                if d.notna().any() and (d > pd.Timestamp.now()).any():
                    info.append(f"FUTURE dates={int((d > pd.Timestamp.now()).sum())}")
            if "email" in col.lower():
                bad = ~vals.str.match(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
                info.append(f"INVALID emails={int(bad.sum())} e.g. {list(vals[bad].unique()[:3])}")
            if vals.nunique() <= max_unique:
                counts = vals.value_counts().head(max_unique).to_dict()
                info.append(f"values={counts}")
                lowered = vals.str.lower().str.strip().nunique()
                if lowered < vals.nunique():
                    info.append("INCONSISTENT case/whitespace variants")
            ws_issue = int((raw[col] != raw[col].str.strip()).sum())
            if ws_issue:
                info.append(f"leading/trailing whitespace={ws_issue}")
            lines.append(f"- {col}: " + "; ".join(info))
        lines.append("\nfirst 5 rows:\n" + raw.head(5).to_csv(index=False))
        return "\n".join(lines)

    def run_python(path: str, args: list[str] | None = None, timeout: int | None = None) -> str:
        p = ws.path(path)
        if not p.is_file():
            raise ToolError(f"{path} not found - write it with write_file first")
        t0 = time.time()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
        try:
            proc = subprocess.run([python, str(p), *[str(a) for a in (args or [])]], cwd=ws.root,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=timeout or exec_timeout, env=env)
        except subprocess.TimeoutExpired:
            ws.script_runs[ws.rel(p)] = -1
            raise ToolError(f"timed out after {timeout or exec_timeout}s")
        ws.script_runs[ws.rel(p)] = proc.returncode
        out = [f"exit code: {proc.returncode} ({time.time() - t0:.1f}s)"]
        if proc.stdout.strip():
            out.append("stdout:\n" + clip(proc.stdout, 4000))
        if proc.returncode != 0 and "Traceback" in proc.stderr:
            out.append("error (condensed):\n" + condense_traceback(proc.stderr, p.name))
            if re.search(r"^KeyError:", proc.stderr, re.M):
                # Usually a guessed column name: show the real ones of the CSVs this script reads.
                src = p.read_text(encoding="utf-8", errors="replace")
                for name in dict.fromkeys(re.findall(r"""read_csv\(\s*['"]([^'"]+)['"]""", src)):
                    try:
                        cols = list(pd.read_csv(ws.path(name), nrows=0).columns)
                        out.append(f"columns in {name}: {cols}")
                    except Exception:
                        pass
        elif proc.stderr.strip():
            out.append("stderr:\n" + clip(proc.stderr, 3000))
        if proc.returncode != 0:
            # Python normalises indentation when printing source lines: show the real line.
            m = re.search(r'File "[^"]*' + re.escape(p.name) + r'", line (\d+)', proc.stderr)
            if m and re.search(r"(SyntaxError|IndentationError|TabError)", proc.stderr):
                src = p.read_text(encoding="utf-8", errors="replace").splitlines()
                n = int(m.group(1))
                ctx = [f"  {i + 1:>4}: {src[i]!r}" for i in range(max(0, n - 3), min(len(src), n + 1))]
                out.append(f"exact source around line {n} (repr shows leading spaces):\n" + "\n".join(ctx))
        if proc.returncode != 0:
            raise ToolError("script failed - " + "\n".join(out) + "\nFix the script and run it again.")
        return "\n".join(out)

    def _connect(database: str):
        import duckdb
        p = ws.path(database)
        p.parent.mkdir(parents=True, exist_ok=True)
        return ws_duckdb(ws, p)

    def run_sql(sql: str, database: str = "analytics.duckdb", max_rows: int = 40) -> str:
        con = _connect(database)
        try:
            cur = con.execute(sql)
            ws.sql_runs += 1
            if cur.description is None:
                return "OK (no result set)"
            cols = [d[0] for d in cur.description]
            rows = cur.fetchmany(int(max_rows) + 1)
            df = pd.DataFrame(rows[: int(max_rows)], columns=cols)
            more = " (more rows truncated)" if len(rows) > int(max_rows) else ""
            return f"{len(df)} row(s){more}\n" + df.to_string(index=False, max_colwidth=40)
        finally:
            con.close()

    def describe_database(database: str = "analytics.duckdb") -> str:
        p = ws.path(database)
        if not p.exists():
            raise ToolError(f"{database} does not exist yet")
        con = _connect(database)
        try:
            tables = [r[0] for r in con.execute(
                "select table_name from information_schema.tables where table_schema='main' order by 1").fetchall()]
            if not tables:
                return "database has no tables"
            out = []
            for t in tables:
                n = con.execute(f'select count(*) from "{t}"').fetchone()[0]
                cols = con.execute(
                    "select column_name, data_type from information_schema.columns "
                    "where table_name=? order by ordinal_position", [t]).fetchall()
                out.append(f"{t} ({n} rows): " + ", ".join(f"{c} {ty}" for c, ty in cols))
            return "\n".join(out)
        finally:
            con.close()

    def build_html_report(path: str, title: str, summary: str, sections: list[dict[str, Any]] | None = None,
                          database: str = "analytics.duckdb", sql_file: str | None = None) -> str:
        from .report import render_report
        html, notes = render_report(ws, title, summary, sections or [], database, sql_file)
        p = ws.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        return f"wrote {ws.rel(p)} ({len(html)} chars, {html.count('<section>')} sections, " \
               f"{html.count('<table>')} data tables)" + (
            "\nwarnings:\n" + "\n".join(notes) if notes else "")

    reg.add(Tool("list_files", "List files in the workspace (or a sub-folder) with sizes.",
                 _obj({"path": {"type": "string", "description": "folder, default '.'"}}, []), list_files))
    reg.add(Tool("read_file", "Read a text file from the workspace.",
                 _obj({"path": {"type": "string"}, "max_chars": {"type": "integer"}}, ["path"]), read_file))
    reg.add(Tool("write_file", "Create or overwrite a text file (scripts, SQL, notes) in the workspace.",
                 _obj({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]), write_file))
    reg.add(Tool("edit_file",
                 "Fix part of an existing file without rewriting it. Either give line (and optional end_line) "
                 "to replace those lines (1-based, as in error messages) with new_text - easiest - or give "
                 "old_text, an exact snippet that occurs once.",
                 _obj({"path": {"type": "string"}, "new_text": {"type": "string"},
                       "line": {"type": "integer", "description": "first line to replace (1-based)"},
                       "end_line": {"type": "integer", "description": "last line to replace (default: line)"},
                       "old_text": {"type": "string"}},
                      ["path", "new_text"]), edit_file))
    reg.add(Tool("inspect_csv",
                 "Profile a CSV: row/column counts, duplicates, missing values, numeric ranges, negative values, "
                 "unparseable dates, invalid emails, inconsistent categories, sample rows.",
                 _obj({"path": {"type": "string"}}, ["path"]), inspect_csv))
    reg.add(Tool("run_python",
                 "Run a Python script that exists in the workspace (cwd = workspace root; pandas and duckdb are "
                 "installed). Returns exit code, stdout and stderr.",
                 _obj({"path": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}}},
                      ["path"]), run_python))
    reg.add(Tool("run_sql",
                 "Run SQL against a DuckDB database file in the workspace (created if missing). Several "
                 "statements separated by ';' are allowed; the last statement's rows are returned. DuckDB can "
                 "read CSVs directly: SELECT * FROM read_csv_auto('file.csv').",
                 _obj({"sql": {"type": "string"}, "database": {"type": "string", "description": "default analytics.duckdb"}},
                      ["sql"]), run_sql))
    reg.add(Tool("describe_database", "List the tables, row counts and column types of a DuckDB file.",
                 _obj({"database": {"type": "string"}}, []), describe_database))
    reg.add(Tool("build_html_report",
                 "Render a styled HTML report. Each section has a heading, optional text (markdown-ish: "
                 "paragraphs and '- ' bullets) and optional sql; sql results are run against the database and "
                 "embedded as tables (a 2-column label/number result also gets a bar chart). Pass sql_file "
                 "(e.g. analytics.sql) to add every query in that file as its own section automatically.",
                 _obj({"path": {"type": "string", "description": "e.g. report.html"},
                       "title": {"type": "string"},
                       "summary": {"type": "string", "description": "executive summary paragraph(s)"},
                       "sections": {"type": "array", "items": _obj(
                           {"heading": {"type": "string"}, "text": {"type": "string"}, "sql": {"type": "string"}},
                           ["heading"])},
                       "sql_file": {"type": "string", "description": ".sql file whose queries become sections"},
                       "database": {"type": "string"}},
                      ["path", "title", "summary"]), build_html_report))
    return reg
