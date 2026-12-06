"""Tools the LLM can call, plus the rules for which ones need user approval."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .engines import FORMATS, IDENT_RE, format_table

MAX_OUTPUT_CHARS = 6000
READ_ONLY_SQL = {"select", "with", "show", "describe", "desc", "explain", "values", "table"}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SPECS: list[dict] = [
    _fn("list_tables", "List tables and views available in the current engine.", {}, []),
    _fn("describe_table", "Show column names, types and nullability of a table.",
        {"table": {"type": "string"}}, ["table"]),
    _fn("register_dataset",
        "Load a file or folder (csv, json, parquet, orc, delta) as a queryable view.",
        {"path": {"type": "string", "description": "File or directory path"},
         "name": {"type": "string", "description": "View name to create"},
         "format": {"type": "string", "enum": sorted(FORMATS)}},
        ["path", "name"]),
    _fn("run_sql", "Run one SQL statement and return up to `limit` rows.",
        {"query": {"type": "string"}, "limit": {"type": "integer", "default": 50}}, ["query"]),
    _fn("explain_sql", "Show the query plan for a SQL query (for tuning and review).",
        {"query": {"type": "string"}}, ["query"]),
    _fn("profile_table", "Data-quality profile: row count, nulls and approx distinct values per column.",
        {"table": {"type": "string"}}, ["table"]),
    _fn("get_metadata",
        "Inspect a table's metadata: row count, and per column the type, null count, distinct count, "
        "min and max, plus 3 sample rows.",
        {"table": {"type": "string"}}, ["table"]),
    _fn("check_data_quality",
        "Run data-quality rules on a table and report PASS/FAIL with the failing row count. "
        "Rules: not_null, unique, accepted_values (values: list), range (numeric min AND max fields), "
        "references (ref_table, ref_column: foreign key must exist).",
        {"table": {"type": "string"},
         "checks": {"type": "array", "items": {"type": "object", "properties": {
             "column": {"type": "string"},
             "rule": {"type": "string", "enum": ["not_null", "unique", "accepted_values", "range", "references"]},
             "values": {"type": "array", "items": {"type": "string"}},
             "min": {"type": "number"}, "max": {"type": "number"},
             "ref_table": {"type": "string"}, "ref_column": {"type": "string"}},
             "required": ["column", "rule"]}}},
        ["table", "checks"]),
    _fn("run_etl",
        "Build and run an ETL workflow: ordered steps, each a SELECT that is materialized as a table "
        "named after the step (later steps can read earlier ones). Saves the workflow as "
        "pipelines/<name>.sql in the workspace and, on DuckDB, exports the last step to parquet.",
        {"name": {"type": "string", "description": "workflow name, e.g. sales_daily"},
         "steps": {"type": "array", "items": {"type": "object", "properties": {
             "name": {"type": "string"}, "sql": {"type": "string", "description": "a SELECT query"}},
             "required": ["name", "sql"]}}},
        ["name", "steps"]),
    _fn("run_python",
        "Execute Python. Spark engine: `spark`, `F` (functions), `T` (types), `Window` are defined. "
        "DuckDB engine: `con` is defined. Use print() to show output.",
        {"code": {"type": "string"}}, ["code"]),
    _fn("write_file", "Write a file (pipeline script, SQL, docs) inside the workspace folder.",
        {"path": {"type": "string", "description": "Path relative to the workspace"},
         "content": {"type": "string"}},
        ["path", "content"]),
    _fn("read_file", "Read a text file (first `max_chars` characters).",
        {"path": {"type": "string"}, "max_chars": {"type": "integer", "default": 4000}}, ["path"]),
]


def is_read_only_sql(query: str) -> bool:
    q = re.sub(r"--[^\n]*|/\*.*?\*/", " ", query, flags=re.S).strip().rstrip(";").strip()
    if ";" in q:  # multiple statements: treat as potentially writing
        return False
    first = q.split(None, 1)[0].lower() if q else ""
    if first == "with":
        return not re.search(r"\b(insert|update|delete|merge|create|drop|alter|truncate)\b", q, re.I)
    return first in READ_ONLY_SQL


class Toolbox:
    def __init__(self, engine, workspace: Path):
        self.engine = engine
        self.workspace = workspace
        self.workspace.mkdir(parents=True, exist_ok=True)

    # ---- approval -------------------------------------------------------
    def approval_reason(self, name: str, args: dict[str, Any]) -> str | None:
        """Return why a call needs confirmation, or None if it is safe to run."""
        if name == "run_sql" and not is_read_only_sql(args.get("query", "")):
            return "SQL statement may modify data or schema"
        if name == "run_python":
            return "executes arbitrary Python code"
        if name == "run_etl":
            return f"creates tables {[s.get('name') for s in args.get('steps', [])]} and writes pipeline files"
        if name == "write_file":
            try:
                return f"writes {self._ws_path(args.get('path', ''))}"
            except ValueError:
                return None  # call() will reject the path itself
        return None

    # ---- dispatch -------------------------------------------------------
    def call(self, name: str, args: dict[str, Any]) -> str:
        handler = getattr(self, f"_t_{name}", None)
        if handler is None:
            return f"ERROR: unknown tool {name!r}"
        try:
            result = handler(**args)
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:  # engine errors go back to the model so it can fix its query
            return f"ERROR: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"[:2000]
        if len(result) > MAX_OUTPUT_CHARS:
            result = result[:MAX_OUTPUT_CHARS] + "\n… (output truncated)"
        return result

    def _ws_path(self, rel: str) -> Path:
        p = (self.workspace / rel).resolve()
        if p != self.workspace and self.workspace not in p.parents:
            raise ValueError("path must stay inside the workspace folder")
        return p

    # ---- tools ----------------------------------------------------------
    def _t_list_tables(self) -> str:
        tables = self.engine.list_tables()
        if not tables:
            return "No tables yet. Use register_dataset to load files."
        return format_table(["name", "type"], tables, 500)

    def _t_describe_table(self, table: str) -> str:
        return format_table(["column", "type", "nullable"], self.engine.describe(table), 500)

    def _t_register_dataset(self, path: str, name: str, format: str | None = None) -> str:
        if not IDENT_RE.match(name):
            return "ERROR: name must be a simple identifier like sales_2024"
        fmt = (format or Path(path).suffix.lstrip(".") or "parquet").lower()
        if fmt not in FORMATS:
            return f"ERROR: unsupported format {fmt!r}; choose one of {sorted(FORMATS)}"
        self.engine.register_file(str(Path(path).expanduser().resolve()), name, fmt)
        return f"Registered {name} ({fmt}).\n" + self._t_describe_table(name)

    def _t_run_sql(self, query: str, limit: int = 50) -> str:
        limit = max(1, min(int(limit), 500))
        cols, rows = self.engine.sql(query, limit)
        return format_table(cols, rows, limit)

    def _t_explain_sql(self, query: str) -> str:
        return self.engine.explain(query)

    def _t_profile_table(self, table: str) -> str:
        cols = [c for c, _, _ in self.engine.describe(table)]
        q = self.engine.quote
        parts = ["count(*) AS row_count"]
        for i, c in enumerate(cols):
            parts.append(f"count(*) - count({q(c)}) AS n{i}")
            parts.append(f"approx_count_distinct({q(c)}) AS d{i}")
        _, rows = self.engine.sql(f"SELECT {', '.join(parts)} FROM {q(table)}", 1)
        r = rows[0]
        total = r[0] or 0
        out = [(c, r[1 + 2 * i], f"{(r[1 + 2 * i] / total * 100):.1f}%" if total else "-", r[2 + 2 * i])
               for i, c in enumerate(cols)]
        return f"rows: {total}\n" + format_table(["column", "nulls", "null_pct", "approx_distinct"], out, 500)

    def _t_get_metadata(self, table: str) -> str:
        desc = self.engine.describe(table)
        q = self.engine.quote
        parts = ["count(*)"]
        for c, t, _ in desc:
            parts += [f"count(*) - count({q(c)})", f"count(DISTINCT {q(c)})"]
            orderable = not re.search(r"bool|struct|map|list|array|json", str(t), re.I)
            parts += ([f"CAST(min({q(c)}) AS VARCHAR)", f"CAST(max({q(c)}) AS VARCHAR)"] if orderable
                      else ["NULL", "NULL"])
        _, rows = self.engine.sql(f"SELECT {', '.join(parts)} FROM {q(table)}", 1)
        r = rows[0]
        out = [(c, t, r[1 + 4 * i], r[2 + 4 * i], r[3 + 4 * i], r[4 + 4 * i]) for i, (c, t, _) in enumerate(desc)]
        sample_cols, sample = self.engine.sql(f"SELECT * FROM {q(table)} LIMIT 3", 3)
        return (f"table: {table}   rows: {r[0]}   columns: {len(desc)}\n"
                + format_table(["column", "type", "nulls", "distinct", "min", "max"], out, 500)
                + "\n\nsample:\n" + format_table(sample_cols, sample, 3))

    def _t_check_data_quality(self, table: str, checks: list[dict]) -> str:
        q = self.engine.quote
        results = []
        for chk in checks or []:
            col, rule = chk.get("column", ""), chk.get("rule", "")
            c = q(col)
            if rule == "not_null":
                cond = f"SELECT count(*) FROM {q(table)} WHERE {c} IS NULL"
                detail = "no NULLs"
            elif rule == "unique":
                cond = f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) AS n FROM {q(table)} " \
                       f"WHERE {c} IS NOT NULL GROUP BY {c} HAVING count(*) > 1) d"
                detail = "no duplicates"
            elif rule == "accepted_values":
                vals = ", ".join("'" + str(v).replace("'", "''") + "'" for v in chk.get("values", []))
                cond = f"SELECT count(*) FROM {q(table)} WHERE {c} IS NOT NULL AND CAST({c} AS VARCHAR) NOT IN ({vals})"
                detail = f"in [{vals}]"
            elif rule == "range":
                def pick(*keys):
                    return next((chk[k] for k in keys if chk.get(k) is not None), None)
                lo = pick("min", "min_value", "minimum", "lower", "low")
                hi = pick("max", "max_value", "maximum", "upper", "high")
                vals = chk.get("values") or []
                # small models often put bounds in `values`: [lo, hi], or {"min": 1, "values": ["100"]}
                if vals and hi is None and (lo is not None or len(vals) >= 2):
                    hi = vals[-1]
                if vals and lo is None and len(vals) >= 2:
                    lo = vals[0]
                if vals and lo is None and hi is not None and len(vals) == 1:
                    lo = vals[0]
                preds = ([f"{c} < {float(lo)}"] if lo is not None else []) + \
                        ([f"{c} > {float(hi)}"] if hi is not None else [])
                if not preds:
                    results.append((col, rule, "ERROR", "-", "give min and/or max"))
                    continue
                cond = f"SELECT count(*) FROM {q(table)} WHERE {' OR '.join(preds)}"
                detail = f"between {lo} and {hi}"
            elif rule == "references":
                rt, rc = chk.get("ref_table", ""), chk.get("ref_column") or col
                cond = (f"SELECT count(*) FROM {q(table)} t WHERE t.{c} IS NOT NULL AND NOT EXISTS "
                        f"(SELECT 1 FROM {q(rt)} r WHERE r.{q(rc)} = t.{c})")
                detail = f"exists in {rt}.{rc}"
            else:
                results.append((col, rule, "ERROR", "-", "unknown rule"))
                continue
            try:
                _, rows = self.engine.sql(cond, 1)
                bad = int(rows[0][0] or 0)
                results.append((col, rule, "PASS" if bad == 0 else "FAIL", bad, detail))
            except Exception as e:
                results.append((col, rule, "ERROR", "-", str(e).splitlines()[0][:80]))
        failed = sum(1 for r in results if r[2] != "PASS")
        return (f"{table}: {len(results) - failed}/{len(results)} checks passed\n"
                + format_table(["column", "rule", "status", "failing_rows", "expectation"], results, 500))

    def _t_run_etl(self, name: str, steps: list[dict]) -> str:
        if not IDENT_RE.match(name) or not steps:
            return "ERROR: name must be an identifier and steps must not be empty"
        q = self.engine.quote
        script = [f"-- ETL workflow: {name}  (engine: {self.engine.name})"]
        report = []
        for i, step in enumerate(steps, 1):
            target, body = step.get("name", ""), step.get("sql", "").strip().rstrip(";")
            if not IDENT_RE.match(target):
                return f"ERROR: step {i} name {target!r} must be an identifier"
            if not is_read_only_sql(body):
                return f"ERROR: step {target} must be a single SELECT/WITH query"
            drop = f"DROP TABLE IF EXISTS {q(target)}"
            create = f"CREATE TABLE {q(target)} AS {body}"
            script += [f"\n-- step {i}: {target}", drop + ";", create + ";"]
            try:
                self.engine.sql(drop, 1)
                self.engine.sql(create, 1)
                _, rows = self.engine.sql(f"SELECT count(*) FROM {q(target)}", 1)
            except Exception as e:
                return f"ERROR in step {i} ({target}): {type(e).__name__}: {str(e).splitlines()[0]}"
            report.append((i, target, rows[0][0]))
        sql_path = self._ws_path(f"pipelines/{name}.sql")
        sql_path.parent.mkdir(parents=True, exist_ok=True)
        extra = ""
        if self.engine.name == "duckdb":
            out = self._ws_path(f"output/{name}.parquet")
            out.parent.mkdir(parents=True, exist_ok=True)
            copy = f"COPY {q(report[-1][1])} TO '{str(out).replace(chr(39), chr(39) * 2)}' (FORMAT parquet)"
            self.engine.sql(copy, 1)
            script += [f"\n-- export\n{copy};"]
            extra = f"\nexported {report[-1][1]} -> {out.relative_to(self.workspace).as_posix()}"
        sql_path.write_text("\n".join(script) + "\n", encoding="utf-8")
        return (f"workflow {name}: {len(report)} step(s) OK\n"
                + format_table(["step", "table", "rows"], report, 500)
                + f"\nsaved pipelines/{name}.sql{extra}")

    def _t_run_python(self, code: str) -> str:
        return self.engine.run_python(code)

    def _t_write_file(self, path: str, content: str) -> str:
        p = self._ws_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {p}"

    def _t_read_file(self, path: str, max_chars: int = 4000) -> str:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.workspace / p if (self.workspace / p).exists() else p.resolve()
        return p.read_text(encoding="utf-8", errors="replace")[: max(1, int(max_chars))]
