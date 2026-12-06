"""Deterministic output checks: the part of "checking its work" that does not
depend on the model's opinion."""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Any

from .tools import Workspace


class _TagCounter(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: dict[str, int] = {}

    def handle_starttag(self, tag, attrs):
        self.tags[tag] = self.tags.get(tag, 0) + 1


def check_file(ws: Workspace, rel: str) -> dict[str, Any]:
    res = {"path": rel, "ok": False, "detail": ""}
    try:
        p = ws.path(rel)
    except Exception as e:
        res["detail"] = str(e)
        return res
    if not p.exists():
        res["detail"] = "file does not exist"
        return res
    if p.is_dir():
        n = sum(1 for _ in p.rglob("*"))
        res.update(ok=n > 0, detail=f"directory with {n} entries")
        return res
    size = p.stat().st_size
    if size == 0:
        res["detail"] = "file is empty"
        return res
    ext = p.suffix.lower()
    try:
        if ext == ".py":
            code = ws.script_runs.get(ws.rel(p))
            if code is None:
                res["detail"] = "script was written but never executed with run_python"
            elif code != 0:
                res["detail"] = f"last run_python of this script exited with code {code}"
            else:
                res.update(ok=True, detail="script ran successfully (exit 0)")
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        elif ext == ".csv":
            import pandas as pd
            df = pd.read_csv(p)
            res.update(ok=len(df) > 0, detail=f"{len(df)} rows x {len(df.columns)} columns")
            if "clean" in p.name.lower() and len(df):
                issues = residual_issues(p)
                if issues:
                    res.update(ok=False, detail=res["detail"] + "; DATA STILL DIRTY: " + "; ".join(issues))
        elif ext in (".duckdb", ".db"):
            import duckdb
            con = duckdb.connect(str(p), read_only=True)
            try:
                tables = [r[0] for r in con.execute(
                    "select table_name from information_schema.tables where table_schema='main'").fetchall()]
                counts = {t: con.execute(f'select count(*) from "{t}"').fetchone()[0] for t in tables}
            finally:
                con.close()
            res.update(ok=bool(tables) and any(counts.values()),
                       detail=f"tables: {counts}" if tables else "database has no tables")
        elif ext in (".html", ".htm"):
            text = p.read_text(encoding="utf-8", errors="replace")
            tc = _TagCounter()
            tc.feed(text)
            has_body = tc.tags.get("body", 0) or tc.tags.get("html", 0)
            content_tags = sum(tc.tags.get(t, 0) for t in ("table", "p", "h1", "h2", "section", "li"))
            err = "Query failed" in text
            # A Loom-rendered report must carry data, not just prose.
            hollow = 'content="loom-report"' in text and tc.tags.get("table", 0) == 0
            res.update(ok=bool(has_body) and content_tags >= 3 and size > 800 and not err and not hollow,
                       detail=f"{size} bytes, tables={tc.tags.get('table', 0)}, sections={tc.tags.get('section', 0)}"
                              + (", CONTAINS FAILED QUERIES" if err else "")
                              + (", NO DATA TABLES (add sql to sections or pass sql_file)" if hollow else ""))
        elif ext == ".json":
            json.loads(p.read_text(encoding="utf-8"))
            res.update(ok=True, detail=f"valid JSON, {size} bytes")
        elif ext == ".sql":
            res.update(**check_sql_file(ws, p))
        else:
            res.update(ok=True, detail=f"{size} bytes")
    except SyntaxError as e:
        res.update(ok=False, detail=f"Python syntax error: {e}")
    except Exception as e:
        res.update(ok=False, detail=f"could not validate: {type(e).__name__}: {e}")
    return res


def residual_issues(path) -> list[str]:
    """Problems that should not survive a cleaning step (checked on files named *clean*)."""
    import pandas as pd
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = []
    if (n := int(raw.duplicated().sum())):
        out.append(f"{n} exact duplicate rows remain (fix: df = df.drop_duplicates())")
    for col in raw.columns:
        s = raw[col]
        vals = s[s.str.strip() != ""]
        low = col.lower()
        if re.search(r"(^|_)id$", low) and low.startswith(("order", "transaction", "invoice")) and vals.duplicated().any():
            out.append(f"{int(vals.duplicated().sum())} duplicate {col} values remain "
                       f"(fix: df = df.drop_duplicates(subset=['{col}'], keep='first'))")
        if (ws_n := int((s != s.str.strip()).sum())):
            out.append(f"{col}: {ws_n} values with leading/trailing whitespace (fix: df['{col}'] = df['{col}'].str.strip())")
        if 0 < vals.nunique() <= 30 and vals.str.lower().nunique() < vals.nunique():
            variants = vals.groupby(vals.str.lower()).unique()
            ex = [list(v) for v in variants if len(v) > 1][:2]
            out.append(f"{col}: inconsistent case variants remain, e.g. {ex} "
                       f"(fix: df['{col}'] = df['{col}'].str.strip().str.title() or .str.lower(), then a mapping)")
        if "email" in low:
            bad = int((~vals.str.match(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")).sum())
            if bad:
                out.append(f"{col}: {bad} malformed (non-blank) emails remain - blank them, keep the rows")
        if "date" in low:
            d = pd.to_datetime(vals, errors="coerce", format="mixed")
            if (fut := int((d > pd.Timestamp.now()).sum())):
                out.append(f"{col}: {fut} future dates remain (fix: drop rows where {col} > pd.Timestamp.now())")
        if low in ("quantity", "qty", "unit_price", "price", "amount"):
            num = pd.to_numeric(vals, errors="coerce")
            if (neg := int((num <= 0).sum())):
                out.append(f"{col}: {neg} zero/negative values remain (fix: keep only rows where {col} > 0)")
    return out


def sql_statements(text: str) -> list[str]:
    no_comments = re.sub(r"--[^\n]*", "", text)
    return [s.strip() for s in no_comments.split(";") if s.strip()]


def check_sql_file(ws: Workspace, p) -> dict[str, Any]:
    """Count statements, and execute the read-only ones against the workspace's DuckDB
    database (if exactly one exists, or analytics.duckdb) to prove they run."""
    raw = p.read_text(encoding="utf-8")
    stmts = sql_statements(raw)

    def line_of(stmt: str) -> int:
        first = stmt.splitlines()[0].strip()
        for i, l in enumerate(raw.splitlines(), 1):
            if first and first in l:
                return i
        return 0
    if not stmts:
        return {"ok": False, "detail": "no SQL statements"}
    dbs = [d for d in ws.root.glob("*.duckdb")]
    db = next((d for d in dbs if d.name == "analytics.duckdb"), dbs[0] if len(dbs) == 1 else None)
    if db is None:
        return {"ok": True, "detail": f"{len(stmts)} SQL statement(s) (not executed: no single DuckDB file)"}
    from .tools import ws_duckdb
    con = ws_duckdb(ws, db, read_only=True)
    errors, ran = [], 0
    try:
        for s in stmts:
            if not re.match(r"(?is)^\s*(select|with)\b", s):
                continue
            try:
                con.execute(s).fetchmany(1)
                ran += 1
            except Exception as e:
                errors.append(f"query at line {line_of(s)} ({s[:50]!r}): {str(e).splitlines()[0]}")
    finally:
        con.close()
    detail = f"{len(stmts)} statement(s), {ran} query(ies) ran OK against {db.name}"
    if errors:
        detail += f"; {len(errors)} FAILED: " + " | ".join(errors[:4])
    return {"ok": not errors, "detail": detail}


def check_outputs(ws: Workspace, outputs: list[str]) -> list[dict[str, Any]]:
    return [check_file(ws, o) for o in outputs]
