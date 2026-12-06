"""Playbooks: short, task-type checklists injected into a subtask's context when its
title/instructions match. They give a small local model the know-how a bigger model
would bring by itself. Add your own in <workspace>/.loom/playbooks/*.md (first line:
`keywords: a, b, c`)."""
from __future__ import annotations

import re
from pathlib import Path

BUILTIN: dict[str, tuple[list[str], str]] = {
    "data-profiling": (["inspect", "identify", "profile", "quality", "analy"], """\
- Use inspect_csv first; quote its exact numbers (never estimate).
- Cover: exact duplicate rows, duplicated keys with conflicting data, missing values per column,
  invalid formats (emails, dates), out-of-range numbers (negative/zero quantities, missing prices,
  currency symbols in numbers), unparseable or future dates, inconsistent categories (case,
  whitespace, synonyms such as USA vs United States), stray whitespace.
- For each problem, state the column, the count, an example, and the proposed fix."""),
    "data-cleaning": (["clean", "fix", "standardi", "dedup", "normali"], """\
Write ONE complete pandas script that:
1. reads the raw CSV with dtype=str and keep_default_na=False, then strips every column with
   df = df.apply(lambda c: c.str.strip())   (no dtype check: on pandas 3 strings are not 'object');
2. drops exact duplicate rows, then keeps the first row per primary key (e.g. order_id);
3. parses numbers with pd.to_numeric(s.str.replace('$', '', regex=False).str.replace(',', '', regex=False),
   errors='coerce'); parses dates with pd.to_datetime(s, errors='coerce', format='mixed');
4. normalises EVERY category column: country = s.str.strip().str.title() then a mapping dict
   ({'Usa': 'United States', 'Uk': 'United Kingdom'}); status = s.str.strip().str.lower() then a
   typo mapping (e.g. {'delivred': 'delivered'});
5. blanks invalid emails but KEEPS those rows:
   df.loc[~df['email'].str.match('^[^@ ]+@[^@ ]+[.][A-Za-z]+$', na=False), 'email'] = '';
6. removes rows with invalid quantity (<= 0), missing price, or missing/future dates
   (date > pd.Timestamp.now()); store len(df) BEFORE each step so the log counts are real;
7. adds derived columns where useful (e.g. line_total = quantity * unit_price);
8. writes the cleaned CSV and prints a cleaning log: rows in, rows out, count per fix.
Run it, read the log, and confirm the output with inspect_csv before finishing."""),
    "duckdb": (["duckdb", "database", "table", "load"], """\
- A DuckDB database is just a file: run_sql(sql=..., database='analytics.duckdb') creates it.
  There is no CREATE DATABASE statement.
- Load a CSV: CREATE OR REPLACE TABLE orders AS SELECT * FROM read_csv_auto('cleaned.csv');
- Check with describe_database and a SELECT COUNT(*). Column types should be numeric/date where
  appropriate (CAST if needed)."""),
    "sql-analytics": (["sql", "analytic", "metric", "kpi", "quer"], """\
- Write each query to the .sql file with a '-- name: <title>' comment above it, separated by ';'.
- Run every query with run_sql to make sure it works and record key numbers.
- Good defaults: totals (orders, customers, revenue), revenue by month, by country, by product,
  status breakdown, top customers, average order value. Use ROUND(x, 2) for money.
- Results meant for charts should be exactly two columns: a label and a number.
- DuckDB dialect: month = strftime(order_date, '%Y-%m') or date_trunc('month', order_date);
  there is NO DATE_FORMAT, TO_CHAR or MONTHNAME-style MySQL/Postgres formatting. Cast with
  CAST(x AS DOUBLE) / x::DATE. Run each query once with run_sql before saving the file."""),
    "html-report": (["report", "html", "deliverable", "present"], """\
- Use build_html_report rather than hand-writing HTML. Write text sections for the data-quality
  findings (with counts) and the cleaning that was done (rows in/out), and pass
  sql_file='analytics.sql' (or whichever .sql file exists) so every analytics query is added as a
  section with its result table and chart.
- Put the real numbers you observed in the summary and section text.
- After building, check the tool output has no warnings (failed SQL) and fix any."""),
}


def _load_custom(ws_root: Path) -> dict[str, tuple[list[str], str]]:
    out = {}
    d = ws_root / ".loom" / "playbooks"
    for p in sorted(d.glob("*.md")) if d.exists() else []:
        text = p.read_text(encoding="utf-8")
        first, _, body = text.partition("\n")
        m = re.match(r"\s*keywords:\s*(.+)", first, re.I)
        if m:
            out[p.stem] = ([k.strip().lower() for k in m.group(1).split(",") if k.strip()], body.strip())
    return out


def match(text: str, ws_root: Path | None = None, limit: int = 2) -> list[tuple[str, str]]:
    books = dict(BUILTIN)
    if ws_root:
        books.update(_load_custom(ws_root))
    low = text.lower()
    scored = []
    for name, (kws, body) in books.items():
        score = sum(low.count(k) for k in kws)
        if score:
            scored.append((score, name, body))
    scored.sort(key=lambda x: -x[0])
    return [(n, b) for _, n, b in scored[:limit]]
