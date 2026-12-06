"""Execution engines: Spark (PySpark) and DuckDB share one small interface."""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import traceback
from typing import Any

IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?$")
FORMATS = {"csv", "json", "parquet", "orc", "delta"}


def format_table(columns: list[str], rows: list[tuple], max_rows: int, max_width: int = 40) -> str:
    if not columns:
        return "OK (statement returned no rows)"
    shown = rows[:max_rows]

    def cell(v: Any) -> str:
        s = "NULL" if v is None else str(v).replace("\n", " ").replace("|", "\\|")
        return s if len(s) <= max_width else s[: max_width - 1] + "…"

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in shown]
    more = " (more rows truncated)" if len(rows) > max_rows else ""
    lines.append(f"\n{len(shown)} row(s) shown{more}")
    return "\n".join(lines)


def _run_code(code: str, namespace: dict[str, Any]) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            exec(compile(code, "<agent>", "exec"), namespace)  # noqa: S102 - gated by user approval
        except Exception:
            traceback.print_exc()
    return out.getvalue().strip() or "OK (no output; use print() to show values)"


class SparkEngine:
    name = "spark"
    dialect = "Spark SQL"

    def __init__(self, master: str = "local[*]"):
        self.master = master
        self._spark = None
        self._ns: dict[str, Any] | None = None

    @property
    def spark(self):
        if self._spark is None:
            os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
            os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
            from pyspark.sql import SparkSession

            self._spark = (
                SparkSession.builder.master(self.master)
                .appName("ai-data-engineering-agent")
                .config("spark.ui.showConsoleProgress", "false")
                .config("spark.sql.shuffle.partitions", "8")
                .getOrCreate()
            )
            self._spark.sparkContext.setLogLevel("ERROR")
        return self._spark

    def quote(self, ident: str) -> str:
        return ".".join(f"`{p}`" for p in ident.split("."))

    def sql(self, query: str, limit: int) -> tuple[list[str], list[tuple]]:
        df = self.spark.sql(query)
        return df.columns, [tuple(r) for r in df.limit(limit + 1).collect()]

    def list_tables(self) -> list[tuple[str, str]]:
        return [
            (t.name, "temp view" if t.isTemporary else (t.tableType or "table").lower())
            for t in self.spark.catalog.listTables()
        ]

    def describe(self, table: str) -> list[tuple[str, str, bool]]:
        return [(f.name, f.dataType.simpleString(), f.nullable) for f in self.spark.table(table).schema.fields]

    def register_file(self, path: str, name: str, fmt: str) -> None:
        reader = self.spark.read
        if fmt == "csv":
            reader = reader.option("header", "true").option("inferSchema", "true")
        elif fmt == "json":
            reader = reader.option("multiLine", "false")
        reader.format(fmt).load(path).createOrReplaceTempView(name)

    def explain(self, query: str) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.spark.sql(query).explain(mode="formatted")
        return out.getvalue().strip()

    def run_python(self, code: str) -> str:
        if self._ns is None:
            from pyspark.sql import functions as F, types as T, Window

            self._ns = {"spark": self.spark, "F": F, "T": T, "Window": Window}
        return _run_code(code, self._ns)

    def close(self) -> None:
        if self._spark is not None:
            self._spark.stop()


class DuckDBEngine:
    name = "duckdb"
    dialect = "DuckDB SQL (PostgreSQL-like)"

    def __init__(self, path: str = ":memory:"):
        import duckdb

        self.duckdb = duckdb
        self.con = duckdb.connect(path)
        self._ns: dict[str, Any] = {"con": self.con, "duckdb": duckdb}

    def quote(self, ident: str) -> str:
        return ".".join(f'"{p}"' for p in ident.split("."))

    def sql(self, query: str, limit: int) -> tuple[list[str], list[tuple]]:
        cur = self.con.execute(query)
        if not cur.description:
            return [], []
        return [d[0] for d in cur.description], cur.fetchmany(limit + 1)

    def list_tables(self) -> list[tuple[str, str]]:
        return self.con.execute(
            "SELECT table_name, lower(table_type) FROM information_schema.tables "
            "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') ORDER BY 1"
        ).fetchall()

    def describe(self, table: str) -> list[tuple[str, str, bool]]:
        rows = self.con.execute(f"DESCRIBE {self.quote(table)}").fetchall()
        return [(r[0], r[1], r[2] == "YES") for r in rows]

    def register_file(self, path: str, name: str, fmt: str) -> None:
        readers = {"csv": "read_csv_auto", "json": "read_json_auto", "parquet": "read_parquet"}
        if fmt not in readers:
            raise ValueError(f"DuckDB engine supports {sorted(readers)}; got {fmt!r}")
        lit = path.replace("'", "''")
        self.con.execute(f"CREATE OR REPLACE VIEW {self.quote(name)} AS SELECT * FROM {readers[fmt]}('{lit}')")

    def explain(self, query: str) -> str:
        return "\n".join(str(r[-1]) for r in self.con.execute(f"EXPLAIN {query}").fetchall())

    def run_python(self, code: str) -> str:
        return _run_code(code, self._ns)

    def close(self) -> None:
        self.con.close()


class PostgresEngine:
    name = "postgres"
    dialect = "PostgreSQL"

    def __init__(self, dsn: str):
        import psycopg

        self.psycopg = psycopg
        self.dsn = dsn
        self.con = psycopg.connect(dsn, autocommit=True)
        self._ns: dict[str, Any] = {"con": self.con, "psycopg": psycopg}

    def quote(self, ident: str) -> str:
        return ".".join(f'"{p}"' for p in ident.split("."))

    def sql(self, query: str, limit: int) -> tuple[list[str], list[tuple]]:
        with self.con.cursor() as cur:
            cur.execute(query)
            if not cur.description:
                return [], []
            return [d.name for d in cur.description], cur.fetchmany(limit + 1)

    def list_tables(self) -> list[tuple[str, str]]:
        _, rows = self.sql(
            "SELECT CASE WHEN table_schema = 'public' THEN table_name ELSE table_schema || '.' || table_name END, "
            "lower(table_type) FROM information_schema.tables "
            "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') ORDER BY 1", 10_000)
        return rows

    def describe(self, table: str) -> list[tuple[str, str, bool]]:
        schema, _, name = table.rpartition(".")
        _, rows = self.sql(
            "SELECT column_name, data_type, is_nullable = 'YES' FROM information_schema.columns "
            f"WHERE table_schema = '{(schema or 'public').replace(chr(39), '')}' "
            f"AND table_name = '{name.replace(chr(39), '')}' ORDER BY ordinal_position", 10_000)
        if not rows:
            raise ValueError(f"table {table!r} not found")
        return rows

    def register_file(self, path: str, name: str, fmt: str) -> None:
        """Load a CSV into a real Postgres table (types inferred by DuckDB, then COPY)."""
        if fmt != "csv":
            raise ValueError("Postgres engine loads csv files; convert other formats first")
        import duckdb

        rel = duckdb.read_csv(path)
        pg_types = {"BIGINT": "bigint", "INTEGER": "integer", "DOUBLE": "double precision", "DATE": "date",
                    "TIMESTAMP": "timestamp", "BOOLEAN": "boolean"}
        cols = ", ".join(f'{self.quote(c)} {pg_types.get(str(t), "text")}' for c, t in zip(rel.columns, rel.types))
        with self.con.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self.quote(name)} CASCADE")
            cur.execute(f"CREATE TABLE {self.quote(name)} ({cols})")
            with cur.copy(f"COPY {self.quote(name)} FROM STDIN WITH (FORMAT csv, HEADER true)") as cp:
                with open(path, "rb") as f:
                    cp.write(f.read())

    def explain(self, query: str) -> str:
        _, rows = self.sql(f"EXPLAIN {query}", 10_000)
        return "\n".join(r[0] for r in rows)

    def run_python(self, code: str) -> str:
        return _run_code(code, self._ns)

    def close(self) -> None:
        self.con.close()


def make_engine(kind: str, spark_master: str = "local[*]", duckdb_path: str = ":memory:", postgres_dsn: str = ""):
    if kind == "spark":
        return SparkEngine(spark_master)
    if kind == "duckdb":
        return DuckDBEngine(duckdb_path)
    if kind == "postgres":
        if not postgres_dsn:
            raise ValueError("set DE_POSTGRES_DSN (e.g. postgresql://user:pass@localhost:5432/db)")
        return PostgresEngine(postgres_dsn)
    raise ValueError(f"Unknown engine {kind!r} (use spark, duckdb or postgres)")
