"""MCP server: exposes the data engineering toolbox to any MCP client (Claude Desktop, IDEs, other agents).

Run:  python -m de_agent.mcp_server                 (stdio, DuckDB in memory)
      DE_ENGINE=postgres DE_POSTGRES_DSN=... python -m de_agent.mcp_server

Tools that change data (run_etl) are exposed; write SQL through run_sql is refused.
"""
from __future__ import annotations

try:  # MCP Python SDK 2.x
    from mcp.server.mcpserver import MCPServer
except ImportError:  # 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from .config import Settings
from .engines import make_engine
from .tools import Toolbox, is_read_only_sql

settings = Settings.from_env()
_kind = "duckdb" if settings.resolved_engine() == "spark" else settings.resolved_engine()
toolbox = Toolbox(make_engine(_kind, duckdb_path=settings.duckdb_path, postgres_dsn=settings.postgres_dsn),
                  settings.workspace)

mcp = MCPServer("data-engineering-agent")


@mcp.tool()
def list_tables() -> str:
    """List tables and views in the connected database."""
    return toolbox.call("list_tables", {})


@mcp.tool()
def describe_table(table: str) -> str:
    """Column names, types and nullability of a table."""
    return toolbox.call("describe_table", {"table": table})


@mcp.tool()
def get_metadata(table: str) -> str:
    """Row count plus per-column nulls, distinct count, min, max and sample rows."""
    return toolbox.call("get_metadata", {"table": table})


@mcp.tool()
def register_dataset(path: str, name: str) -> str:
    """Load a csv/json/parquet file as a queryable table or view."""
    return toolbox.call("register_dataset", {"path": path, "name": name})


@mcp.tool()
def run_sql(query: str, limit: int = 50) -> str:
    """Run a read-only SQL query (SELECT/WITH/EXPLAIN) and return rows as a markdown table."""
    if not is_read_only_sql(query):
        return "REFUSED: the MCP server only runs read-only SQL; use run_etl to create tables."
    return toolbox.call("run_sql", {"query": query, "limit": limit})


@mcp.tool()
def check_data_quality(table: str, checks: list[dict]) -> str:
    """Run rules (not_null, unique, accepted_values, range, references) and report PASS/FAIL."""
    return toolbox.call("check_data_quality", {"table": table, "checks": checks})


@mcp.tool()
def run_etl(name: str, steps: list[dict]) -> str:
    """Run an ETL workflow of ordered {name, sql} SELECT steps, each materialized as a table."""
    return toolbox.call("run_etl", {"name": name, "steps": steps})


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
