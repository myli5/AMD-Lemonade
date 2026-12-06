"""Minimal MCP client: starts the agent's MCP server over stdio and calls its tools.

    python demo/mcp_client.py
Any MCP client (Claude Desktop, an IDE, another agent) can use the same server the same way.
"""
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    env = {"DE_ENGINE": "duckdb", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "C:\\Windows")}
    server = StdioServerParameters(command=sys.executable, args=["-m", "de_agent.mcp_server"], env=env)
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            print("tools:", ", ".join(t.name for t in (await s.list_tools()).tools))
            for table in ("orders", "customers"):
                await s.call_tool("register_dataset", {"path": f"samples/{table}.csv", "name": table})
            res = await s.call_tool("check_data_quality", {"table": "orders", "checks": [
                {"column": "customer_id", "rule": "references", "ref_table": "customers"},
                {"column": "unit_price", "rule": "not_null"}]})
            print(res.content[0].text)
            res = await s.call_tool("run_sql", {"query": "DROP VIEW orders"})
            print(res.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
