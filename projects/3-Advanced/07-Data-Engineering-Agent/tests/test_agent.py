"""Offline tests: DuckDB engine + a scripted fake LLM (no Lemonade or Spark needed)."""
import json
from pathlib import Path
from types import SimpleNamespace

from de_agent.agent import Agent
from de_agent.engines import DuckDBEngine
from de_agent.tools import Toolbox, is_read_only_sql

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def _tool_msg(name, args):
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    return SimpleNamespace(content="", tool_calls=[call])


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def _toolbox(tmp_path):
    tb = Toolbox(DuckDBEngine(), tmp_path)
    tb.call("register_dataset", {"path": str(SAMPLES / "orders.csv"), "name": "orders"})
    return tb


def test_read_only_detection():
    assert is_read_only_sql("SELECT * FROM t")
    assert is_read_only_sql("-- note\nWITH x AS (SELECT 1) SELECT * FROM x")
    assert not is_read_only_sql("DROP TABLE t")
    assert not is_read_only_sql("SELECT 1; DROP TABLE t")


def test_tools(tmp_path):
    tb = _toolbox(tmp_path)
    assert "orders" in tb.call("list_tables", {})
    assert "rows: 15" in tb.call("profile_table", {"table": "orders"})
    assert "| 15 |" in tb.call("run_sql", {"query": "SELECT count(*) AS n FROM orders"})
    assert tb.call("run_sql", {"query": "SELECT nope FROM orders"}).startswith("ERROR")
    assert tb.call("write_file", {"path": "../escape.txt", "content": "x"}).startswith("ERROR")


def test_agent_native_loop(tmp_path):
    llm = FakeLLM([
        _tool_msg("run_sql", {"query": "SELECT count(*) AS n FROM orders"}),
        SimpleNamespace(content="<think>easy</think>There are 15 orders.", tool_calls=None),
    ])
    agent = Agent(llm, _toolbox(tmp_path))
    assert agent.run("how many orders?") == "There are 15 orders."
    tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
    assert "15" in tool_msgs[0]["content"]


def test_agent_text_fallback_and_denial(tmp_path):
    llm = FakeLLM([
        SimpleNamespace(content='```json\n{"tool": "run_sql", "arguments": {"query": "DROP VIEW orders"}}\n```',
                        tool_calls=None),
        SimpleNamespace(content="I did not drop it.", tool_calls=None),
    ])
    tb = _toolbox(tmp_path)
    agent = Agent(llm, tb, approve=lambda *a: False)
    assert agent.run("drop orders") == "I did not drop it."
    assert "orders" in tb.call("list_tables", {})


def test_metadata_quality_etl(tmp_path):
    tb = _toolbox(tmp_path)
    tb.call("register_dataset", {"path": str(SAMPLES / "customers.csv"), "name": "customers"})
    meta = tb.call("get_metadata", {"table": "orders"})
    assert "rows: 15" in meta and "unit_price" in meta and "sample:" in meta
    dq = tb.call("check_data_quality", {"table": "orders", "checks": [
        {"column": "order_id", "rule": "unique"},
        {"column": "unit_price", "rule": "not_null"},
        {"column": "customer_id", "rule": "references", "ref_table": "customers"},
        {"column": "status", "rule": "accepted_values", "values": ["shipped", "pending", "cancelled", "returned"]},
        {"column": "quantity", "rule": "range", "min": 1, "max": 100},
    ]})
    assert "3/5 checks passed" in dq
    assert "| unit_price | not_null | FAIL | 1 |" in dq
    assert "| customer_id | references | FAIL | 1 |" in dq
    assert tb.approval_reason("run_etl", {"steps": [{"name": "x"}]})
    etl = tb.call("run_etl", {"name": "rev", "steps": [
        {"name": "stg_orders", "sql": "SELECT * FROM orders WHERE status = 'shipped' AND unit_price IS NOT NULL"},
        {"name": "rev_by_product", "sql": "SELECT product, sum(quantity*unit_price) AS revenue FROM stg_orders GROUP BY 1"},
    ]})
    assert "2 step(s) OK" in etl
    assert (tmp_path / "pipelines" / "rev.sql").exists() and (tmp_path / "output" / "rev.parquet").exists()
    assert tb.call("run_etl", {"name": "bad", "steps": [{"name": "t", "sql": "DROP TABLE orders"}]}).startswith("ERROR")


def test_postgres_engine(tmp_path):
    import os
    import pytest
    dsn = os.environ.get("DE_POSTGRES_DSN")
    if not dsn:
        pytest.skip("DE_POSTGRES_DSN not set")
    from de_agent.engines import PostgresEngine
    tb = Toolbox(PostgresEngine(dsn), tmp_path)
    tb.call("register_dataset", {"path": str(SAMPLES / "orders.csv"), "name": "orders"})
    assert "rows: 15" in tb.call("get_metadata", {"table": "orders"})
    assert "| unit_price | not_null | FAIL | 1 |" in tb.call(
        "check_data_quality", {"table": "orders", "checks": [{"column": "unit_price", "rule": "not_null"}]})
    assert "1 step(s) OK" in tb.call("run_etl", {"name": "p", "steps": [
        {"name": "shipped", "sql": "SELECT * FROM orders WHERE status = 'shipped'"}]})
