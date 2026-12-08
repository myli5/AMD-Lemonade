import pytest
from IPython.core.interactiveshell import InteractiveShell

from jupyter_ai_assistant.executor import ProposalStore, scan_code


def test_scan_flags_risky_operations():
    code = "import os, shutil, subprocess\nos.system('ls')\nshutil.rmtree('/tmp/x')\nopen('f.txt', 'w')\n!rm -rf /"
    warnings = " ".join(scan_code(code))
    for needle in ("os.system", "shutil.rmtree", "writes to a file", "shell escape"):
        assert needle in warnings


def test_scan_clean_code_has_no_warnings():
    assert scan_code("import torch\nx = torch.randn(3, 3) @ torch.eye(3)\nopen('data.csv')") == []


def test_scan_reports_syntax_errors():
    assert "does not parse" in scan_code("def f(:\n  pass")[0]


@pytest.fixture
def sh():
    s = InteractiveShell.instance()
    s.reset()
    return s


def test_nothing_runs_without_approval(sh):
    store = ProposalStore()
    store.add("p1", "generate", "ran = True")
    assert "ran" not in sh.user_ns
    store.approve_and_run("p1", sh)
    assert sh.user_ns["ran"] is True
    assert store.get("p1").status == "executed"


def test_proposal_runs_only_once_and_rejected_cannot_run(sh):
    store = ProposalStore()
    store.add("p1", "generate", "x = 1")
    store.approve_and_run("p1", sh)
    with pytest.raises(RuntimeError):
        store.approve_and_run("p1", sh)
    store.add("p2", "generate", "y = 2")
    store.reject("p2")
    with pytest.raises(RuntimeError):
        store.approve_and_run("p2", sh)
    assert "y" not in sh.user_ns


def test_edited_code_runs_and_failures_reported(sh):
    store = ProposalStore()
    store.add("p1", "generate", "z = 1")
    store.approve_and_run("p1", sh, code="z = 42")
    assert sh.user_ns["z"] == 42
    store.add("p2", "generate", "1 / 0")
    p = store.approve_and_run("p2", sh)
    assert p.status == "failed" and "ZeroDivisionError" in p.error
