"""Executes notebooks/demo.ipynb end to end against the mock backend."""

import os
from pathlib import Path

import nbformat
import pytest

pytestmark = pytest.mark.notebook
DEMO = Path(__file__).resolve().parents[1] / "notebooks" / "demo.ipynb"


def test_demo_notebook_runs(monkeypatch):
    from nbclient import NotebookClient

    monkeypatch.setenv("ASSISTANT_BACKEND", "mock")
    monkeypatch.setenv("ASSISTANT_API_PORT", "8798")
    nb = nbformat.read(DEMO, as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(DEMO.parent)}}).execute()
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "same result: True" in text
    assert text.count(": executed") == 3
