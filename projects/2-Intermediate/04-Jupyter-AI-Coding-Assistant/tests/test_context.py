import numpy as np

from jupyter_ai_assistant.context import collect_variables, is_assistant_cell, summarize_value


def test_summarize_numpy_and_builtins():
    assert summarize_value(np.zeros((2, 3))) == "shape=(2, 3), dtype=float64"
    assert summarize_value([1, 2, 3]).startswith("len=3")
    assert summarize_value(5) == "5"


def test_collect_variables_skips_private_modules_and_ipython_names():
    import math

    ns = {"In": [], "Out": {}, "_x": 1, "math": math, "data": np.ones(4), "f": lambda: 1, "n": 3}
    names = {v.name: v for v in collect_variables(ns)}
    assert set(names) == {"data", "f", "n"}
    assert names["data"].type == "numpy.ndarray"
    assert names["f"].type == "function"


def test_assistant_cells_detected():
    assert is_assistant_cell("%ai explain")
    assert is_assistant_cell("%%ai optimize\nx=1")
    assert is_assistant_cell("get_ipython().run_line_magic('ai', 'explain')")
    assert not is_assistant_cell("x = 1")
