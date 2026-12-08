from jupyter_ai_assistant.prompts import build_messages, extract_code, render_context, strip_code
from jupyter_ai_assistant.schemas import (Action, AssistRequest, CellInfo, EnvironmentInfo,
                                          NotebookContext, VariableInfo)


def test_messages_contain_selected_code_and_task():
    req = AssistRequest(action=Action.optimize, code="for i in range(10): x += i", instruction="use numpy")
    system, user = build_messages(req)
    assert system["role"] == "system" and "ROCm" in system["content"]
    assert "## Task: optimize" in user["content"]
    assert "for i in range(10)" in user["content"]
    assert "use numpy" in user["content"]


def test_context_sections_rendered():
    ctx = NotebookContext(
        previous_cells=[CellInfo(index=1, source="import numpy as np"), CellInfo(index=2, source="a = np.ones(3)")],
        variables=[VariableInfo(name="a", type="numpy.ndarray", summary="shape=(3,), dtype=float64")],
        last_error="Traceback...\nNameError: name 'b' is not defined",
        environment=EnvironmentInfo(python="3.12.0", torch="2.9.0+rocm7.2", rocm="7.2", accelerator="rocm",
                                    device_name="AMD Radeon 8060S"),
    )
    text = render_context(ctx, 5000)
    assert "In [2]" in text and "`a`: numpy.ndarray" in text
    assert "NameError" in text and "AMD Radeon 8060S" in text and "ROCm/HIP 7.2" in text
    # history is kept oldest-first
    assert text.index("In [1]") < text.index("In [2]")


def test_context_budget_drops_old_cells_first():
    cells = [CellInfo(index=i, source=f"x{i} = {'1' * 300}") for i in range(1, 30)]
    text = render_context(NotebookContext(previous_cells=cells), 2000)
    assert "In [29]" in text and "In [1]:" not in text
    assert len(text) <= 2200


def test_extract_code_picks_largest_python_block():
    reply = "Fix:\n```python\nx = 1\n```\nFull cell:\n```python\nimport numpy as np\nx = np.arange(3)\n```\n"
    assert extract_code(reply) == "import numpy as np\nx = np.arange(3)"
    assert extract_code("no code here") is None
    assert extract_code("```\nprint(1)\n```") == "print(1)"


def test_strip_code_removes_only_proposed_block():
    reply = "Small: \n```python\nx = 1\n```\nFull:\n```python\nimport numpy as np\ny = 2\n```\nDone."
    code = extract_code(reply)
    out = strip_code(reply, code)
    assert "import numpy" not in out and "x = 1" in out and "Done." in out
