from types import SimpleNamespace

from jupyter_ai_assistant.config import Settings
from jupyter_ai_assistant.llm import LemonadeBackend, MockBackend
from jupyter_ai_assistant.prompts import build_messages, extract_code
from jupyter_ai_assistant.schemas import Action, AssistRequest, NotebookContext, VariableInfo


class FakeCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        msg = SimpleNamespace(content="Use a comprehension.\n```python\nys = [x * 2 for x in xs]\n```")
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage, model=kwargs["model"])


def test_lemonade_backend_uses_openai_chat_api():
    fake = FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    settings = Settings(model="Qwen3-Coder-30B-A3B-Instruct-GGUF", temperature=0.1, max_tokens=512)
    req = AssistRequest(action=Action.optimize, code="ys = []\nfor x in xs: ys.append(x*2)")
    out = LemonadeBackend(settings, client=client).complete(build_messages(req), req)
    call = fake.calls[0]
    assert call["model"] == "Qwen3-Coder-30B-A3B-Instruct-GGUF"
    assert call["temperature"] == 0.1 and call["max_tokens"] == 512
    assert call["messages"][0]["role"] == "system"
    assert out.backend == "lemonade" and out.usage.total_tokens == 150
    assert extract_code(out.text) == "ys = [x * 2 for x in xs]"


def test_mock_debug_fixes_typo_using_kernel_variables():
    req = AssistRequest(
        action=Action.debug, code="total = sum(valuse)",
        context=NotebookContext(last_error="NameError: name 'valuse' is not defined",
                                variables=[VariableInfo(name="values", type="list")]),
    )
    text = MockBackend().complete(build_messages(req), req).text
    assert extract_code(text) == "total = sum(values)"


def test_mock_optimize_vectorizes_distance_loop():
    code = "for i in range(n):\n    for j in range(n):\n        d[i][j] = ((p[i]-p[j])**2).sum() ** 0.5"
    req = AssistRequest(action=Action.optimize, code=code)
    text = MockBackend().complete(build_messages(req), req).text
    assert "torch.cdist" in extract_code(text)


def test_mock_generate_gpu_benchmark():
    req = AssistRequest(action=Action.generate, instruction="benchmark matmul on the GPU")
    code = extract_code(MockBackend().complete(build_messages(req), req).text)
    assert "torch.cuda.synchronize" in code
    compile(code, "<generated>", "exec")
