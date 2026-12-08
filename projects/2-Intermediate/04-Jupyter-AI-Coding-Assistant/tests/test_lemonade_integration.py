"""Runs only when a real Lemonade Server is reachable (LEMONADE_BASE_URL)."""

import pytest

from jupyter_ai_assistant.config import Settings
from jupyter_ai_assistant.llm import LemonadeBackend, probe_lemonade
from jupyter_ai_assistant.prompts import build_messages, extract_code
from jupyter_ai_assistant.schemas import Action, AssistRequest

pytestmark = pytest.mark.lemonade


@pytest.fixture(scope="module")
def settings():
    s = Settings(backend="lemonade")
    up, models = probe_lemonade(s)
    if not up:
        pytest.skip(f"Lemonade Server not reachable at {s.lemonade_base_url}")
    if s.model not in models:
        pytest.skip(f"Model {s.model} not loaded; available: {models}")
    return s


def test_generate_real_code(settings):
    req = AssistRequest(action=Action.generate, instruction="Write a function fib(n) returning the n-th Fibonacci number.")
    out = LemonadeBackend(settings).complete(build_messages(req), req)
    code = extract_code(out.text)
    assert code and "def fib" in code
    ns = {}
    exec(compile(code, "<lemonade>", "exec"), ns)  # test-only: verifies the model output is runnable
    assert ns["fib"](10) == 55
