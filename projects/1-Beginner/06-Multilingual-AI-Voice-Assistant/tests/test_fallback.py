"""A real engine that fails should degrade to its mock instead of breaking the conversation."""

from dataclasses import replace

from app.config import get_settings
from app.pipeline import Assistant


class BrokenLLM:
    name = "lemonade"

    def chat(self, messages, language=None):
        raise ConnectionError("Lemonade Server is not running")


def test_llm_falls_back_to_mock():
    settings = replace(get_settings(), demo_mode=False, fallback_to_mock=True)
    a = Assistant(settings)
    a.llm = BrokenLLM()
    resp = a.respond("Hello", speak=False)
    assert resp.engines["llm"] == "mock"
    assert resp.degraded and "ConnectionError" in resp.degraded[0]


def test_no_fallback_raises():
    settings = replace(get_settings(), demo_mode=False, fallback_to_mock=False)
    a = Assistant(settings)
    a.llm = BrokenLLM()
    try:
        a.respond("Hello", speak=False)
    except ConnectionError:
        return
    raise AssertionError("expected ConnectionError")
