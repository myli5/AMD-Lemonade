def test_health(api):
    r = api.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["backend"] == "mock" and "lemonade_reachable" in body


def test_assist_returns_explanation_and_code_and_never_executes(api):
    payload = {
        "action": "debug", "code": "avg = sum(xs) / len(xs)",
        "context": {"last_error": "ZeroDivisionError: division by zero"},
    }
    r = api.post("/v1/assist", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["action"] == "debug" and body["backend"] == "mock"
    assert "max(len(xs), 1)" in body["code"]
    assert "```python" not in body["explanation"]
    assert body["usage"]["total_tokens"] > 0 and len(body["id"]) == 8


def test_assist_flags_risky_code(app):
    from fastapi.testclient import TestClient

    from jupyter_ai_assistant.llm import Completion
    from jupyter_ai_assistant.schemas import Usage

    class Risky:
        name = "fake"

        def complete(self, messages, request):
            return Completion("```python\nimport shutil\nshutil.rmtree('data')\n```", "fake", "fake", Usage(), 1.0)

    from jupyter_ai_assistant.config import get_settings
    from jupyter_ai_assistant.server import create_app

    with TestClient(create_app(get_settings(), backend=Risky())) as c:
        body = c.post("/v1/assist", json={"action": "generate", "instruction": "clean up"}).json()
    assert any("shutil.rmtree" in w for w in body["warnings"])


def test_validation_error_for_unknown_action(api):
    assert api.post("/v1/assist", json={"action": "delete-everything"}).status_code == 422


def test_backend_failure_is_502(app):
    from fastapi.testclient import TestClient

    from jupyter_ai_assistant.config import get_settings
    from jupyter_ai_assistant.server import create_app

    class Broken:
        name = "broken"

        def complete(self, messages, request):
            raise ConnectionError("model not loaded")

    with TestClient(create_app(get_settings(), backend=Broken())) as c:
        r = c.post("/v1/assist", json={"action": "explain", "code": "x = 1"})
    assert r.status_code == 502 and "model not loaded" in r.json()["detail"]


def test_metrics_exposed(api):
    api.post("/v1/assist", json={"action": "explain", "code": "x = 1"})
    text = api.get("/metrics").text
    assert "assistant_requests_total" in text and 'action="explain"' in text
    assert "assistant_llm_latency_seconds_bucket" in text
