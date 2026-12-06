import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from router.app import create_app
from router.classifier import classify, heuristic_score
from router.config import Settings


def make_settings(mode="heuristic", **routing) -> Settings:
    return Settings.model_validate({
        "lemonade": {"base_url": "http://lemonade.test/api/v1"},
        "tiers": {
            "complex": {"models": ["big"], "max_score": 1.0, "description": "hard"},
            "simple": {"models": ["tiny"], "max_score": 0.3, "description": "easy"},
            "medium": {"models": ["mid"], "max_score": 0.6, "description": "normal"},
        },
        "classifier": {"mode": mode},
        "routing": routing,
    })


class FakeLemonade:
    """Mock of Lemonade's /models, /health and /chat/completions."""

    def __init__(self, installed=("tiny", "mid", "big"), failing=(), grader_answer="medium"):
        self.installed = list(installed)
        self.failing = set(failing)
        self.grader_answer = grader_answer
        self.calls: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": m} for m in self.installed]})
        if path.endswith("/health"):
            return httpx.Response(200, json={"status": "ok"})
        body = json.loads(request.content)
        model = body["model"]
        is_grader = "request router" in body["messages"][0]["content"]
        self.calls.append(("grader:" if is_grader else "") + model)
        if model in self.failing:
            return httpx.Response(500, json={"error": "boom"})
        text = self.grader_answer if is_grader else f"answer from {model}"
        if body.get("stream"):
            chunk = {"choices": [{"delta": {"content": text}}]}
            return httpx.Response(200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": model,
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]})


def client_for(fake: FakeLemonade, settings: Settings) -> TestClient:
    return TestClient(create_app(settings, transport=httpx.MockTransport(fake.handler)))


def msgs(text):
    return [{"role": "user", "content": text}]


SIMPLE = "hi there"
MEDIUM = "Write a Python function that reverses a linked list."
COMPLEX = (
    "Analyze the trade-offs of this architecture and debug the root cause step by step:\n"
    "1. The service throws a Traceback under load\n2. Then latency spikes\n3. Finally the DB locks\n"
    "```python\ndef handler(req):\n    return db.query('SELECT * FROM t')\n```\n"
    "Why does this happen, how would you redesign it, and what are the pros and cons?"
)


# ------------------------------------------------------------------ classifier

def test_heuristic_orders_by_complexity():
    s, m, c = (heuristic_score(msgs(t))[0] for t in (SIMPLE, MEDIUM, COMPLEX))
    assert s < m < c


@pytest.mark.parametrize("text,tier", [(SIMPLE, "simple"), (MEDIUM, "medium"), (COMPLEX, "complex")])
def test_heuristic_tiers(text, tier):
    assert asyncio.run(classify(msgs(text), make_settings())).tier == tier


def test_tiers_sorted_by_score():
    assert make_settings().tier_names == ["simple", "medium", "complex"]


def test_highest_tier_must_cover_score_1():
    with pytest.raises(ValueError):
        Settings.model_validate({"tiers": {"a": {"models": ["x"], "max_score": 0.5}}})


def test_llm_mode_uses_grader_and_strips_think():
    async def grader(prompt):
        return "<think>maybe simple?</think> complex"
    cls = asyncio.run(classify(msgs(SIMPLE), make_settings("llm"), grader))
    assert (cls.tier, cls.method) == ("complex", "llm")


def test_hybrid_grader_limited_to_adjacent_tiers():
    async def always_simple(prompt):
        return "simple"
    text = "Prove that the square root of 2 is irrational, step by step."  # heuristic ~0.64, near the 0.6 boundary
    cls = asyncio.run(classify(msgs(text), make_settings("hybrid"), always_simple))
    assert cls.method == "llm" and cls.tier == "medium"


def test_grader_uses_configured_model():
    fake = FakeLemonade(grader_answer="complex")
    s = make_settings("llm")
    s.classifier.grader_models = ["not-installed", "mid"]
    with client_for(fake, s) as c:
        c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)})
    assert fake.calls == ["grader:mid", "big"]


def test_grader_failure_keeps_heuristic():
    async def grader(prompt):
        raise TimeoutError
    cls = asyncio.run(classify(msgs(SIMPLE), make_settings("llm"), grader))
    assert (cls.tier, cls.method) == ("simple", "heuristic")


def test_multimodal_content_parts():
    content = [{"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {"url": "x"}}]
    assert asyncio.run(classify([{"role": "user", "content": content}], make_settings())).tier == "simple"


# ------------------------------------------------------------------ API

@pytest.mark.parametrize("text,model", [(SIMPLE, "tiny"), (MEDIUM, "mid"), (COMPLEX, "big")])
def test_auto_routes_by_complexity(text, model):
    fake = FakeLemonade()
    with client_for(fake, make_settings()) as c:
        r = c.post("/v1/chat/completions", json={"model": "auto", "messages": msgs(text)})
    assert r.status_code == 200
    assert r.headers["x-router-model"] == model
    assert r.json()["choices"][0]["message"]["content"] == f"answer from {model}"
    assert r.json()["x_router"]["model"] == model


def test_extra_openai_fields_pass_through():
    seen = {}
    fake = FakeLemonade()
    orig = fake.handler
    def spy(req):
        if req.url.path.endswith("/chat/completions"):
            seen.update(json.loads(req.content))
        return orig(req)
    app = create_app(make_settings(), transport=httpx.MockTransport(spy))
    with TestClient(app) as c:
        c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE), "temperature": 0.2, "max_tokens": 7})
    assert seen["temperature"] == 0.2 and seen["max_tokens"] == 7 and seen["model"] == "tiny"


def test_model_options_merged_client_wins():
    sent = []
    fake = FakeLemonade()
    orig = fake.handler
    def spy(req):
        if req.url.path.endswith("/chat/completions"):
            sent.append(json.loads(req.content))
        return orig(req)
    s = make_settings()
    s.model_options = {"tiny": {"chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.1}}
    with TestClient(create_app(s, transport=httpx.MockTransport(spy))) as c:
        c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE), "temperature": 0.9})
        c.post("/v1/chat/completions", json={"messages": msgs(COMPLEX)})
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False} and sent[0]["temperature"] == 0.9
    assert "chat_template_kwargs" not in sent[1]  # other models untouched


def test_force_tier_via_model_name_and_header():
    with client_for(FakeLemonade(), make_settings()) as c:
        assert c.post("/v1/chat/completions", json={"model": "router/complex", "messages": msgs(SIMPLE)}).headers["x-router-model"] == "big"
        assert c.post("/v1/chat/completions", json={"model": "medium", "messages": msgs(SIMPLE)}).headers["x-router-model"] == "mid"
        r = c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)}, headers={"X-Router-Tier": "complex"})
        assert r.headers["x-router-model"] == "big" and r.headers["x-router-method"] == "override"
        assert c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)}, headers={"X-Router-Tier": "nope"}).status_code == 400


def test_explicit_model_passthrough():
    fake = FakeLemonade()
    with client_for(fake, make_settings()) as c:
        r = c.post("/v1/chat/completions", json={"model": "some-other-model", "messages": msgs(COMPLEX)})
    assert r.headers["x-router-model"] == "some-other-model"
    assert fake.calls == ["some-other-model"]


def test_fallback_goes_up_then_down():
    fake = FakeLemonade(failing={"mid"})
    with client_for(fake, make_settings()) as c:
        r = c.post("/v1/chat/completions", json={"messages": msgs(MEDIUM)})
        assert r.headers["x-router-model"] == "big" and r.headers["x-router-attempts"] == "2"
        assert c.get("/stats").json()["fallbacks"] == 1


def test_unavailable_models_skipped():
    fake = FakeLemonade(installed=["tiny"])
    with client_for(fake, make_settings()) as c:
        r = c.post("/v1/chat/completions", json={"messages": msgs(COMPLEX)})
    assert r.headers["x-router-model"] == "tiny"
    assert fake.calls == ["tiny"]  # never tried uninstalled models
    assert r.headers["x-router-tier"] == "complex" and r.headers["x-router-served-tier"] == "simple"
    assert r.json()["x_router"]["served_tier"] == "simple"


def test_cross_tier_service_counts_as_fallback():
    with client_for(FakeLemonade(installed=["big"]), make_settings()) as c:
        c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)})
        c.post("/v1/chat/completions", json={"messages": msgs(COMPLEX)})
        assert c.get("/stats").json()["fallbacks"] == 1


def test_proof_request_is_complex():
    text = "Prove that the square root of 2 is irrational, step by step."
    assert asyncio.run(classify(msgs(text), make_settings())).tier == "complex"


def test_live_complex_prompt_is_complex():
    text = ("Analyze the trade-offs between optimistic and pessimistic locking, then design a step by step "
            "strategy to debug a deadlock in a Postgres-backed web service. Why does each step matter?")
    assert asyncio.run(classify(msgs(text), make_settings())).tier == "complex"


def test_no_models_installed_503():
    with client_for(FakeLemonade(installed=[]), make_settings()) as c:
        r = c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)})
    assert r.status_code == 503 and "configured_models" in r.json()["detail"]


def test_all_fail_502():
    with client_for(FakeLemonade(failing={"tiny", "mid", "big"}), make_settings()) as c:
        r = c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)})
    assert r.status_code == 502 and len(r.json()["detail"]["attempts"]) == 3


def test_lemonade_down_stops_after_first_attempt():
    def down(request):
        raise httpx.ConnectError("refused", request=request)
    app = create_app(make_settings(), transport=httpx.MockTransport(down))
    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)})
    assert r.status_code == 502
    assert "unreachable" in r.json()["detail"]["error"] and len(r.json()["detail"]["attempts"]) == 1


def test_many_reasoning_signals_reach_complex():
    text = "Explain the trade-offs between Raft and Paxos and design a step by step migration plan"
    assert asyncio.run(classify(msgs(text), make_settings())).tier == "complex"


def test_streaming_with_fallback():
    fake = FakeLemonade(failing={"tiny"})
    with client_for(fake, make_settings()) as c:
        with c.stream("POST", "/v1/chat/completions", json={"messages": msgs(SIMPLE), "stream": True}) as r:
            body = r.read().decode()
            assert r.headers["x-router-model"] == "mid"
    assert "answer from mid" in body and "[DONE]" in body


def test_hybrid_mode_calls_grader_only_near_boundary():
    fake = FakeLemonade(grader_answer="complex")
    with client_for(fake, make_settings("hybrid")) as c:
        c.post("/v1/chat/completions", json={"messages": msgs(SIMPLE)})       # score 0, far from boundary
    assert not any(x.startswith("grader:") for x in fake.calls)


def test_route_dry_run_and_models_and_tiers():
    fake = FakeLemonade(installed=["tiny", "big"])
    with client_for(fake, make_settings()) as c:
        r = c.post("/v1/route", json={"messages": msgs(MEDIUM)}).json()
        assert r["tier"] == "medium" and [x["model"] for x in r["candidates"]] == ["big", "tiny"]
        ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
        assert ids[:4] == ["auto", "router/simple", "router/medium", "router/complex"] and "tiny" in ids
        assert c.get("/v1/tiers").json()["medium"]["models"] == [{"id": "mid", "available": False}]
        assert c.get("/health").json()["status"] == "ok"
    assert fake.calls == []  # dry run generated nothing
