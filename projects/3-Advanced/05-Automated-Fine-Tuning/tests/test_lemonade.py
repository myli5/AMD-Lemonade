"""LemonadeClient tests against a fake HTTP session (no server needed)."""
import json

import pytest

from ftpipe.lemonade import LemonadeClient, LemonadeError


class FakeResponse:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._body = body if body is not None else {}
        self.content = json.dumps(self._body).encode()
        self.text = self.content.decode()

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, routes):
        self.routes = routes  # {(method, path): FakeResponse}
        self.headers = {}
        self.calls = []

    def _resp(self, method, url, **kw):
        path = url.split("13305", 1)[1]
        self.calls.append((method, path, kw.get("json")))
        return self.routes.get((method, path), FakeResponse(404, {"error": "nope"}))

    def get(self, url, **kw):
        return self._resp("GET", url, **kw)

    def request(self, method, url, **kw):
        return self._resp(method, url, **kw)


def test_falls_back_to_legacy_api_prefix():
    s = FakeSession({("GET", "/api/v1/health"): FakeResponse(body={"status": "ok"})})
    c = LemonadeClient("http://localhost:13305", session=s)
    assert c.prefix == "/api/v1"
    assert c.health() == {"status": "ok"}


def test_chat_parses_content_and_usage():
    s = FakeSession({
        ("GET", "/v1/health"): FakeResponse(body={"status": "ok"}),
        ("POST", "/v1/chat/completions"): FakeResponse(body={
            "choices": [{"message": {"role": "assistant", "content": "3.11 miles"}}],
            "usage": {"completion_tokens": 4}}),
    })
    c = LemonadeClient("http://localhost:13305", session=s)
    out = c.chat("user.x", [{"role": "user", "content": "5 km in miles?"}])
    assert out["text"] == "3.11 miles" and out["completion_tokens"] == 4
    assert s.calls[-1][2]["model"] == "user.x"


def test_errors_raise_and_unreachable_server():
    s = FakeSession({("GET", "/v1/health"): FakeResponse(body={})})
    c = LemonadeClient("http://localhost:13305", session=s)
    with pytest.raises(LemonadeError):
        c.delete("user.missing")
    with pytest.raises(LemonadeError):
        LemonadeClient("http://localhost:13305", session=FakeSession({})).prefix
