"""Lemonade client against a fake OpenAI-compatible SSE server, plus report rendering."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hybrid_pipeline.lemonade import LemonadeClient, describe_device, discover_base_url, is_chat_model
from hybrid_pipeline.report import render_html

MODELS = {"data": [
    {"id": "Qwen3-4B-GGUF", "recipe": "llamacpp", "labels": ["chat", "reasoning"], "size": 2.2, "downloaded": True},
    {"id": "Small-Chat", "recipe": "llamacpp", "labels": ["chat"], "size": 1.0, "downloaded": True},
    {"id": "nomic-embed", "recipe": "llamacpp", "labels": ["embeddings"], "size": 0.1, "downloaded": True},
]}


class FakeLemonade(BaseHTTPRequestHandler):
    loaded: list = []

    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/health"):
            self._json({"status": "ok", "all_models_loaded": FakeLemonade.loaded})
        elif self.path.endswith("/models"):
            self._json(MODELS)
        elif self.path.endswith("/stats"):
            self._json({"time_to_first_token": 0.1, "tokens_per_second": 50.0})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/load"):
            FakeLemonade.loaded = [{"model_name": req["model_name"], "type": "llm", "pid": 4242,
                                    "device": "gpu", "recipe": "llamacpp"}]
            self._json({"status": "success"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ["Hello", " world", "!"]:
            event = {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.flush()
        usage = {"choices": [{"delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())


@pytest.fixture()
def server():
    FakeLemonade.loaded = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLemonade)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/api/v1"
    srv.shutdown()


def test_model_selection_load_and_stream(server):
    c = LemonadeClient(server, timeout_s=10)
    model, info = c.resolve_model("")
    assert model == "Small-Chat"  # non-reasoning chat model preferred, embeddings never
    assert c.backend_info(model) is None
    c.load(model)
    assert c.backend_info(model)["pid"] == 4242
    assert c.resolve_model("")[0] == "Small-Chat"  # now the loaded LLM
    tokens = []
    out = c.chat_stream(model, [{"role": "user", "content": "hi"}], 16, 0.0, tokens.append)
    assert out["text"] == "Hello world!" and tokens == ["Hello", " world", "!"]
    assert out["output_tokens"] == 3 and out["output_tokens_source"] == "usage"
    assert out["ttft_s"] is not None and out["ttft_s"] <= out["total_s"]
    assert c.stats()["tokens_per_second"] == 50.0


def test_discover_prefers_configured_url(server):
    assert discover_base_url(server) == server


def test_helpers():
    assert is_chat_model(MODELS["data"][0]) and not is_chat_model(MODELS["data"][2])
    assert describe_device("llamacpp", "gpu") == "iGPU (llama.cpp)"
    assert describe_device("oga-hybrid", None) == "NPU + iGPU (OGA hybrid)"


def test_report_renders_with_missing_telemetry():
    result = {
        "started_utc": "2026-01-01T00:00:00+00:00", "tool": "t", "end_to_end_s": 1.0,
        "devices": {"cpu": "cpu", "onnxruntime": {}}, "cross_check": None,
        "stages": {
            "npu": {"status": "error", "error": "boom <script>"},
            "igpu": {"status": "disabled"},
            "llm": {"status": "skipped", "reason": "no server"},
        },
        "telemetry": {"samples": [{"t": 0.0, "rss_mb": 100.0}, {"t": 1.0, "rss_mb": 120.0}],
                      "available": {"process_memory": True}, "baseline": {}},
    }
    page = render_html(result)
    assert page.startswith("<!DOCTYPE html>")
    assert "boom &lt;script&gt;" in page  # escaped
    assert "No data: this counter is not available" in page  # power chart degrades
