import base64
import io
import os
import wave

import pytest

os.environ["DEMO_MODE"] = "true"

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.languages import detect_language, to_xtts_language  # noqa: E402
from app.main import app  # noqa: E402
from app.services.tts import MockTTS, clean_for_speech  # noqa: E402

get_settings.cache_clear()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _is_wav(data: bytes) -> bool:
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() > 0


@pytest.mark.parametrize(
    "text,lang",
    [
        ("What is the weather like today?", "en"),
        ("¿Cuál es la capital de España?", "es"),
        ("Bonjour, comment ça va ?", "fr"),
        ("Wie spät ist es und was machst du?", "de"),
        ("東京でおすすめの観光地はどこですか？", "ja"),
        ("请解释一下人工智能。", "zh"),
        ("안녕하세요, 잘 지내세요?", "ko"),
        ("मुझे कुछ सुझाव दीजिए", "hi"),
        ("ما هو الذكاء الاصطناعي؟", "ar"),
        ("Привет, как дела?", "ru"),
        ("Can you summarise our conversation?", "en"),
        ("Can you tell me a joke", "en"),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_xtts_language_mapping():
    assert to_xtts_language("zh") == "zh-cn"
    assert to_xtts_language("pt-BR") == "pt"
    assert to_xtts_language("xx") == "en"


def test_clean_for_speech():
    assert clean_for_speech("**Hi** see https://amd.com\n- item `x`") == "Hi see item x"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["demo_mode"] is True
    assert body["engines"] == {"asr": "mock", "llm": "mock", "tts": "mock"}


def test_languages(client):
    codes = {lang["code"] for lang in client.get("/languages").json()}
    assert {"en", "es", "hi", "zh", "ja"} <= codes


def test_chat_detects_language_and_speaks(client):
    r = client.post("/v1/chat", json={"text": "¿Qué hora es en Madrid?"})
    assert r.status_code == 200
    d = r.json()
    assert d["language"] == "es"
    assert "Preguntaste" in d["response_text"]
    assert _is_wav(base64.b64decode(d["audio_base64"]))
    assert d["timings"]["tts_ms"] is not None


def test_chat_without_speech(client):
    d = client.post("/v1/chat", json={"text": "Hello", "speak": False}).json()
    assert d["audio_base64"] is None and d["timings"]["tts_ms"] is None


def test_session_keeps_history(client):
    a = client.post("/v1/chat", json={"text": "Hello there", "speak": False}).json()
    b = client.post("/v1/chat", json={"text": "And again", "session_id": a["session_id"], "speak": False}).json()
    assert b["session_id"] == a["session_id"]
    assert client.delete(f"/v1/sessions/{a['session_id']}").json()["cleared"] is True


def test_voice_roundtrip(client):
    wav = MockTTS().synthesize("Hallo", "de").wav
    r = client.post(
        "/v1/voice",
        files={"audio": ("q.wav", wav, "audio/wav")},
        data={"transcript_hint": "Wie geht es dir heute?"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["transcript"] == "Wie geht es dir heute?"
    assert d["language"] == "de"
    assert d["timings"]["asr_ms"] is not None


def test_voice_rejects_empty_upload(client):
    r = client.post("/v1/voice", files={"audio": ("q.wav", b"", "audio/wav")})
    assert r.status_code == 400


def test_synthesize(client):
    r = client.post("/v1/synthesize", json={"text": "Bonjour tout le monde", "language": "fr"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
    assert _is_wav(r.content)
    assert client.post("/v1/synthesize", json={"text": "x", "language": "klingon"}).status_code == 400


def test_metrics(client):
    client.post("/v1/chat", json={"text": "Hello metrics", "speak": False})
    text = client.get("/metrics").text
    assert "va_stage_latency_seconds_bucket" in text
    assert 'va_language_total{language="en"}' in text
