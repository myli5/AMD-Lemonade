"""LLM client for Lemonade Server (OpenAI-compatible API), plus a mock for demos."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from ..config import Settings
from ..languages import normalize

log = logging.getLogger(__name__)


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    engine: str = ""


class LemonadeLLM:
    """Talks to Lemonade Server's /chat/completions endpoint (Ryzen AI NPU/iGPU, Radeon GPU or CPU)."""

    name = "lemonade"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = httpx.Client(
            base_url=settings.lemonade_base_url,
            timeout=settings.llm_timeout,
            headers={"Authorization": f"Bearer {settings.lemonade_api_key}"},
        )

    def chat(self, messages: list[dict], language: str | None = None) -> LLMResult:
        payload = {
            "model": self.settings.lemonade_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "stream": False,
        }
        resp = self.client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"] or ""
        # Reasoning models (e.g. Qwen3) may emit <think>...</think>: never speak that.
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        usage = data.get("usage") or {}
        return LLMResult(
            text=text.strip(),
            model=data.get("model", self.settings.lemonade_model),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            engine=self.name,
        )

    def health(self) -> dict:
        try:
            resp = self.client.get("/models", timeout=3)
            resp.raise_for_status()
            models = [m.get("id") for m in resp.json().get("data", [])]
            return {"ok": True, "models": models, "url": self.settings.lemonade_base_url}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc), "url": self.settings.lemonade_base_url}


_MOCK_REPLIES = {
    "en": "You asked: \"{q}\". I'm running in demo mode, so this answer is simulated. Connect Lemonade Server and I'll answer with a real local model on your AMD hardware.",
    "es": "Preguntaste: \"{q}\". Estoy en modo demostración, así que esta respuesta es simulada. Conecta Lemonade Server y responderé con un modelo local en tu hardware AMD.",
    "fr": "Vous avez demandé : « {q} ». Je fonctionne en mode démo, cette réponse est donc simulée. Connectez Lemonade Server et je répondrai avec un vrai modèle local sur votre matériel AMD.",
    "de": "Du hast gefragt: „{q}“. Ich laufe im Demo-Modus, daher ist diese Antwort simuliert. Verbinde Lemonade Server, dann antworte ich mit einem echten lokalen Modell auf deiner AMD-Hardware.",
    "it": "Hai chiesto: \"{q}\". Sono in modalità demo, quindi questa risposta è simulata. Collega Lemonade Server e risponderò con un vero modello locale sul tuo hardware AMD.",
    "pt": "Você perguntou: \"{q}\". Estou em modo de demonstração, então esta resposta é simulada. Conecte o Lemonade Server e responderei com um modelo local no seu hardware AMD.",
    "hi": "आपने पूछा: \"{q}\". मैं डेमो मोड में चल रहा हूँ, इसलिए यह उत्तर नकली है। Lemonade Server जोड़ें और मैं आपके AMD हार्डवेयर पर असली लोकल मॉडल से जवाब दूँगा।",
    "zh": "你问的是：“{q}”。我正在演示模式下运行，所以这个回答是模拟的。连接 Lemonade Server 后，我会在你的 AMD 硬件上用真正的本地模型回答。",
    "ja": "ご質問は「{q}」ですね。現在デモモードのため、この回答はシミュレーションです。Lemonade Server に接続すると、AMD ハードウェア上のローカルモデルでお答えします。",
    "ko": "질문하신 내용은 \"{q}\"입니다. 지금은 데모 모드라서 이 답변은 시뮬레이션입니다. Lemonade Server를 연결하면 AMD 하드웨어의 로컬 모델로 답변해 드릴게요.",
    "ar": "سألت: \"{q}\". أنا أعمل في وضع العرض التوضيحي، لذا هذه الإجابة محاكاة. قم بتوصيل Lemonade Server وسأجيب باستخدام نموذج محلي حقيقي على عتاد AMD الخاص بك.",
    "ru": "Вы спросили: «{q}». Я работаю в демо-режиме, поэтому ответ смоделирован. Подключите Lemonade Server, и я отвечу с помощью настоящей локальной модели на вашем оборудовании AMD.",
}


class MockLLM:
    name = "mock"

    def chat(self, messages: list[dict], language: str | None = None) -> LLMResult:
        question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        template = _MOCK_REPLIES.get(normalize(language) or "en", _MOCK_REPLIES["en"])
        text = template.format(q=question.strip()[:120])
        return LLMResult(
            text=text,
            model="mock-llm",
            prompt_tokens=sum(len(m["content"].split()) for m in messages),
            completion_tokens=len(text.split()),
            engine=self.name,
        )

    def health(self) -> dict:
        return {"ok": True, "models": ["mock-llm"], "url": None}


def build_llm(settings: Settings):
    if settings.llm_engine == "lemonade":
        return LemonadeLLM(settings)
    return MockLLM()
