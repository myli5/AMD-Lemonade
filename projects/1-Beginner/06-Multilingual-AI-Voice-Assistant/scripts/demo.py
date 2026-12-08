"""End-to-end demo of the assistant pipeline, runnable on any machine.

    python scripts/demo.py               # demo mode: mock ASR/LLM/TTS, no GPU needed
    python scripts/demo.py --real        # use the engines configured in .env / environment
    python scripts/demo.py --real --llm-only   # real Lemonade LLM, mock speech engines

Runs a multilingual conversation through the FastAPI app in-process, writes each
spoken reply to demo_output/*.wav and prints latency and Prometheus metrics.
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

QUESTIONS = [
    "What can you tell me about AMD Ryzen AI processors?",
    "¿Cuál es la mejor manera de aprender un nuevo idioma?",
    "Bonjour ! Peux-tu me donner une idée de recette rapide pour ce soir ?",
    "Wie funktioniert eigentlich ein Sprachmodell?",
    "मुझे स्वस्थ रहने के लिए कुछ सुझाव दीजिए।",
    "東京でおすすめの観光地はどこですか？",
    "请用简单的话解释一下什么是人工智能。",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", action="store_true", help="use real engines instead of DEMO_MODE")
    parser.add_argument("--llm-only", action="store_true", help="with --real: real LLM, mock ASR/TTS")
    parser.add_argument("--out", default=str(ROOT / "demo_output"))
    args = parser.parse_args()

    if not args.real:
        os.environ["DEMO_MODE"] = "true"
    elif args.llm_only:
        os.environ.update(ASR_ENGINE="mock", TTS_ENGINE="mock", LLM_ENGINE="lemonade")

    # Windows consoles default to a legacy code page; make sure non-Latin text prints.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from fastapi.testclient import TestClient  # noqa: PLC0415

    from app.main import app  # noqa: PLC0415
    from app.services.tts import MockTTS  # noqa: PLC0415

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with TestClient(app) as client:
        health = client.get("/health").json()
        print("=" * 78)
        print(" AMD Multilingual Voice Intelligence Assistant - demo")
        print(f" engines: {health['engines']}  demo_mode={health['demo_mode']}  gpu={health['gpu'].get('available')}")
        if health["engines"]["llm"] == "lemonade":
            print(f" lemonade: {health['lemonade']}")
        print("=" * 78)

        session = None
        for i, question in enumerate(QUESTIONS, 1):
            r = client.post("/v1/chat", json={"text": question, "session_id": session})
            r.raise_for_status()
            d = r.json()
            session = d["session_id"]
            wav = out / f"{i:02d}_{d['language']}.wav"
            if d["audio_base64"]:
                wav.write_bytes(base64.b64decode(d["audio_base64"]))
            t = d["timings"]
            print(f"\n[{i}] {d['language_name']} ({d['language']})")
            print(f"  you : {question}")
            print(f"  bot : {d['response_text']}")
            print(f"  time: LLM {t['llm_ms']:.0f} ms | TTS {t['tts_ms'] or 0:.0f} ms | total {t['total_ms']:.0f} ms"
                  f" | audio {d['audio_seconds']}s -> {wav.relative_to(ROOT) if wav.is_relative_to(ROOT) else wav}")
            for issue in d["degraded"]:
                print(f"  ! fallback: {issue}")

        # Full speech-to-speech round trip: synthesize a question, then send it as a voice upload.
        question_wav = MockTTS().synthesize("Can you summarise our conversation?", "en").wav
        r = client.post(
            "/v1/voice",
            files={"audio": ("question.wav", question_wav, "audio/wav")},
            data={"session_id": session, "transcript_hint": "Can you summarise our conversation?"},
        )
        r.raise_for_status()
        d = r.json()
        (out / "voice_roundtrip.wav").write_bytes(base64.b64decode(d["audio_base64"]))
        t = d["timings"]
        print("\n[voice] speech -> text -> LLM -> speech")
        print(f"  heard: {d['transcript']} ({d['language_name']}, engine={d['engines']['asr']})")
        print(f"  reply: {d['response_text'][:150]}")
        print(f"  time : ASR {t['asr_ms']:.0f} ms | LLM {t['llm_ms']:.0f} ms | TTS {t['tts_ms']:.0f} ms | total {t['total_ms']:.0f} ms")

        metrics = client.get("/metrics").text
        print("\n--- Prometheus metrics (excerpt) " + "-" * 45)
        for line in metrics.splitlines():
            if line.startswith(("va_language_total", "va_llm_tokens_total", "va_stage_latency_seconds_count", "va_engine_fallback_total")):
                print(" ", line)
        print(f"\nAudio replies written to {out}")


if __name__ == "__main__":
    main()
