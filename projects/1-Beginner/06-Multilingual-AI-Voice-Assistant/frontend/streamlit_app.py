"""Streamlit UI for the AMD Multilingual Voice Intelligence Assistant.

Run:  streamlit run frontend/streamlit_app.py
"""

from __future__ import annotations

import base64
import os
import uuid

import requests
import streamlit as st

# 127.0.0.1, not "localhost": avoids a ~2 s IPv6 fallback per request on Windows
DEFAULT_BACKEND = os.getenv("BACKEND_URL", "http://127.0.0.1:8080")

DEMO_PHRASES = [
    ("🇬🇧 English", "What can you tell me about AMD Ryzen AI processors?"),
    ("🇪🇸 Español", "¿Cuál es la mejor manera de aprender un nuevo idioma?"),
    ("🇫🇷 Français", "Bonjour ! Peux-tu me donner une idée de recette rapide pour ce soir ?"),
    ("🇩🇪 Deutsch", "Wie funktioniert eigentlich ein Sprachmodell?"),
    ("🇮🇳 हिन्दी", "मुझे स्वस्थ रहने के लिए कुछ सुझाव दीजिए।"),
    ("🇯🇵 日本語", "東京でおすすめの観光地はどこですか？"),
    ("🇨🇳 中文", "请用简单的话解释一下什么是人工智能。"),
    ("🇸🇦 العربية", "ما هي فوائد تشغيل الذكاء الاصطناعي محليًا؟"),
]

st.set_page_config(page_title="AMD Voice Intelligence Assistant", page_icon="🎙️", layout="wide")

st.markdown(
    """
    <style>
      .hero {padding: 1.1rem 1.4rem; border-radius: 14px;
             background: linear-gradient(120deg, #06142b 0%, #0a3a78 55%, #0070c0 130%); color: #fff;}
      .hero h1 {margin: 0; font-size: 1.7rem;}
      .hero p {margin: .25rem 0 0; opacity: .85;}
      .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem;
             background:#0070c01f; border:1px solid #0070c066; color:#00508a; margin-right:6px;}
      .warn {color:#b45309; font-size:.85rem;}
    </style>
    <div class="hero">
      <h1>🎙️ AMD Multilingual Voice Intelligence Assistant</h1>
      <p>Speak in any of 17 languages · Whisper → Lemonade Server LLM → XTTS-v2 / Piper · 100% local</p>
    </div>
    """,
    unsafe_allow_html=True,
)

ss = st.session_state
ss.setdefault("session_id", uuid.uuid4().hex)
ss.setdefault("history", [])
ss.setdefault("last_audio_id", None)


# ---------------------------------------------------------------- backend calls
@st.cache_data(ttl=10, show_spinner=False)
def fetch_health(url: str):
    try:
        return requests.get(f"{url}/health", timeout=5).json()
    except Exception as exc:  # noqa: BLE001
        return {"status": "down", "error": str(exc)}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_languages(url: str):
    try:
        return requests.get(f"{url}/languages", timeout=5).json()
    except Exception:  # noqa: BLE001
        return []


def call_voice(url, audio_bytes, filename, language, speak, hint=None):
    files = {"audio": (filename, audio_bytes)}
    data = {"session_id": ss.session_id, "speak": str(speak).lower()}
    if language:
        data["language"] = language
    if hint:
        data["transcript_hint"] = hint
    r = requests.post(f"{url}/v1/voice", files=files, data=data, timeout=600)
    r.raise_for_status()
    return r.json()


def call_chat(url, text, language, speak):
    body = {"text": text, "session_id": ss.session_id, "language": language, "speak": speak}
    r = requests.post(f"{url}/v1/chat", json=body, timeout=600)
    r.raise_for_status()
    return r.json()


def run(fn, *args):
    with st.spinner("Listening, thinking and speaking…"):
        try:
            result = fn(*args)
        except requests.HTTPError as exc:
            detail = exc.response.json().get("detail", exc.response.text) if exc.response is not None else exc
            st.error(f"Backend error: {detail}")
            return
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not reach the backend: {exc}")
            return
    ss.history.append(result)
    ss.session_id = result["session_id"]


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    backend = st.text_input("Backend URL", DEFAULT_BACKEND)
    health = fetch_health(backend)

    if health.get("status") == "ok":
        st.success("Backend online")
        eng = health["engines"]
        st.markdown(
            f"<span class='pill'>ASR: {eng['asr']}</span><span class='pill'>LLM: {eng['llm']}</span>"
            f"<span class='pill'>TTS: {eng['tts']}</span>",
            unsafe_allow_html=True,
        )
        if health.get("demo_mode"):
            st.info("**Demo mode** – simulated engines, no GPU or models needed.")
        lem = health.get("lemonade", {})
        if eng["llm"] == "lemonade":
            if lem.get("ok"):
                st.caption(f"🍋 Lemonade: `{health.get('llm_model')}`")
            else:
                st.markdown(f"<p class='warn'>🍋 Lemonade unreachable at {lem.get('url')}</p>", unsafe_allow_html=True)
        gpu = health.get("gpu", {})
        st.caption(
            f"🟦 GPU: {gpu.get('name')} (ROCm {gpu.get('rocm') or 'n/a'})" if gpu.get("available") else "GPU: not detected (CPU)"
        )
    else:
        st.error(f"Backend offline: {health.get('error', '')[:120]}")

    langs = fetch_languages(backend)
    options = {"🌐 Auto-detect": None} | {f"{l['name']} ({l['code']})": l["code"] for l in langs}
    language = options[st.selectbox("Language", list(options))]
    speak = st.toggle("🔊 Spoken reply", value=True)
    autoplay = st.toggle("▶️ Autoplay reply", value=True)

    if st.button("🗑️ New conversation", use_container_width=True):
        try:
            requests.delete(f"{backend}/v1/sessions/{ss.session_id}", timeout=5)
        except Exception:  # noqa: BLE001
            pass
        ss.history, ss.session_id = [], uuid.uuid4().hex
        st.rerun()

    st.divider()
    st.caption("📈 Monitoring: Grafana on :3000 · Prometheus on :9090 · API docs at /docs")

# ---------------------------------------------------------------- input tabs
tab_speak, tab_type, tab_demo = st.tabs(["🎙️ Speak", "⌨️ Type", "🧪 Demo phrases"])

with tab_speak:
    col_rec, col_up = st.columns(2)
    with col_rec:
        recorded = st.audio_input("Record your question") if hasattr(st, "audio_input") else None
    with col_up:
        uploaded = st.file_uploader("…or upload audio", type=["wav", "mp3", "m4a", "ogg", "webm", "flac"])
    clip = recorded or uploaded
    if health.get("demo_mode"):
        hint = st.text_input(
            "Demo mode: what did you say?",
            placeholder="The mock ASR can't hear – type the transcript it should use",
        )
    else:
        hint = None
    if clip is not None:
        clip_id = (clip.name, clip.size)
        if clip_id != ss.last_audio_id and st.button("Send voice question", type="primary"):
            ss.last_audio_id = clip_id
            run(call_voice, backend, clip.getvalue(), clip.name or "question.wav", language, speak, hint)

with tab_type:
    with st.form("chat", clear_on_submit=True):
        text = st.text_area("Ask anything, in any language", height=90)
        if st.form_submit_button("Ask", type="primary") and text.strip():
            run(call_chat, backend, text.strip(), language, speak)

with tab_demo:
    st.caption("One-click multilingual questions – the assistant detects each language and answers in it.")
    cols = st.columns(4)
    for i, (label, phrase) in enumerate(DEMO_PHRASES):
        if cols[i % 4].button(label, use_container_width=True, help=phrase):
            run(call_chat, backend, phrase, None, speak)

# ---------------------------------------------------------------- conversation
st.subheader("💬 Conversation")
if not ss.history:
    st.caption("No messages yet – speak, type, or try a demo phrase.")

for idx, turn in enumerate(reversed(ss.history)):
    newest = idx == 0
    with st.chat_message("user", avatar="🗣️"):
        st.markdown(f"{turn['transcript']}  \n<span class='pill'>{turn['language_name']}</span>", unsafe_allow_html=True)
    with st.chat_message("assistant", avatar="🤖"):
        st.write(turn["response_text"])
        if turn.get("audio_base64"):
            st.audio(base64.b64decode(turn["audio_base64"]), format="audio/wav", autoplay=autoplay and newest)
        t = turn["timings"]
        parts = [f"ASR {t['asr_ms']:.0f} ms"] if t.get("asr_ms") is not None else []
        parts.append(f"LLM {t['llm_ms']:.0f} ms")
        if t.get("tts_ms") is not None:
            parts.append(f"TTS {t['tts_ms']:.0f} ms")
        parts.append(f"**total {t['total_ms']:.0f} ms**")
        st.caption(" · ".join(parts) + f" · model `{turn['model']}`")
        for d in turn.get("degraded", []):
            st.caption(f"⚠️ fell back to mock – {d}")

if ss.history:
    st.subheader("⏱️ Latency breakdown")
    rows = [
        {
            "turn": f"#{i + 1} {h['language']}",
            "ASR": h["timings"].get("asr_ms") or 0,
            "LLM": h["timings"]["llm_ms"],
            "TTS": h["timings"].get("tts_ms") or 0,
        }
        for i, h in enumerate(ss.history)
    ]
    st.bar_chart(
        rows, x="turn", y=["ASR", "LLM", "TTS"], y_label="ms", stack=True,
        color=["#7FB8E6", "#0070C0", "#06305E"],  # AMD blue shades
    )
