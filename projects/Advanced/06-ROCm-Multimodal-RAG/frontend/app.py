"""Streamlit interface: upload PDFs / images / video and ask questions about them."""
import os

import requests
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://127.0.0.1:8080").rstrip("/")
FILE_TYPES = ["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "mp4", "mov", "avi", "mkv", "webm"]
STATUS_ICON = {"ready": "✅", "processing": "⏳", "queued": "🕒", "error": "❌"}

st.set_page_config(page_title="Local Multimodal AI on AMD", page_icon="🍋", layout="wide")


# --------------------------------------------------------------------------- API helpers
def api(method: str, path: str, **kwargs):
    try:
        r = requests.request(method, f"{BACKEND}{path}", timeout=kwargs.pop("timeout", 30), **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        detail = getattr(e.response, "text", "") if getattr(e, "response", None) is not None else ""
        st.error(f"{method} {path} failed: {e} {detail}")
        return None


@st.cache_data(ttl=10, show_spinner=False)
def health():
    try:
        return requests.get(f"{BACKEND}/health", timeout=10).json()
    except requests.RequestException as e:
        return {"backend": {"ok": False, "error": str(e)}}


@st.cache_data(ttl=3600, show_spinner=False)
def asset_bytes(rel: str):
    r = requests.get(f"{BACKEND}/assets/{rel}", timeout=30)
    return r.content if r.ok else None


def where(src: dict) -> str:
    if src.get("timestamp") is not None:
        return f"{src['timestamp']:.0f}s"
    return f"page {src.get('page')}"


def render_sources(result: dict):
    sources = result.get("sources") or []
    steps = result.get("steps") or []
    if steps:
        st.caption(":material/build: Agent tool calls: " + " → ".join(
            f"`{s['tool']}({', '.join(f'{k}={v!r}' for k, v in s['args'].items())})`" for s in steps))
    with st.expander(f"Sources ({len(sources)}) · mode: {result.get('mode')} · model: {result.get('model')}"):
        for s in sources:
            st.markdown(f"**[{s['id']}]** {s['filename']} — {where(s)} · *{s['kind']}* · score {s['score']}")
            text_col = st
            if s.get("asset"):
                img_col, text_col = st.columns([1, 2])
                data = asset_bytes(s["asset"])
                if data:
                    img_col.image(data, use_container_width=True)
            excerpt = s["content"][:600] + ("…" if len(s["content"]) > 600 else "")
            text_col.text(excerpt)  # plain text: excerpts often contain markdown tables / pipes


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🖥️ System")
    h = health()
    if "backend" in h:
        st.error(f"Backend unreachable at {BACKEND}")
    else:
        w = h.get("rocm_worker", {})
        gpu = f"{w.get('name', '?')} ({w.get('arch', w.get('device', '?'))})" if w.get("ok") else w.get("error", "")
        st.markdown(f"{'🟢' if w.get('ok') else '🔴'} **ROCm worker** — {gpu}")
        lm = h.get("lemonade", {})
        lm_txt = lm.get("model", "") if lm.get("ok") else lm.get("error", "")
        if lm.get("ok") and not lm.get("model_available"):
            lm_txt += " ⚠️ not loaded/installed"
        st.markdown(f"{'🟢' if lm.get('ok') else '🔴'} **Lemonade** — {lm_txt}")
        q = h.get("qdrant", {})
        st.markdown(f"{'🟢' if q.get('ok') else '🔴'} **Qdrant** — {q.get('mode', q.get('error', ''))}")

    st.header("📤 Upload")
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader("PDF · Images · Video", type=FILE_TYPES, accept_multiple_files=True)
        if st.form_submit_button("Upload & index", use_container_width=True) and files:
            for f in files:
                if api("POST", "/documents", files={"file": (f.name, f.getvalue(), f.type)}, timeout=600):
                    st.toast(f"Queued {f.name}")

    st.header("📚 Documents")

    @st.fragment(run_every=3)
    def documents_panel():
        docs = api("GET", "/documents") or []
        if not docs:
            st.caption("No documents yet.")
        for d in docs:
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"{STATUS_ICON.get(d['status'], '•')} **{d['filename']}**")
            c1.caption(d.get("message", ""))
            if d["status"] == "processing":
                c1.progress(float(d.get("progress") or 0))
            if c2.button(":material/delete:", key=f"del-{d['doc_id']}", help="Delete"):
                api("DELETE", f"/documents/{d['doc_id']}")
                st.rerun()

    documents_panel()


# --------------------------------------------------------------------------- main
st.title("🍋 Local Multimodal AI")
st.caption("Streamlit → FastAPI + LangGraph → ROCm (PyTorch · OCR · Vision · Embeddings) + Lemonade (local LLM) "
           "→ Qdrant → AMD Radeon 8060S (gfx1151)")

ready = [d for d in (api("GET", "/documents") or []) if d["status"] == "ready"]
scope = st.multiselect(
    "Search in (empty = all documents)",
    options=[d["doc_id"] for d in ready],
    format_func=lambda i: next(d["filename"] for d in ready if d["doc_id"] == i),
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("result"):
            render_sources(m["result"])

if question := st.chat_input("Ask about your documents, tables, charts, images or videos…"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking locally on the Radeon GPU…"):
            result = api("POST", "/chat", json={"question": question, "history": history, "doc_ids": scope or None},
                         timeout=900)
        if result:
            st.markdown(result["answer"] or "_(empty answer)_")
            render_sources(result)
            st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})

if st.session_state.messages and st.sidebar.button("Clear chat", use_container_width=True):
    st.session_state.messages = []
    st.rerun()
