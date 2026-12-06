"""Streamlit UI:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from rag import lemonade
from rag.assistant import Assistant
from rag.config import settings
from rag.store import PDFStore

st.set_page_config(page_title="Technical PDF Assistant", page_icon="📄", layout="wide")


@st.cache_resource
def get_assistant() -> Assistant:
    return Assistant(PDFStore())


bot = get_assistant()
store = bot.store

with st.sidebar:
    st.header("Lemonade")
    try:
        models = lemonade.list_models()
        st.success(f"Connected: {settings.base_url}")
        if settings.chat_model not in models:
            st.warning(f"Chat model `{settings.chat_model}` not loaded/pulled. Available: {', '.join(models) or 'none'}")
    except Exception as e:
        st.error(f"Lemonade unreachable at {settings.base_url}\n\n{e}")
    st.caption(f"Chat: `{settings.chat_model}`  \nEmbed: `{store.embedder.name}`  \nRerank: `{settings.rerank_model or 'off'}`")

    st.header("Documents")
    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Index uploaded PDFs", type="primary"):
        with tempfile.TemporaryDirectory() as tmp, st.status("Indexing...") as status:
            for up in uploads:
                path = Path(tmp) / up.name
                path.write_bytes(up.getbuffer())
                store.ingest(path, log=status.write)
            status.update(label="Indexing complete", state="complete")

    srcs = store.sources()
    selected = st.multiselect("Search only in", sorted(srcs), help="Empty = all documents")
    for name, n in sorted(srcs.items()):
        c1, c2 = st.columns([4, 1])
        c1.caption(f"{name} ({n} chunks)")
        if c2.button("✕", key=f"del-{name}"):
            store.delete_source(name)
            st.rerun()
    top_k = st.slider("Excerpts per answer", 2, 15, settings.top_k)

    st.header("Language")
    LANGS = ["Auto (match question)", "English", "Spanish", "French", "German", "Portuguese", "Italian",
             "Vietnamese", "Chinese (Simplified)", "Japanese", "Korean", "Hindi", "Arabic", "Russian", "Other..."]
    choice = st.selectbox("Answer language", LANGS)
    if choice == "Other...":
        answer_lang = st.text_input("Language name", placeholder="e.g. Thai")
    else:
        answer_lang = "" if choice.startswith("Auto") else choice
    st.caption(f"PDFs are searched in {settings.doc_language}; questions in other languages are translated first.")
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("📄 Technical PDF Assistant")
st.caption("Local RAG: Lemonade Server + ChromaDB. Answers cite the excerpts they came from.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(hits):
    with st.expander(f"Sources ({len(hits)})"):
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            sec = f" · {m['section']}" if m.get("section") else ""
            st.markdown(f"**[{i}] {m['source']} — p.{m['page']}{sec}** · score {h['score']:.3f}")
            st.text(h["text"][:1500])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("hits"):
            show_sources(msg["hits"])

if question := st.chat_input("Ask about your documents..."):
    st.chat_message("user").markdown(question)
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    with st.chat_message("assistant"):
        try:
            tokens, hits = bot.answer(
                question, history=history, sources=selected or None, k=top_k, language=answer_lang
            )
            reply = st.write_stream(tokens)
            if hits:
                show_sources(hits)
        except Exception as e:
            reply, hits = f"⚠️ {e}", []
            st.error(reply)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": reply, "hits": hits},
    ]
