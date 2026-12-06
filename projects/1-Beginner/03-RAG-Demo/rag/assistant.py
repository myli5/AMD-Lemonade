"""Retrieval-augmented answering over technical PDFs."""
import re
from typing import Iterator

from . import lemonade
from .config import settings
from .store import PDFStore

SYSTEM = """You are a precise technical documentation assistant.
Answer ONLY from the numbered context excerpts taken from the user's PDFs.
Rules:
- Cite every factual claim with the excerpt number in brackets, e.g. [2] or [1][3].
- Preserve exact values: units, register names, pin numbers, part numbers, commands, code.
- Use code blocks for commands, code, and configuration; use tables for parameter lists when helpful.
- If the excerpts do not contain the answer, say so plainly and state what is missing. Do not guess.
- Be concise; lead with the direct answer, then supporting detail."""


def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        pages = f"p.{m['page']}" + (f"-{m['page_end']}" if m.get("page_end", m["page"]) != m["page"] else "")
        section = f" | {m['section']}" if m.get("section") else ""
        blocks.append(f"[{i}] {m['source']} {pages}{section}\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


_EN_WORDS = set(
    "the a an is are was be of to in on for and or with what how which why when where who does do can "
    "i my it this that from by at as max maximum use set get".split()
)


def _looks_foreign(text: str, doc_language: str) -> bool:
    """Cheap check whether the question is in a language other than the (English) documents."""
    if doc_language.lower() != "english":
        return True
    letters = [c for c in text if c.isalpha()]
    if letters and sum(not c.isascii() for c in letters) / len(letters) > 0.05:
        return True  # accented / non-Latin script
    words = re.findall(r"[a-z]+", text.lower())
    # A sentence of 4+ words with no common English word is probably another Latin-script language
    return len(words) >= 4 and not any(w in _EN_WORDS for w in words)


def condense_question(history: list[dict], question: str, answer_language: str = "") -> str:
    """Turn the question into a standalone search query in the documents' language.

    Needed for follow-ups ("what about that register?") and for cross-language use, because the
    embedding model only matches well when query and documents share a language."""
    doc_lang = settings.doc_language
    translate = _looks_foreign(question, doc_lang) or (
        answer_language and answer_language.lower() != doc_lang.lower()
    )
    if not history and not translate:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:]) or "(none)"
    prompt = [
        {"role": "system", "content": (
            f"Rewrite the user's last question as a standalone search query in {doc_lang} for technical "
            f"documentation written in {doc_lang}. Translate it if needed. Keep identifiers, part numbers, "
            "register names and commands unchanged. Output only the query.")},
        {"role": "user", "content": f"Conversation:\n{convo}\n\nLast question: {question}"},
    ]
    try:
        q = "".join(lemonade.chat_stream(prompt, temperature=0)).strip()
        return q.split("\n")[0][:300] or question
    except Exception:
        return question


class Assistant:
    def __init__(self, store: PDFStore | None = None):
        self.store = store or PDFStore()

    def answer(
        self,
        question: str,
        history: list[dict] | None = None,
        sources: list[str] | None = None,
        k: int | None = None,
        language: str | None = None,
    ) -> tuple[Iterator[str], list[dict]]:
        """language: answer language, e.g. "Spanish". Empty/None = same language as the question."""
        history = history or []
        language = (language if language is not None else settings.answer_language).strip()
        if language.lower() in ("auto", ""):
            language = ""
        query = condense_question(history, question, language)
        hits = self.store.search(query, k=k, sources=sources)
        if not hits:
            return iter(["No indexed documents matched. Ingest some PDFs first."]), []
        lang_rule = (
            f"Write the entire answer in {language}"
            if language
            else "Write the answer in the same language as the question"
        )
        lang_rule += (
            ", translating from the excerpts as needed. Keep code, commands, register names, part numbers, "
            "units and the [n] citations exactly as in the excerpts."
        )
        messages = [{"role": "system", "content": f"{SYSTEM}\n- {lang_rule}"}]
        messages += history[-6:]
        messages.append(
            {"role": "user", "content": f"Context excerpts:\n\n{format_context(hits)}\n\nQuestion: {question}\n\n"
             "Answer from the excerpts and put the excerpt number in brackets after each fact, e.g. \"30 MHz [1]\". "
             f"{lang_rule}"}
        )
        return lemonade.chat_stream(messages), hits
