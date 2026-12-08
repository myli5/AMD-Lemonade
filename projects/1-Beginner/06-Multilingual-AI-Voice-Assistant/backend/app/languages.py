"""Supported languages and lightweight text language detection.

Spoken input gets its language from Whisper. Typed input is detected here:
first by Unicode script, then by `langdetect` if it is installed, then by a
small stop-word vote for Latin-script languages.
"""

from __future__ import annotations

import re
import unicodedata

# The intersection of what Whisper recognises and XTTS-v2 can speak.
LANGUAGES: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "pl": "Polish",
    "tr": "Turkish",
    "ru": "Russian",
    "nl": "Dutch",
    "cs": "Czech",
    "ar": "Arabic",
    "zh": "Chinese",
    "ja": "Japanese",
    "hu": "Hungarian",
    "ko": "Korean",
    "hi": "Hindi",
}

_XTTS_CODES = {"zh": "zh-cn"}

_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "is", "are", "what", "how", "you", "and", "of", "to", "can", "do", "a", "in", "my"},
    "es": {"el", "la", "los", "las", "es", "qué", "que", "cómo", "como", "y", "de", "por", "para", "un", "una", "puedes", "hola"},
    "fr": {"le", "la", "les", "est", "et", "de", "des", "un", "une", "que", "quoi", "comment", "vous", "tu", "bonjour", "je", "pour"},
    "de": {"der", "die", "das", "ist", "und", "wie", "was", "ich", "du", "nicht", "ein", "eine", "mit", "hallo", "kannst"},
    "it": {"il", "lo", "la", "gli", "è", "e", "che", "come", "cosa", "di", "un", "una", "per", "ciao", "puoi", "sono"},
    "pt": {"o", "os", "as", "é", "e", "que", "como", "de", "um", "uma", "para", "você", "olá", "não", "pode"},
    "nl": {"de", "het", "een", "is", "en", "wat", "hoe", "ik", "je", "niet", "van", "kun", "hallo"},
    "pl": {"jest", "nie", "się", "jak", "co", "to", "i", "w", "na", "czy", "dzień", "możesz"},
    "tr": {"bir", "ve", "bu", "ne", "nasıl", "mi", "mı", "için", "merhaba", "ben", "sen", "var"},
    "cs": {"je", "jak", "co", "to", "a", "v", "na", "se", "není", "ahoj", "můžeš"},
    "hu": {"a", "az", "és", "hogy", "mi", "hogyan", "nem", "egy", "van", "szia"},
}


def to_xtts_language(code: str | None) -> str:
    code = normalize(code) or "en"
    return _XTTS_CODES.get(code, code)


def normalize(code: str | None) -> str | None:
    """Map things like 'zh-cn', 'pt-BR', 'EN' to our two-letter codes; None if unsupported."""
    if not code:
        return None
    base = code.strip().lower().replace("_", "-").split("-")[0]
    return base if base in LANGUAGES else None


def language_name(code: str | None) -> str:
    return LANGUAGES.get(normalize(code) or "en", "English")


def _script_language(text: str) -> str | None:
    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "HIRAGANA" in name or "KATAKANA" in name:
            key = "ja"
        elif "HANGUL" in name:
            key = "ko"
        elif "CJK" in name:
            key = "zh"
        elif "ARABIC" in name:
            key = "ar"
        elif "DEVANAGARI" in name:
            key = "hi"
        elif "CYRILLIC" in name:
            key = "ru"
        else:
            key = "latin"
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return None
    # Japanese text mixes kanji (CJK) with kana: any kana means Japanese.
    if counts.get("ja"):
        return "ja"
    best = max(counts, key=counts.get)
    return None if best == "latin" else best


def detect_language(text: str, default: str = "en") -> str:
    if not text or not text.strip():
        return default

    script = _script_language(text)
    if script:
        return script

    words = re.findall(r"[\wÀ-ÿ'’]+", text.lower())
    scores = {lang: sum(w in stop for w in words) for lang, stop in _STOPWORDS.items()}
    # accented characters are strong hints
    hints = {"es": "ñ¿¡", "fr": "çœàèùâêîôû", "de": "ßäöü", "pt": "ãõ", "pl": "łńśźżąę", "tr": "ğışİ", "cs": "řůěš", "hu": "őű"}
    for lang, chars in hints.items():
        if any(c in text.lower() for c in chars):
            scores[lang] += 2
    ranked = sorted(scores.values(), reverse=True)
    best = max(scores, key=scores.get)
    # A clear stop-word winner beats langdetect, which is unreliable on short questions.
    if ranked[0] >= 2 and ranked[0] > ranked[1]:
        return best

    try:  # optional, better on longer Latin-script text
        from langdetect import DetectorFactory, detect  # noqa: PLC0415

        DetectorFactory.seed = 0
        found = normalize(detect(text))
        if found:
            return found
    except Exception:
        pass

    return best if scores[best] > 0 else default
