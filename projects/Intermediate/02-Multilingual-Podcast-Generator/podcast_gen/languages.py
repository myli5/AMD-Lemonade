"""Languages supported by Lemonade's Kokoro TTS, with default voices per host."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    name: str                     # name used in LLM prompts
    voices: tuple[str, str]       # (host A, host B)
    iso639_2: str                 # for audio metadata
    speeds: tuple[float, float] = (1.0, 1.0)
    writing_hint: str = ""        # extra instruction for the LLM


LANGUAGES: dict[str, Language] = {
    lang.code: lang
    for lang in [
        Language("en", "English", ("af_heart", "am_michael"), "eng"),
        Language("en-gb", "British English", ("bf_emma", "bm_george"), "eng",
                 writing_hint="Use British spelling and idioms."),
        Language("es", "Spanish", ("ef_dora", "em_alex"), "spa"),
        # Kokoro ships only one French voice; vary the pace so the hosts sound distinct.
        Language("fr", "French", ("ff_siwis", "ff_siwis"), "fra", speeds=(1.0, 0.9)),
        Language("hi", "Hindi", ("hf_alpha", "hm_omega"), "hin",
                 writing_hint="Write in Devanagari script."),
        Language("it", "Italian", ("if_sara", "im_nicola"), "ita"),
        Language("ja", "Japanese", ("jf_alpha", "jm_kumo"), "jpn",
                 writing_hint="Write natural spoken Japanese using kanji and kana (no romaji)."),
        Language("pt", "Brazilian Portuguese", ("pf_dora", "pm_alex"), "por"),
        Language("zh", "Mandarin Chinese", ("zf_xiaobei", "zm_yunjian"), "zho",
                 writing_hint="Write in Simplified Chinese characters (no pinyin)."),
    ]
}

# Every Kokoro v1 voice, grouped by language code (for --list-voices).
ALL_VOICES: dict[str, list[str]] = {
    "en": ["af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore", "af_nicole",
           "af_nova", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric",
           "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa"],
    "en-gb": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable",
              "bm_george", "bm_lewis"],
    "es": ["ef_dora", "em_alex", "em_santa"],
    "fr": ["ff_siwis"],
    "hi": ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"],
    "it": ["if_sara", "im_nicola"],
    "ja": ["jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo"],
    "pt": ["pf_dora", "pm_alex", "pm_santa"],
    "zh": ["zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi",
           "zm_yunxia", "zm_yunyang"],
}


def get_language(code: str) -> Language:
    key = code.strip().lower()
    if key not in LANGUAGES:
        raise ValueError(f"Unsupported language '{code}'. Choose from: {', '.join(LANGUAGES)}")
    return LANGUAGES[key]
