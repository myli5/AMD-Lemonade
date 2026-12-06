"""Podcast script generation and translation with a Lemonade-hosted LLM."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .languages import Language
from .lemonade import Lemonade

WORDS_PER_MINUTE = 150


@dataclass
class Line:
    speaker: str  # "A" or "B"
    text: str


@dataclass
class Segment:
    title: str
    lines: list[Line] = field(default_factory=list)


@dataclass
class Script:
    title: str
    language: str
    hosts: dict[str, str]
    segments: list[Segment]
    topic: str = ""

    @property
    def lines(self) -> list[Line]:
        return [ln for seg in self.segments for ln in seg.lines]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Script":
        return cls(
            title=d["title"],
            language=d["language"],
            hosts=d["hosts"],
            topic=d.get("topic", ""),
            segments=[Segment(s["title"], [Line(**ln) for ln in s["lines"]]) for s in d["segments"]],
        )

    def save(self, folder: Path) -> tuple[Path, Path]:
        folder.mkdir(parents=True, exist_ok=True)
        jpath = folder / f"script_{self.language}.json"
        jpath.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        md = [f"# {self.title}", ""]
        for seg in self.segments:
            md += [f"## {seg.title}", ""]
            md += [f"**{self.hosts[ln.speaker]}:** {ln.text}  " for ln in seg.lines]
            md.append("")
        mpath = folder / f"script_{self.language}.md"
        mpath.write_text("\n".join(md), encoding="utf-8")
        return jpath, mpath

    @classmethod
    def load(cls, path: Path) -> "Script":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# Parsing helpers (kept pure so they can be unit-tested without a server)
# --------------------------------------------------------------------------
_CUES = r"(?:laugh|music|pause|sigh|chuckl|intro|outro|sound|sfx|smil|applause)"
_STAGE = re.compile(rf"[\(\[][^\(\)\[\]]{{0,40}}?{_CUES}[^\(\)\[\]]{{0,40}}[\)\]]"
                    rf"|\*\s*{_CUES}\w*[^*\n]{{0,25}}\*", re.I)
_QUOTES = "\"'“”‘’«»「」『』"


def clean_text(text: str) -> str:
    text = _STAGE.sub("", text)
    text = re.sub(r"[*_#`~]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Drop wrapping quotes the model likes to add.
    while len(text) > 1 and text[0] in _QUOTES and text[-1] in _QUOTES:
        text = text[1:-1].strip()
    return text


def parse_dialogue(raw: str, hosts: dict[str, str]) -> list[Line]:
    """Parse 'A: text' / 'Name: text' lines; unprefixed lines continue the previous turn."""
    aliases = {"A": "A", "B": "B", "HOST A": "A", "HOST B": "B",
               "HOST 1": "A", "HOST 2": "B", "SPEAKER 1": "A", "SPEAKER 2": "B"}
    for key, name in hosts.items():
        aliases[name.upper()] = key
    names = "|".join(sorted((re.escape(a) for a in aliases), key=len, reverse=True))
    pattern = re.compile(rf"^[\s>*\-\d.)]*\**\s*({names})\s*\**\s*[:：]\s*\**\s*(.*)$", re.I)

    lines: list[Line] = []
    for row in raw.splitlines():
        row = row.strip()
        if not row or row.startswith("```"):
            continue
        m = pattern.match(row)
        if m:
            text = clean_text(m.group(2))
            if text:
                lines.append(Line(aliases[m.group(1).upper()], text))
        elif lines and not row.startswith("#"):
            extra = clean_text(row)
            if extra:
                lines[-1].text = f"{lines[-1].text} {extra}"
    return lines


def parse_numbered(raw: str, count: int) -> list[str] | None:
    """Parse '[n] text' / 'n. text' lines; None unless exactly 1..count are present."""
    found: dict[int, str] = {}
    for row in raw.splitlines():
        m = re.match(r"^\s*\[?(\d+)\]?[.):：]?\s+(.+)$", row.strip())
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= count and idx not in found:
                found[idx] = clean_text(m.group(2))
    if len(found) != count or not all(found.values()):
        return None
    return [found[i] for i in range(1, count + 1)]


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
class ScriptWriter:
    def __init__(self, llm: Lemonade, model: str, temperature: float = 0.8,
                 log: Callable[[str], None] = print):
        self.llm = llm
        self.model = model
        self.temperature = temperature
        self.log = log

    def _ask(self, system: str, user: str, max_tokens: int = 2048, temperature: float | None = None) -> str:
        return self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            model=self.model,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens,
        )

    @staticmethod
    def _system(lang: Language) -> str:
        return (f"You are an award-winning podcast scriptwriter. You write lively, natural, "
                f"accurate two-host conversations entirely in {lang.name}. {lang.writing_hint}").strip()

    # -- outline ------------------------------------------------------------
    def outline(self, topic: str, lang: Language, n_segments: int, source: str = "") -> tuple[str, list[str]]:
        src = f"\n\nBase the episode on this source material:\n<<<\n{source}\n>>>" if source else ""
        raw = self._ask(
            self._system(lang),
            f"Plan a podcast episode about: {topic}{src}\n\n"
            f"Write in {lang.name}. Reply in exactly this format and nothing else:\n"
            f"TITLE: <catchy episode title>\n"
            + "\n".join(f"{i}. <segment {i} title>" for i in range(1, n_segments + 1))
            + f"\n\nSegment 1 is the welcome/introduction and segment {n_segments} is the wrap-up.",
            max_tokens=600,
        )
        title_m = re.search(r"^\s*\**\s*(?:TITLE|Title|título|titre|titolo|タイトル|标题|शीर्षक)\s*\**\s*[:：]\s*(.+)$",
                            raw, re.M)
        title = clean_text(title_m.group(1)) if title_m else topic
        segs = parse_numbered(raw, n_segments)
        if not segs:
            found = re.findall(r"^\s*\d+[.)]\s+(.+)$", raw, re.M)
            segs = [clean_text(s) for s in found][:n_segments]
        if len(segs) < 2:
            segs = ["Introduction"] + [f"Part {i}" for i in range(1, n_segments - 1)] + ["Wrap-up"]
        return title, segs

    # -- one segment of dialogue ----------------------------------------------
    def segment(self, *, topic: str, title: str, outline: list[str], index: int, lang: Language,
                hosts: dict[str, str], words: int, previous: list[Line], source: str = "") -> list[Line]:
        a, b = hosts["A"], hosts["B"]
        plan = "\n".join(f"{'>>' if i == index else '  '} {i + 1}. {s}" for i, s in enumerate(outline))
        if index == 0:
            role = (f"This is the OPENING segment: {a} welcomes listeners to the show, introduces "
                    f"{b} and the episode topic, then they start the discussion.")
        elif index == len(outline) - 1:
            role = ("This is the FINAL segment: wrap up with key takeaways, thank the listeners "
                    "and sign off. Do not introduce new topics.")
        else:
            role = "This is a MIDDLE segment: no greetings or sign-offs, continue the conversation naturally."
        recap = ""
        if previous:
            recap = "\n\nThe conversation so far ended with:\n" + "\n".join(
                f"{hosts[ln.speaker]}: {ln.text}" for ln in previous[-4:])
        src = f"\n\nSource material (use its facts):\n<<<\n{source}\n>>>" if source else ""
        # Small models ignore word counts but follow line counts; ~18 words per spoken turn.
        n_lines = max(4, round(words / 18))
        prompt = (
            f"Episode: \"{title}\" — topic: {topic}\n"
            f"Outline (current segment marked >>):\n{plan}\n\n"
            f"Write segment {index + 1}: \"{outline[index]}\". {role}{recap}{src}\n\n"
            f"Hosts: {a} (curious, energetic) and {b} (knowledgeable, warm). "
            f"Write exactly {n_lines} lines (about {words} words in total) in {lang.name}, "
            f"as spoken dialogue with short, natural turns, "
            f"concrete examples and occasional humor. No stage directions, sound effects or markdown.\n"
            f"Format EVERY line exactly as `A: <what {a} says>` or `B: <what {b} says>`. "
            f"Output only the dialogue lines."
        )
        max_tokens = min(4096, int(words * 3) + 300)
        for attempt in range(3):
            lines = parse_dialogue(self._ask(self._system(lang), prompt, max_tokens), hosts)
            if len(lines) >= 2:
                limit = int(n_lines * 1.5)
                if len(lines) > limit:  # overshoot: trim, but keep the sign-off of the final segment
                    final = index == len(outline) - 1
                    lines = lines[:limit - 2] + lines[-2:] if final else lines[:limit]
                return lines
            self.log(f"    segment {index + 1}: unusable reply, retrying ({attempt + 1}/3)")
        raise RuntimeError(f"The LLM did not produce parsable dialogue for segment {index + 1}.")

    # -- whole script -------------------------------------------------------------
    def write(self, topic: str, lang: Language, hosts: dict[str, str], minutes: float,
              source: str = "") -> Script:
        n_segments = max(3, min(8, round(minutes / 1.5) + 1))
        total_words = int(minutes * WORDS_PER_MINUTE)
        per_segment = max(60, total_words // n_segments)
        self.log(f"  [{lang.code}] planning {n_segments} segments (~{total_words} words)")
        title, outline = self.outline(topic, lang, n_segments, source)
        self.log(f"  [{lang.code}] title: {title}")
        segments: list[Segment] = []
        previous: list[Line] = []
        for i, seg_title in enumerate(outline):
            self.log(f"  [{lang.code}] writing segment {i + 1}/{len(outline)}: {seg_title}")
            lines = self.segment(topic=topic, title=title, outline=outline, index=i, lang=lang,
                                 hosts=hosts, words=per_segment, previous=previous, source=source)
            segments.append(Segment(seg_title, lines))
            previous = lines
        return Script(title=title, language=lang.code, hosts=dict(hosts), segments=segments, topic=topic)

    # -- translation --------------------------------------------------------------
    def _translate_batch(self, texts: list[str], src: Language, dst: Language) -> list[str]:
        numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
        system = (f"You are a professional translator and podcast localizer. Translate from {src.name} "
                  f"into natural, conversational spoken {dst.name}. {dst.writing_hint}").strip()
        prompt = (f"Translate each numbered line into {dst.name}. Keep people's names unchanged, keep the "
                  f"meaning and tone, and make it sound natural when read aloud.\n"
                  f"Return exactly {len(texts)} lines in the same `[n] translation` format, nothing else.\n\n"
                  f"{numbered}")
        out = parse_numbered(self._ask(system, prompt, min(4096, 400 + 120 * len(texts)), 0.3), len(texts))
        if out:
            return out
        # Fallback: one line at a time.
        result = []
        for t in texts:
            single = self._ask(system, f"Translate into {dst.name}. Output only the translation.\n\n{t}",
                               600, 0.3)
            result.append(clean_text(single.splitlines()[0] if single else t) or t)
        return result

    def translate(self, script: Script, src: Language, dst: Language, batch: int = 8) -> Script:
        headings = [script.title] + [s.title for s in script.segments]
        self.log(f"  [{dst.code}] translating titles")
        translated_headings = self._translate_batch(headings, src, dst)
        segments = []
        for si, seg in enumerate(script.segments):
            self.log(f"  [{dst.code}] translating segment {si + 1}/{len(script.segments)}")
            texts = [ln.text for ln in seg.lines]
            out: list[str] = []
            for i in range(0, len(texts), batch):
                out += self._translate_batch(texts[i:i + batch], src, dst)
            segments.append(Segment(translated_headings[si + 1],
                                    [Line(ln.speaker, t) for ln, t in zip(seg.lines, out)]))
        return Script(title=translated_headings[0], language=dst.code, hosts=dict(script.hosts),
                      segments=segments, topic=script.topic)
