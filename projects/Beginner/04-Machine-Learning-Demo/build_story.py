"""Build the data + narration ("story") that explainer.py turns into a video.

Pipeline (all local, via Lemonade Server):
  1. Embed a small labelled sentence dataset + a query   (nomic-embed-text)
  2. Project 768-d embeddings to 2-D with PCA            (numpy SVD)
  3. Rank dataset sentences by cosine similarity to query
  4. Ask the local LLM to write narration for each beat  (Qwen3-4B)
  5. Voice each beat with text-to-speech                 (Kokoro)
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import numpy as np

import lemonade

ROOT = Path(__file__).parent
BUILD = ROOT / "build"
BEATS = ["intro", "scatter", "clusters", "query", "outro"]

DATASET: dict[str, list[tuple[str, str]]] = {
    "animals": [
        ("The cat curled up and slept in the warm sunlight.", "sleepy cat"),
        ("Wolves hunt together in packs across the snowy forest.", "wolf pack"),
        ("A hummingbird can hover in place while it drinks nectar.", "hummingbird"),
        ("The dog wagged its tail when its owner came home.", "happy dog"),
        ("Elephants remember watering holes for decades.", "elephant memory"),
        ("Dolphins communicate with clicks and whistles.", "dolphin clicks"),
    ],
    "space": [
        ("The telescope captured light from a galaxy billions of years old.", "ancient galaxy"),
        ("Astronauts trained for months before launching to the space station.", "astronauts"),
        ("Jupiter's great red spot is a storm larger than Earth.", "Jupiter storm"),
        ("A black hole bends light so strongly that nothing escapes.", "black hole"),
        ("The rover drilled into rocks on the surface of Mars.", "Mars rover"),
        ("Saturn's rings are made of ice and rock fragments.", "Saturn rings"),
    ],
    "cooking": [
        ("Knead the dough for ten minutes until it becomes elastic.", "knead dough"),
        ("Simmer the tomato sauce slowly with garlic and basil.", "tomato sauce"),
        ("Sear the steak in a hot cast iron pan.", "seared steak"),
        ("Whisk the eggs and sugar until pale and fluffy.", "whisk eggs"),
        ("Toast the spices before grinding them for the curry.", "toast spices"),
        ("Let the bread rise overnight in the fridge.", "bread rising"),
    ],
    "sports": [
        ("The striker curled the ball into the top corner of the net.", "football goal"),
        ("She sprinted the final lap and broke the national record.", "record sprint"),
        ("The point guard dribbled past two defenders and scored.", "basketball"),
        ("The tennis match went to a fifth-set tiebreak.", "tennis tiebreak"),
        ("The cyclist climbed the mountain stage in heavy rain.", "cycling climb"),
        ("The goalkeeper dove to save the penalty kick.", "penalty save"),
    ],
}

DEFAULT_QUERY = "A spacecraft is heading toward the outer planets."


# --------------------------------------------------------------------------- ML


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Return (projected, mean, components, explained_variance_ratio[:2])."""
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    comps = vt[:2]
    var = (s**2) / (s**2).sum()
    return (x - mean) @ comps.T, mean, comps, var[:2].tolist()


def compute(query: str) -> dict:
    points = [
        {"text": text, "short": short, "category": cat}
        for cat, items in DATASET.items()
        for text, short in items
    ]
    # nomic-embed-text expects a task prefix; "clustering:" keeps docs and query in one space.
    vecs = lemonade.embed([f"clustering: {p['text']}" for p in points] + [f"clustering: {query}"])
    emb = np.asarray(vecs, dtype=np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    docs, q = emb[:-1], emb[-1]

    proj, mean, comps, var = pca_2d(docs)
    q_proj = (q - mean) @ comps.T
    for p, xy in zip(points, proj):
        p["pc"] = [round(float(v), 5) for v in xy]

    sims = docs @ q
    top = np.argsort(-sims)[:3]
    return {
        "query": query,
        "models": {"embed": lemonade.EMBED_MODEL, "chat": lemonade.CHAT_MODEL, "tts": lemonade.TTS_MODEL},
        "dim": int(emb.shape[1]),
        "explained_variance": [round(v, 4) for v in var],
        "points": points,
        "query_pc": [round(float(v), 5) for v in q_proj],
        "neighbors": [{"index": int(i), "similarity": round(float(sims[i]), 4)} for i in top],
    }


# ------------------------------------------------------------------- narration


def fallback_narration(d: dict) -> dict[str, str]:
    n = [d["points"][x["index"]]["short"] for x in d["neighbors"]]
    kept = round(100 * sum(d["explained_variance"]))
    return {
        "intro": "How does a computer know two sentences mean similar things? It turns each one into a list of numbers called an embedding.",
        "scatter": f"Here are twenty-four sentences. Each one became a point in {d['dim']}-dimensional space, which we cannot draw directly.",
        "clusters": f"Principal component analysis squeezes those dimensions down to two, keeping about {kept} percent of the variation. Sentences on the same topic tend to land together, though squashing to two dimensions makes some overlap.",
        "query": f"Now we embed a new sentence. Its nearest neighbours by cosine similarity are {n[0]}, {n[1]}, and {n[2]}.",
        "outro": "That is semantic search in a nutshell: meaning becomes geometry, and similar ideas end up close together.",
    }


def _clean(text: str, limit_words: int = 45) -> str:
    text = re.sub(r"[*_#`]", "", str(text)).strip().strip('"').strip()
    words = text.split()
    if len(words) > limit_words:
        text = " ".join(words[:limit_words]).rstrip(",;:") + "."
    return text


def llm_narration(d: dict) -> dict[str, str]:
    cats = ", ".join(f"{c} ({len(v)})" for c, v in DATASET.items())
    neigh = "; ".join(
        f"\"{d['points'][x['index']]['text']}\" ({d['points'][x['index']]['category']}, cosine {x['similarity']:.2f})"
        for x in d["neighbors"]
    )
    facts = f"""Facts about the video:
- Dataset: 24 short sentences in four topics: {cats}.
- Each sentence is embedded by a local model ({lemonade.EMBED_MODEL}) into a {d['dim']}-dimensional vector.
- PCA projects the vectors to 2-D, keeping {100 * sum(d['explained_variance']):.0f}% of the variance.
- Query sentence: "{d['query']}"
- Top 3 nearest sentences by cosine similarity: {neigh}

Write one voice-over line per beat. Each line must EXPLAIN an idea; the viewer already sees the
slides, so never describe the visuals (no "dots appear", "a star shows", "lines connect").
- intro: pose the question of how a computer can tell that two sentences mean similar things.
- scatter: explain that an embedding model turns each sentence into a long list of numbers, a point in a space with hundreds of dimensions.
- clusters: explain that PCA squeezes those dimensions down to two so we can look, and that sentences on the same topic land near each other, though some topics may overlap because two dimensions lose information.
- query: say the query sentence is embedded the same way, and name what the closest sentence is about.
- outro: a one-sentence takeaway: semantic search finds meaning rather than matching keywords.

Return ONLY a JSON object with keys {", ".join(BEATS)}. Each value is one or two spoken sentences, at most 30 words, plain English, no markdown, no emojis. /no_think"""
    raw = lemonade.chat(
        [
            {"role": "system", "content": "You write narration for a short, friendly machine-learning explainer video. You reply with JSON only."},
            {"role": "user", "content": facts},
        ]
    )
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in LLM reply: {raw[:200]!r}")
    data = json.loads(m.group(0))
    return {k: _clean(data[k]) for k in BEATS if isinstance(data.get(k), str) and data[k].strip()}


def _wav_header(raw: bytes) -> tuple[int, int, int, int, int]:
    """(format_tag, channels, rate, bits, data_offset). Kokoro writes 32-bit float WAVs
    (format 3) with streaming sizes, which the stdlib `wave` module cannot read."""
    i = raw.find(b"fmt ")
    tag, channels, rate = struct.unpack("<HHI", raw[i + 8 : i + 16])
    bits = struct.unpack("<H", raw[i + 22 : i + 24])[0]
    return tag, channels, rate, bits, raw.find(b"data") + 8


def wav_duration(path: Path) -> float:
    """Duration from the header params + actual file size (robust to streaming headers)."""
    raw = path.read_bytes()
    _, channels, rate, bits, start = _wav_header(raw)
    return (len(raw) - start) / (rate * channels * bits / 8)


def read_wav(path: Path) -> tuple[int, np.ndarray]:
    """Return (sample_rate, mono float samples in [-1, 1])."""
    raw = path.read_bytes()
    tag, channels, rate, bits, start = _wav_header(raw)
    body = raw[start : start + (len(raw) - start) // (bits // 8) * (bits // 8)]
    if tag == 3:
        x = np.frombuffer(body, dtype=np.float32 if bits == 32 else np.float64).astype(np.float64)
    else:
        x = np.frombuffer(body, dtype={16: np.int16, 32: np.int32}[bits]) / float(2 ** (bits - 1))
    return rate, x.reshape(-1, channels).mean(axis=1)


# ------------------------------------------------------------------------ main


def build(query: str = DEFAULT_QUERY, use_llm: bool = True, use_tts: bool = True, log=print) -> Path:
    BUILD.mkdir(exist_ok=True)

    log("1/3  Embedding sentences + PCA ...")
    story = compute(query)

    narration = fallback_narration(story)
    story["narration_source"] = "fallback"
    if use_llm:
        log(f"2/3  Asking {lemonade.CHAT_MODEL} to write the narration ...")
        try:
            written = llm_narration(story)
            narration.update(written)
            story["narration_source"] = f"llm ({len(written)}/{len(BEATS)} beats)"
        except Exception as e:  # keep the demo running if the LLM misbehaves
            log(f"     LLM narration failed ({e}); using built-in narration.")
    else:
        log("2/3  Skipping LLM, using built-in narration.")

    log("3/3  Voicing narration ..." if use_tts else "3/3  Skipping TTS (silent video, timed captions).")
    story["beats"] = {}
    for key in BEATS:
        text = narration[key]
        beat = {"text": text, "audio": None, "duration": max(2.5, len(text.split()) / 2.6)}
        if use_tts:
            wav = lemonade.speak(text, BUILD / "audio" / f"{key}.wav")
            beat["audio"] = str(wav.resolve())
            beat["duration"] = round(wav_duration(wav), 3)
        story["beats"][key] = beat
        log(f"     [{key:8}] {text}")

    out = BUILD / "story.json"
    out.write_text(json.dumps(story, indent=2), encoding="utf-8")
    log(f"Story written to {out}")
    return out


if __name__ == "__main__":
    build()
