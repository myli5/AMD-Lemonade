"""Validate a generated run folder.

    python -m podcast_gen.validate output\\<run> [--asr-model Whisper-Small] [--asr-seconds 60]

Checks per language:
  files      episode, .srt and .md exist
  script     both hosts speak, no empty lines, text is in the right writing system,
             lines are actually translated (not copied from the source language)
  audio      duration, chapters == segments, language tag, loudness ~ -16 LUFS, true peak
  timing     subtitle cues == script lines, cues ordered and inside the episode,
             duration vs. the other languages (catches broken TTS pronunciation)
  asr        (if a Lemonade transcription model is downloaded) transcribe the opening
             and compare with the script: character error rate
Exit code 1 if anything FAILs.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .audio import ffmpeg_path
from .languages import get_language
from .lemonade import Lemonade, LemonadeError
from .script import Script

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
LUFS_TARGET, LUFS_TOL = -16.0, 1.5

# Writing systems expected per language: (description, test for one letter)
SCRIPTS = {
    "ja": ("kana/kanji", lambda c: "\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff"),
    "zh": ("Han", lambda c: "\u4e00" <= c <= "\u9fff"),
    "hi": ("Devanagari", lambda c: "\u0900" <= c <= "\u097f"),
}
LATIN = ("Latin", lambda c: c.isascii() or unicodedata.name(c, "").startswith("LATIN"))


@dataclass
class Report:
    lang: str
    checks: list[tuple[str, str, str]] = field(default_factory=list)  # (status, name, detail)

    def add(self, status: str, name: str, detail: str) -> None:
        self.checks.append((status, name, detail))

    @property
    def status(self) -> str:
        states = {s for s, _, _ in self.checks}
        return FAIL if FAIL in states else WARN if WARN in states else PASS


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def ffprobe(path: Path) -> dict:
    exe = str(Path(ffmpeg_path()).with_name("ffprobe" + Path(ffmpeg_path()).suffix))
    out = subprocess.run([exe, "-v", "error", "-print_format", "json", "-show_format", "-show_chapters",
                          str(path)], capture_output=True)
    return json.loads(out.stdout or b"{}")


def loudness(path: Path) -> tuple[float | None, float | None]:
    """Integrated loudness (LUFS) and true peak (dBTP) via FFmpeg's ebur128."""
    proc = subprocess.run([ffmpeg_path(), "-hide_banner", "-nostats", "-i", str(path),
                           "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True)
    err = proc.stderr.decode("utf-8", "replace")
    summary = err[err.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", summary)
    p = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summary)
    return (float(i.group(1)) if i else None,
            float(p.group(1)) if p and p.group(1) != "-inf" else None)


def parse_srt(path: Path) -> list[tuple[float, float, str]]:
    def secs(ts: str) -> float:
        h, m, rest = ts.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
    cues = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8").strip()):
        rows = block.splitlines()
        if len(rows) >= 3 and "-->" in rows[1]:
            a, b = (x.strip() for x in rows[1].split("-->"))
            cues.append((secs(a), secs(b), " ".join(rows[2:])))
    return cues


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in text if c.isalnum())


def cer(ref: str, hyp: str) -> float:
    """Character error rate (Levenshtein distance / reference length) on normalized text."""
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, hc in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(r)


def script_ratio(text: str, lang: str) -> tuple[str, float]:
    name, test = SCRIPTS.get(lang, LATIN)
    letters = [c for c in text if c.isalpha()]
    return name, (sum(map(test, letters)) / len(letters)) if letters else 0.0


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
def check_language(folder: Path, script: Script, source: Script | None) -> tuple[Report, float | None]:
    rep = Report(script.language)
    lang = get_language(script.language)
    episode = next((folder / f"podcast_{lang.code}.{ext}" for ext in ("mp3", "m4a", "wav")
                    if (folder / f"podcast_{lang.code}.{ext}").exists()), None)
    srt, md = folder / f"podcast_{lang.code}.srt", folder / f"script_{lang.code}.md"
    missing = [p.name for p in (episode, srt, md) if p is None or not p.exists()]
    if episode is None:
        missing[0] = f"podcast_{lang.code}.mp3/m4a/wav"
    rep.add(FAIL if missing else PASS, "files", f"missing: {', '.join(missing)}" if missing else "all present")

    # -- script ---------------------------------------------------------------------
    lines = script.lines
    speakers = {ln.speaker for ln in lines}
    empty = sum(1 for ln in lines if not ln.text.strip())
    rep.add(FAIL if empty or speakers != {"A", "B"} else PASS, "script",
            f"{len(script.segments)} segments, {len(lines)} lines, speakers {sorted(speakers)}"
            + (f", {empty} empty" if empty else ""))
    name, ratio = script_ratio(" ".join(ln.text for ln in lines) + script.title, lang.code)
    rep.add(PASS if ratio >= 0.9 else WARN if ratio >= 0.7 else FAIL, "writing system",
            f"{ratio:.0%} of letters are {name}")
    # Translate mode keeps line counts identical; a different count means native mode (nothing to compare).
    if source is not None and source.language != script.language and len(source.lines) == len(lines):
        same = sum(1 for s, t in zip(source.lines, lines)
                   if normalize(s.text) == normalize(t.text) and len(s.text) > 12)
        rep.add(FAIL if same > len(lines) * 0.2 else WARN if same else PASS, "translated",
                f"{same}/{len(lines)} lines left identical to {source.language}")

    if episode is None:
        return rep, None

    # -- audio ----------------------------------------------------------------------
    info = ffprobe(episode)
    duration = float(info.get("format", {}).get("duration", 0))
    tags = {k.lower(): v for k, v in info.get("format", {}).get("tags", {}).items()}
    chapters = info.get("chapters", [])
    rep.add(PASS if duration > 5 else FAIL, "duration", f"{int(duration // 60)}:{int(duration % 60):02}")
    if episode.suffix != ".wav":
        rep.add(PASS if len(chapters) == len(script.segments) else WARN, "chapters",
                f"{len(chapters)} chapters for {len(script.segments)} segments")
        tag = tags.get("language", "")
        rep.add(PASS if tag == lang.iso639_2 else WARN, "language tag", tag or "(none)")
    lufs, peak = loudness(episode)
    if lufs is None:
        rep.add(FAIL, "loudness", "could not measure")
    else:
        rep.add(PASS if abs(lufs - LUFS_TARGET) <= LUFS_TOL else WARN, "loudness",
                f"{lufs:.1f} LUFS (target {LUFS_TARGET:.0f} ±{LUFS_TOL})"
                + (f", peak {peak:.1f} dBFS" if peak is not None else ""))
        if peak is not None and peak > -0.5:
            rep.add(WARN, "clipping", f"peak {peak:.1f} dBFS is close to 0")

    # -- timing ---------------------------------------------------------------------
    if srt.exists():
        cues = parse_srt(srt)
        ordered = all(a < b for a, b, _ in cues) and all(cues[i][1] <= cues[i + 1][0] for i in range(len(cues) - 1))
        inside = not cues or cues[-1][1] <= duration + 0.5
        rep.add(PASS if len(cues) == len(lines) and ordered and inside else FAIL, "subtitles",
                f"{len(cues)} cues for {len(lines)} lines" + ("" if ordered else ", out of order")
                + ("" if inside else ", run past end of audio"))
    return rep, duration


def check_asr(llm: Lemonade, model: str, folder: Path, script: Script, rep: Report, seconds: float) -> None:
    lang = get_language(script.language)
    episode = next((p for p in folder.glob(f"podcast_{lang.code}.*") if p.suffix in (".mp3", ".m4a", ".wav")), None)
    srt = folder / f"podcast_{lang.code}.srt"
    if not episode or not srt.exists():
        return
    cues = [c for c in parse_srt(srt) if c[1] <= seconds] or parse_srt(srt)[:3]
    end = cues[-1][1] + 0.3
    reference = " ".join(re.sub(r"^[^:：]{1,40}[:：]\s*", "", text) for _, _, text in cues)
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.wav"
        subprocess.run([ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(episode),
                        "-t", f"{end:.2f}", "-ac", "1", "-ar", "16000", str(clip)], check=True)
        try:
            heard = llm.transcribe(clip.read_bytes(), "clip.wav", model, lang.code.split("-")[0])
        except LemonadeError as e:
            rep.add(WARN, "asr", f"transcription failed: {e}")
            return
    rate = cer(reference, heard)
    status = PASS if rate <= 0.25 else WARN if rate <= 0.5 else FAIL
    rep.add(status, "asr", f"CER {rate:.0%} over first {end:.0f}s | heard: {heard[:90]!r}")


# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    p = argparse.ArgumentParser(prog="podcast_gen.validate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="run folder containing script_<lang>.json")
    p.add_argument("--asr-model", help="Lemonade transcription model (default: first downloaded one)")
    p.add_argument("--asr-seconds", type=float, default=60, help="how much of each episode to transcribe")
    p.add_argument("--no-asr", action="store_true", help="skip the transcription check")
    p.add_argument("--base-url", help="Lemonade API base URL")
    args = p.parse_args(argv)

    folder = Path(args.folder)
    scripts = [Script.load(f) for f in sorted(folder.glob("script_*.json"))]
    if not scripts:
        print(f"No script_*.json files in {folder}")
        return 1
    # In translate mode the first language is written (and saved) first: use the oldest file as source.
    by_age = sorted(folder.glob("script_*.json"), key=lambda f: f.stat().st_mtime)
    source = Script.load(by_age[0])

    reports, durations = [], {}
    for s in scripts:
        rep, dur = check_language(folder, s, source)
        reports.append(rep)
        if dur:
            durations[s.language] = dur

    # Cross-language duration check: broken pronunciation makes one language far longer.
    if len(durations) >= 2:
        median = statistics.median(durations.values())
        for rep in reports:
            if rep.lang in durations:
                ratio = durations[rep.lang] / median
                status = PASS if 0.6 <= ratio <= 1.5 else WARN if 0.45 <= ratio <= 2.0 else FAIL
                rep.add(status, "length vs others", f"{ratio:.2f}× the median episode length")

    # Optional ASR round-trip.
    if not args.no_asr:
        try:
            llm = Lemonade(args.base_url)
            model = args.asr_model or llm.pick_model("transcription")
            print(f"ASR check with {model} (first {args.asr_seconds:.0f}s of each episode)...")
            for s, rep in zip(scripts, reports):
                check_asr(llm, model, folder, s, rep, args.asr_seconds)
        except LemonadeError as e:
            print(f"ASR check skipped: {e}\n  Enable it with: lemonade-server pull Whisper-Small")

    # Output
    print()
    for rep in reports:
        print(f"[{rep.status}] {rep.lang}")
        for status, name, detail in rep.checks:
            print(f"   {status:4}  {name:17} {detail}")
        print()
    (folder / "validation.json").write_text(json.dumps(
        [{"language": r.lang, "status": r.status,
          "checks": [{"status": s, "check": n, "detail": d} for s, n, d in r.checks]} for r in reports],
        ensure_ascii=False, indent=2), encoding="utf-8")
    overall = FAIL if any(r.status == FAIL for r in reports) else WARN if any(r.status == WARN for r in reports) else PASS
    print(f"Overall: {overall}  (report saved to {folder / 'validation.json'})")
    return 1 if overall == FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
