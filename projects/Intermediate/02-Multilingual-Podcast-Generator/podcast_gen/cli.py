"""Command-line entry point: topic -> scripts -> voices -> mastered multilingual episodes."""
from __future__ import annotations

import argparse
import html
import re
import sys
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from .audio import VoiceRenderer, ffmpeg_path, master, run_ffmpeg, write_srt
from .languages import ALL_VOICES, LANGUAGES, get_language
from .lemonade import Lemonade, LemonadeError
from .script import Script, ScriptWriter

MAX_SOURCE_CHARS = 6000


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# Source material
# --------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def load_source(ref: str) -> str:
    if re.match(r"https?://", ref):
        req = urllib.request.Request(ref, headers={"User-Agent": "podcast-gen/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode(r.headers.get_content_charset() or "utf-8", "replace")
        parser = _TextExtractor()
        parser.feed(body)
        text = html.unescape(" ".join(parser.parts))
    else:
        text = Path(ref).read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_SOURCE_CHARS:
        log(f"Source truncated from {len(text)} to {MAX_SOURCE_CHARS} characters.")
        text = text[:MAX_SOURCE_CHARS]
    return text


def make_music_bed(path: Path, seconds: float = 32.0) -> Path:
    """Synthesise a soft, loopable ambient pad with FFmpeg (no external assets needed)."""
    chord_a = "0.06*sin(2*PI*220*t)+0.05*sin(2*PI*277.18*t)+0.05*sin(2*PI*329.63*t)+0.03*sin(2*PI*415.3*t)"
    chord_b = "0.06*sin(2*PI*185*t)+0.05*sin(2*PI*220*t)+0.05*sin(2*PI*277.18*t)+0.03*sin(2*PI*369.99*t)"
    # Alternate two chords every 4 s; commas must be escaped inside a filtergraph.
    expr = f"if(lt(mod(t,8),4),{chord_a},{chord_b})".replace(",", "\\,")
    run_ffmpeg([
        "-f", "lavfi", "-i", f"aevalsrc={expr}:s=44100:d={seconds}",
        "-af", "tremolo=f=0.25:d=0.4,lowpass=f=1800,aecho=0.8:0.7:120|240:0.3|0.2,"
               "afade=t=in:d=0.5,volume=2",
        "-ac", "2", "-c:a", "pcm_s16le", str(path),
    ])
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def slugify(text: str) -> str:
    slug = re.sub(r"[^\w]+", "-", text.lower(), flags=re.UNICODE).strip("-")
    return slug[:60] or "episode"


def parse_voice_overrides(items: list[str]) -> dict[str, tuple[str, str]]:
    out = {}
    for item in items or []:
        try:
            code, pair = item.split(":", 1)
            a, b = (v.strip() for v in pair.split(","))
        except ValueError:
            raise SystemExit(f"--voices expects LANG:VOICE_A,VOICE_B (got {item!r})")
        out[get_language(code).code] = (a, b)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="podcast-gen",
        description="Generate a two-host podcast in several languages with Lemonade (LLM + Kokoro TTS) "
                    "and FFmpeg.",
    )
    p.add_argument("topic", nargs="?", help="what the episode is about")
    p.add_argument("-l", "--languages", default="en",
                   help=f"comma-separated language codes ({', '.join(LANGUAGES)}); default: en")
    p.add_argument("-m", "--minutes", type=float, default=3, help="target length per episode (default 3)")
    p.add_argument("--mode", choices=["translate", "native"], default="translate",
                   help="translate: write once in the first language and localize it (same content "
                        "everywhere); native: write each language from scratch")
    p.add_argument("--source", help="text file or URL to base the episode on")
    p.add_argument("--hosts", default="Alex,Sam", help="names of host A and host B (default Alex,Sam)")
    p.add_argument("--show", default="Lemonade Radio", help="show name used as artist/album metadata")
    p.add_argument("--voices", action="append", metavar="LANG:A,B",
                   help="override voices, e.g. --voices es:ef_dora,em_santa (repeatable)")
    p.add_argument("--music", help="background music file, or 'builtin' for a synthesized ambient bed")
    p.add_argument("--music-volume", type=float, default=0.18)
    p.add_argument("-f", "--format", choices=["mp3", "m4a", "wav"], default="mp3")
    p.add_argument("-o", "--out", default="output", help="output folder (default ./output)")
    p.add_argument("--from-script", nargs="+", metavar="JSON",
                   help="skip writing: render existing script_<lang>.json files (e.g. after editing)")
    p.add_argument("--script-only", action="store_true", help="write scripts but don't render audio")
    p.add_argument("--base-url", help="Lemonade API base URL (default: auto-detect localhost:13305/8000)")
    p.add_argument("--llm-model", help="Lemonade chat model id (default: first downloaded chat model)")
    p.add_argument("--tts-model", help="Lemonade TTS model id (default: first downloaded tts model)")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--list-languages", action="store_true", help="show supported languages and exit")
    p.add_argument("--list-voices", action="store_true", help="show all Kokoro voices and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    args = build_parser().parse_args(argv)

    if args.list_languages:
        for lang in LANGUAGES.values():
            log(f"{lang.code:6} {lang.name:22} voices: {lang.voices[0]}, {lang.voices[1]}")
        return 0
    if args.list_voices:
        for code, voices in ALL_VOICES.items():
            log(f"{code:6} {', '.join(voices)}")
        return 0
    if not args.topic and not args.from_script:
        build_parser().error("give a TOPIC, or --from-script to render existing scripts")

    try:
        return run(args)
    except (LemonadeError, RuntimeError, ValueError, OSError) as e:
        log(f"\nError: {e}")
        return 1
    except KeyboardInterrupt:
        log("\nInterrupted.")
        return 130


def run(args: argparse.Namespace) -> int:
    started = time.time()
    if not args.script_only:
        ffmpeg_path()  # fail fast
    llm = Lemonade(args.base_url)
    log(f"Lemonade: {llm.base_url}")
    overrides = parse_voice_overrides(args.voices)
    names = [n.strip() for n in args.hosts.split(",")]
    if len(names) != 2 or not all(names):
        raise ValueError("--hosts needs exactly two names, e.g. --hosts Alex,Sam")
    hosts = {"A": names[0], "B": names[1]}

    # 1) Scripts ---------------------------------------------------------------
    scripts: list[Script] = []
    if args.from_script:
        scripts = [Script.load(Path(p)) for p in args.from_script]
        folder = Path(args.from_script[0]).resolve().parent
    else:
        languages = [get_language(c) for c in args.languages.split(",") if c.strip()]
        if not languages:
            raise ValueError("No languages given")
        source = load_source(args.source) if args.source else ""
        model = args.llm_model or llm.pick_model("chat")
        log(f"LLM model: {model}")
        writer = ScriptWriter(llm, model, args.temperature, log)
        folder = Path(args.out) / f"{time.strftime('%Y%m%d-%H%M%S')}-{slugify(args.topic)}"

        log(f"\n== Writing scripts ({args.mode}) ==")
        first = writer.write(args.topic, languages[0], hosts, args.minutes, source)
        scripts.append(first)
        first.save(folder)
        for lang in languages[1:]:
            if args.mode == "translate":
                s = writer.translate(first, languages[0], lang)
            else:
                s = writer.write(args.topic, lang, hosts, args.minutes, source)
            s.save(folder)
            scripts.append(s)
        log(f"Scripts saved in {folder}")

    if args.script_only:
        log("\nEdit the script_<lang>.json files, then render with:\n"
            f"  python -m podcast_gen --from-script {folder / 'script_*.json'}")
        return 0

    # 2) Voices + 3) mastering -------------------------------------------------------
    tts_model = args.tts_model or llm.pick_model("tts")
    log(f"TTS model: {tts_model}")
    renderer = VoiceRenderer(llm, tts_model, folder / ".cache" / "tts", log)
    music = None
    if args.music == "builtin":
        music = make_music_bed(folder / ".cache" / "music_bed.wav")
    elif args.music:
        music = Path(args.music)
        if not music.exists():
            raise ValueError(f"Music file not found: {music}")

    results = []
    for script in scripts:
        lang = get_language(script.language)
        voices = overrides.get(lang.code, lang.voices)
        log(f"\n== [{lang.code}] {script.title} — voices {voices[0]} / {voices[1]} ==")
        voice_wav = folder / ".cache" / f"voice_{lang.code}.wav"
        timeline = renderer.render(script, lang, voices, voice_wav)
        out = folder / f"podcast_{lang.code}.{args.format}"
        log(f"  [{lang.code}] mixing & mastering with FFmpeg")
        offset = master(voice_wav, out, timeline=timeline, title=script.title, artist=args.show,
                        lang=lang, music=music, music_volume=args.music_volume)
        write_srt(out.with_suffix(".srt"), timeline, offset)
        results.append((lang.code, out, timeline.duration + offset))

    log("\n== Done ==")
    for code, out, dur in results:
        log(f"  {code:6} {int(dur // 60)}:{int(dur % 60):02}  {out}")
    log(f"Finished in {int(time.time() - started)}s. Scripts, transcripts (.md) and subtitles (.srt) "
        f"are in {folder}")
    return 0
