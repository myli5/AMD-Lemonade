"""Record a narrated demo video of the podcast generator, start to finish.

    python demo\\make_demo.py [--topic "..."] [--languages en,es,it] [--minutes 1]

What it does (all for real, nothing is mocked):
  1. starts Lemonade Server if it isn't running, then runs `lemonade status`
  2. lists the supported languages
  3. generates a multilingual episode with background music
  4. validates the run
  5. plays the opening of every language version (waveform + live subtitles)
Every command's output is captured with timestamps, rendered as terminal frames with FFmpeg,
narrated by Lemonade's Kokoro voice, and assembled into demo\\demo.mp4.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
import wave
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from podcast_gen.audio import ffmpeg_path, to_pcm16  # noqa: E402
from podcast_gen.languages import get_language  # noqa: E402
from podcast_gen.lemonade import Lemonade, LemonadeError  # noqa: E402
from podcast_gen.validate import parse_srt  # noqa: E402

W, H = 1280, 720
FONTS = {"mono": "consola.ttf", "mono_b": "consolab.ttf", "ui": "segoeui.ttf", "ui_b": "segoeuib.ttf"}
NARRATOR = "af_heart"
MAX_LINES = 21          # terminal rows visible
MAX_COLS = 112
ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30",
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
LANG_NAMES = {"en": "English", "en-gb": "British English", "es": "Spanish", "fr": "French", "hi": "Hindi",
              "it": "Italian", "ja": "Japanese", "pt": "Portuguese", "zh": "Chinese"}


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# Recording real commands
# --------------------------------------------------------------------------
@dataclass
class Row:
    t: float          # seconds since the recording started
    text: str
    prompt: bool = False


def tidy(line: str) -> str:
    line = line.rstrip().replace(str(ROOT) + os.sep, "").replace(str(ROOT), ".")
    line = line.replace(str(Path.home()), "~")
    return line if len(line) <= MAX_COLS else line[:MAX_COLS - 1] + "…"


def record(cmd: list[str], shown: str, rows: list[Row], t0: float) -> tuple[int, list[str]]:
    """Run cmd, appending its prompt and output lines (with timestamps) to rows."""
    rows.append(Row(time.time() - t0, f"PS ln-multi-Pocast-Gen> {shown}", True))
    log(f"$ {shown}")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    lines = []
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace").rstrip()
        log(f"  {line}")
        lines.append(line)
        rows.append(Row(time.time() - t0, tidy(line)))
    return proc.wait(), lines


def server_binary() -> str | None:
    for name in ("LemonadeServer", "lemonade-server"):
        if shutil.which(name):
            return shutil.which(name)
    default = Path(os.environ.get("LOCALAPPDATA", "")) / "lemonade_server" / "bin" / "LemonadeServer.exe"
    return str(default) if default.exists() else None


def lemonade_cli() -> str:
    exe = shutil.which("lemonade") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "lemonade_server" / "bin" / "lemonade.exe")
    return exe


def ensure_server(rows: list[Row], t0: float) -> bool:
    """Start Lemonade Server if needed. Returns True if this script started it."""
    try:
        Lemonade()
        return False
    except LemonadeError:
        pass
    exe = server_binary()
    if not exe:
        raise SystemExit("Lemonade Server isn't running and LemonadeServer.exe wasn't found.")
    rows.append(Row(time.time() - t0, "PS ln-multi-Pocast-Gen> Start-Process LemonadeServer.exe", True))
    log("Starting Lemonade Server...")
    subprocess.Popen([exe], cwd=Path(exe).parent, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    started = time.time()
    while time.time() - started < 180:
        try:
            Lemonade()
            rows.append(Row(time.time() - t0, f"Lemonade Server is up after {time.time() - started:.0f}s"))
            return True
        except LemonadeError:
            time.sleep(2)
    raise SystemExit("Lemonade Server did not come up within 3 minutes.")


# --------------------------------------------------------------------------
# FFmpeg rendering
# --------------------------------------------------------------------------
class Studio:
    def __init__(self, work: Path, llm: Lemonade, tts_model: str):
        self.work = work
        self.llm = llm
        self.tts_model = tts_model
        self.n = 0
        self.scenes: list[Path] = []
        for f in FONTS.values():
            shutil.copy(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / f, work / f)

    def ff(self, args: list[str]) -> None:
        proc = subprocess.run([ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", *args],
                              cwd=self.work, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace")[-2000:])

    def txt(self, name: str, text: str) -> str:
        # newline="\n": drawtext treats the \r of Windows line endings as an extra line break.
        (self.work / name).write_text(text if text.strip() else " ", encoding="utf-8", newline="\n")
        return name

    @staticmethod
    def dt(textfile: str, x: str, y: str, size: int, color: str, font: str = "mono", extra: str = "") -> str:
        return (f"drawtext=fontfile={FONTS[font]}:textfile={textfile}:x={x}:y={y}:fontsize={size}"
                f":fontcolor={color}:expansion=none:line_spacing=7{extra}")

    def frame(self, name: str, filters: list[str], bg: str = "0x0c0c0c") -> str:
        self.ff(["-f", "lavfi", "-i", f"color=c={bg}:s={W}x{H}", "-frames:v", "1",
                 "-vf", ",".join(filters), name])
        return name

    def caption(self, sid: str, text: str) -> list[str]:
        return ["drawbox=x=0:y=652:w=iw:h=68:color=0x1d2b45:t=fill",
                self.dt(self.txt(f"{sid}_cap.txt", text), "(w-text_w)/2", "668", 28, "white", "ui_b")]

    def narrate(self, sid: str, text: str) -> tuple[str, float]:
        raw = self.work / f"{sid}_narr_raw.wav"
        raw.write_bytes(self.llm.speech(text, voice=NARRATOR, model=self.tts_model))
        out = self.work / f"{sid}_narr.wav"
        to_pcm16(raw, out)
        with wave.open(str(out)) as w:
            return out.name, w.getnframes() / w.getframerate()

    def _slideshow(self, sid: str, frames: list[tuple[float, str]], narr: str, dur: float) -> None:
        lst = []
        for i, (t, png) in enumerate(frames):
            nxt = frames[i + 1][0] if i + 1 < len(frames) else dur
            lst += [f"file '{png}'", f"duration {max(0.04, nxt - t):.3f}"]
        lst.append(f"file '{frames[-1][1]}'")
        self.txt(f"{sid}.ffconcat", "\n".join(lst) + "\n")
        out = f"scene_{sid}.mp4"
        self.ff(["-f", "concat", "-safe", "0", "-i", f"{sid}.ffconcat", "-i", narr,
                 "-filter_complex",
                 f"[0:v]fps=30,scale={W}:{H},format=yuv420p[v];"
                 f"[1:a]adelay=400|400,loudnorm=I=-16:TP=-1.5,aresample=48000,"
                 f"aformat=channel_layouts=stereo,apad[a]",
                 "-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}", *ENC, out])
        self.scenes.append(self.work / out)

    # -- scene types ----------------------------------------------------------
    def card(self, title: str, subtitle: str, footer: str, narration: str) -> None:
        self.n += 1
        sid = f"s{self.n:02}"
        narr, nd = self.narrate(sid, narration)
        png = self.frame(f"{sid}.png", [
            "drawbox=x=0:y=0:w=iw:h=6:color=0xf5c542:t=fill",
            self.dt(self.txt(f"{sid}_t.txt", title), "(w-text_w)/2", "250", 60, "white", "ui_b"),
            self.dt(self.txt(f"{sid}_s.txt", subtitle), "(w-text_w)/2", "345", 30, "0xf5c542", "ui"),
            self.dt(self.txt(f"{sid}_f.txt", footer), "(w-text_w)/2", "430", 22, "0x9fb3c8", "ui"),
        ], bg="0x0f172a")
        self._slideshow(sid, [(0.0, png)], narr, nd + 1.4)

    def terminal(self, caption: str, rows: list[Row], narration: str, progressive: bool = True,
                 min_dur: float = 0.0) -> None:
        """Replay recorded rows as terminal frames, paced across the narration."""
        self.n += 1
        sid = f"s{self.n:02}"
        narr, nd = self.narrate(sid, narration)
        dur = max(nd + 1.6, min_dur)
        t_first, t_last = rows[0].t, rows[-1].t
        span = max(t_last - t_first, 1e-6)
        times = []
        for i, r in enumerate(rows):
            if progressive and t_last - t_first > 1.0:
                times.append(0.3 + (r.t - t_first) / span * (dur - 2.0))
            else:  # quick commands: prompt first, output right after
                times.append(0.3 if i == 0 else 1.0 + 0.03 * i)
        # one frame per distinct quarter-second
        steps: list[tuple[float, int]] = []
        for i, t in enumerate(times):
            q = round(t * 4) / 4
            if steps and steps[-1][0] == q:
                steps[-1] = (q, i + 1)
            else:
                steps.append((q, i + 1))
        frames = [(0.0, self._term_png(sid, 0, caption, []))]
        for k, (t, count) in enumerate(steps, 1):
            frames.append((max(t, frames[-1][0] + 0.05), self._term_png(sid, k, caption, rows[:count])))
        self._slideshow(sid, frames, narr, dur)

    def _term_png(self, sid: str, k: int, caption: str, rows: list[Row]) -> str:
        # One drawtext per row at a fixed y, so blank rows and prompts keep an even line pitch.
        layers = ["drawbox=x=0:y=0:w=iw:h=42:color=0x1f1f1f:t=fill",
                  self.dt(self.txt(f"{sid}_hdr.txt", "Windows PowerShell"), "20", "11", 18, "0xcccccc", "ui")]
        for i, r in enumerate(rows[-MAX_LINES:]):
            if not r.text.strip():
                continue
            name = self.txt(f"{sid}_{k:03}_{i:02}.txt", r.text)
            layers.append(self.dt(name, "24", str(60 + i * 27), 19, "0xf9f1a5" if r.prompt else "0xcccccc",
                                  "mono_b" if r.prompt else "mono"))
        return self.frame(f"{sid}_{k:03}.png", layers + self.caption(sid, caption))

    def playback(self, caption: str, lang_name: str, episode: Path, srt: Path, narration: str,
                 start: float = 2.0, length: float = 16.0) -> None:
        """Narrated intro, then a clip of the episode with waveform and live subtitles."""
        self.n += 1
        sid = f"s{self.n:02}"
        narr, nd = self.narrate(sid, narration)
        delay = nd + 0.6
        dur = delay + length + 0.6
        ms = int(delay * 1000)
        cue_filters = []
        for i, (a, b, text) in enumerate(parse_srt(srt)):
            if b <= start or a >= start + length:
                continue
            s = delay + max(a - start, 0)
            e = delay + min(b - start, length)
            wrapped = textwrap.fill(text, 62)
            cue_filters.append(self.dt(self.txt(f"{sid}_cue{i}.txt", wrapped), "(w-text_w)/2", "490", 26,
                                       "white", "ui", f":enable='between(t,{s:.2f},{e:.2f})'"))
        bg = self.frame(f"{sid}_bg.png", [
            "drawbox=x=0:y=0:w=iw:h=6:color=0xf5c542:t=fill",
            self.dt(self.txt(f"{sid}_now.txt", "NOW PLAYING"), "92", "40", 18, "0xf5c542", "ui_b"),
            self.dt(self.txt(f"{sid}_lang.txt", lang_name), "90", "64", 44, "white", "ui_b"),
            self.dt(self.txt(f"{sid}_file.txt", str(episode.relative_to(ROOT))), "92", "135", 20,
                    "0x9fb3c8", "mono"),
            "drawbox=x=90:y=215:w=1100:h=230:color=0x16233b:t=fill",
            *self.caption(sid, caption),
        ], bg="0x0f172a")
        graph = (
            f"[0:v]fps=30,format=rgba[bg];"
            f"[2:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms},apad,asplit=2[pa][pw];"
            f"[pw]volume=2.5,showwaves=s=1100x230:mode=cline:rate=30:colors=0x4fc3f7:draw=full"
            f":scale=sqrt,format=rgba[wv];"
            f"[bg][wv]overlay=90:215,{','.join(cue_filters) or 'null'},format=yuv420p[v];"
            f"[1:a]loudnorm=I=-16:TP=-1.5,aresample=48000,aformat=channel_layouts=stereo,apad[n];"
            f"[n][pa]amix=inputs=2:duration=longest:normalize=0[a]"
        )
        out = f"scene_{sid}.mp4"
        self.ff(["-loop", "1", "-framerate", "30", "-i", bg, "-i", narr,
                 "-ss", f"{start}", "-t", f"{length}", "-i", str(episode),
                 "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}", *ENC, out])
        self.scenes.append(self.work / out)

    def assemble(self, out: Path) -> None:
        self.txt("scenes.ffconcat", "".join(f"file '{p.name}'\n" for p in self.scenes))
        self.ff(["-f", "concat", "-safe", "0", "-i", "scenes.ffconcat", "-c", "copy",
                 "-movflags", "+faststart", str(out)])


# --------------------------------------------------------------------------
def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", default="How volcanoes work")
    ap.add_argument("--languages", default="en,es,it")
    ap.add_argument("--minutes", default="1")
    ap.add_argument("--out", default=str(ROOT / "demo" / "demo.mp4"))
    args = ap.parse_args()
    langs = [get_language(c).code for c in args.languages.split(",")]
    py = sys.executable
    work = ROOT / "demo" / "build"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    run_dir = ROOT / "demo" / "run"

    # ---- 1. record everything for real -------------------------------------------------
    log("== Recording ==")
    t0 = time.time()
    server_rows: list[Row] = []
    started = ensure_server(server_rows, t0)
    record([lemonade_cli(), "status"], "lemonade status", server_rows, t0)

    lang_rows: list[Row] = []
    record([py, "-m", "podcast_gen", "--list-languages"], "python -m podcast_gen --list-languages", lang_rows, t0)

    gen_rows: list[Row] = []
    gen_cmd = ["-m", "podcast_gen", args.topic, "-l", ",".join(langs), "-m", args.minutes,
               "--music", "builtin", "-o", str(run_dir.relative_to(ROOT))]
    shown = (f'python -m podcast_gen "{args.topic}" -l {",".join(langs)} -m {args.minutes} '
             f"--music builtin -o {run_dir.relative_to(ROOT)}")
    g0 = time.time()
    code, gen_out = record([py, *gen_cmd], shown, gen_rows, t0)
    gen_secs = time.time() - g0
    if code:
        raise SystemExit("Generation failed; see output above.")
    folder = next((Path(m.group(1)) for ln in gen_out if (m := re.match(r"Scripts saved in (.+)$", ln))), None)
    if folder is None:
        raise SystemExit("Could not find the run folder in the generator output.")
    folder = (ROOT / folder) if not folder.is_absolute() else folder

    val_rows: list[Row] = []
    _, val_out = record([py, "-m", "podcast_gen.validate", str(folder.relative_to(ROOT)), "--no-asr"],
                        f"python -m podcast_gen.validate {folder.relative_to(ROOT)} --no-asr", val_rows, t0)
    statuses = {lang: st for st, lang in re.findall(r"^\[(PASS|WARN|FAIL)\] (\S+)", "\n".join(val_out), re.M)}

    md_rows: list[Row] = [Row(0, f"PS ln-multi-Pocast-Gen> Get-Content {folder.relative_to(ROOT)}\\script_en.md", True)]
    md_lines = (folder / f"script_{langs[0]}.md").read_text(encoding="utf-8").splitlines()
    for ln in md_lines[:MAX_LINES - 2]:
        for part in textwrap.wrap(ln, MAX_COLS) or [""]:
            md_rows.append(Row(0, part))
    md_rows = md_rows[:MAX_LINES]

    # ---- 2. build the video -----------------------------------------------------------
    log("\n== Rendering video ==")
    llm = Lemonade()
    studio = Studio(work, llm, llm.pick_model("tts"))
    names = [LANG_NAMES.get(c, c) for c in langs]
    lang_list = ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else names[0]

    log("  title"); studio.card(
        "Multilingual Podcast Generator", "Lemonade Server  ·  Kokoro TTS  ·  FFmpeg",
        "Runs 100% locally  ·  9 languages  ·  two hosts  ·  music, chapters, subtitles",
        "This is the multilingual podcast generator. It turns a topic into a finished two host podcast, "
        "in several languages, running entirely on this PC with Lemonade Server and FFmpeg. "
        "Let's go from start to finish.")

    log("  server"); studio.terminal(
        "Step 1 · Start Lemonade Server", server_rows,
        ("Step one. Start Lemonade Server. It wasn't running, so the demo launched it and waited until it "
         "answered. " if started else
         "Step one. Start Lemonade Server, from the Start menu or with Lemonade Server dot exe. "
         "Here it's already running, so we just check its status. ")
        + "It hosts the Kokoro text to speech model, and loads the local chat model, Bonsai eight B, "
          "on the GPU whenever it's needed. No cloud services are involved.")

    log("  languages"); studio.terminal(
        "Step 2 · Check the supported languages", lang_rows,
        "Step two. List the supported languages. There are nine, and each one has its own pair of "
        "voices, one for each host.", progressive=False)

    log("  generate"); studio.terminal(
        "Step 3 · Generate the podcast", gen_rows,
        f"Step three. Generate the episode. We give it a topic, {args.topic.lower()}, three languages, "
        f"{lang_list}, a target length, and the built in music bed. The local model plans an outline, "
        f"writes the conversation segment by segment, then translates it. Kokoro voices every line, and "
        f"FFmpeg mixes in the music, levels the loudness, and adds chapters. On this machine the whole run "
        f"took about {max(1, round(gen_secs / 60))} minutes. Here it's sped up.", min_dur=30)

    log("  transcript"); studio.terminal(
        "Every run saves a transcript, an editable script and subtitles", md_rows,
        "Every run also saves a readable transcript, an editable script you can fix and re-render, "
        "and subtitles for each language.", progressive=False)

    passed = [LANG_NAMES.get(c, c) for c, st in statuses.items() if st == "PASS"]
    other = {LANG_NAMES.get(c, c): st for c, st in statuses.items() if st != "PASS"}
    verdict = ("Every language passes every check." if not other else
               f"{', '.join(passed) or 'No language'} passed; "
               + ", ".join(f"{n} got {st}" for n, st in other.items()) + ".")
    log("  validate"); studio.terminal(
        "Step 4 · Validate the output", val_rows,
        "Step four. Validate the run. The validator checks the files, the scripts and translations, "
        "chapters, loudness, subtitle timing, and whether any language is suspiciously long. "
        f"{verdict} An optional Whisper listening check is skipped here.", progressive=False)

    for i, code_ in enumerate(langs):
        ep = next(folder.glob(f"podcast_{code_}.mp3"))
        intro = ("Step five. Listen. Here's the opening of the English episode." if i == 0 and code_ == "en"
                 else f"{'Step five. Listen. ' if i == 0 else ''}And now the same moment in {LANG_NAMES.get(code_, code_)}.")
        log(f"  play {code_}"); studio.playback(
            "Step 5 · Listen", LANG_NAMES.get(code_, code_), ep, ep.with_suffix(".srt"), intro)

    log("  outro"); studio.card(
        "From topic to finished podcast", "python -m podcast_gen \"your topic\" -l en,es,it",
        "Scripts · MP3 with chapters · subtitles · validation report",
        "That's it. From a single topic to a finished, validated podcast in three languages, "
        "all generated locally. The commands are in the read me. Thanks for watching.")

    out = Path(args.out)
    studio.assemble(out)
    probe = subprocess.run([str(Path(ffmpeg_path()).with_name("ffprobe.exe")), "-v", "error", "-show_entries",
                            "format=duration", "-of", "csv=p=0", str(out)], capture_output=True, text=True)
    secs = float(probe.stdout.strip() or 0)
    log(f"\nDemo video: {out}  ({int(secs // 60)}:{int(secs % 60):02})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
