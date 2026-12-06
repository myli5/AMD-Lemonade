"""Render all lessons and assemble the narrated Module 1 course video.

Usage:
    python build.py                    # 1080p30, all lessons
    python build.py -q l               # fast 480p preview
    python build.py -q k --fps 60      # 4K60
    python build.py --lessons 3 4      # only some lessons (full video rebuilt from what exists)
    python build.py --stitch-only      # skip rendering, just reassemble
    python build.py --lang es fr       # the course in Spanish and French → output/ES, output/FR
    python build.py --demo             # end-to-end demo in English, Spanish, French
    python build.py --demo es fr       # only some demo languages
    python build.py --short            # ~3-minute module overview → Module1_Full_Course_Short.mp4
    python build.py --short --lang es  # Spanish overview → output/ES/Module1_Full_Course_Short_ES.mp4

Output (in ./output):
    Module1_LessonNN_<slug>.mp4 / .srt    one file per lesson
    Module1_Full_Course.mp4                all lessons, chapters + soft subtitles
    Module1_Full_Course.srt                combined subtitles
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import os  # noqa: E402
import unicodedata  # noqa: E402

from common import CUE_DIR, LESSONS, SUB_DIR, MODULE_NO, tr  # noqa: E402

OUT = ROOT / "output"
QUALITY_DIR = {"l": "480p", "m": "720p", "h": "1080p", "p": "1440p", "k": "2160p"}
COURSE_LANGS = {"en": "eng", "es": "spa", "fr": "fre"}


def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def suffix(lang: str) -> str:
    return "" if lang == "en" else f"_{lang.upper()}"


def media_root(lang: str) -> Path:
    """Each course language renders into its own media dir (no clashing partial files)."""
    return ROOT / "media" if lang == "en" else ROOT / "media" / lang


def scene_name(n: int) -> str:
    return f"Lesson{n:02d}"


def scene_video(stem: str, scene: str, q: str, fps: int, lang: str = "en") -> Path:
    return media_root(lang) / "videos" / stem / f"{QUALITY_DIR[q]}{fps}" / f"{scene}.mp4"


def video_path(n: int, q: str, fps: int, lang: str = "en") -> Path:
    return scene_video(f"lesson{n:02d}", scene_name(n), q, fps, lang)


def render_scene(stem: str, scene: str, q: str, fps: int, lang: str = "en",
                 attempts: int = 2) -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "manim", "render", f"-q{q}", "--fps", str(fps)]
    if lang != "en":
        cmd += ["--media_dir", str(media_root(lang))]
    cmd += [f"{stem}.py", scene]
    env = {**os.environ, "COURSE_LANG": lang}
    for _ in range(attempts):  # retry once: parallel renders can race on Manim's text cache
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=env)
        ok = proc.returncode == 0 and scene_video(stem, scene, q, fps, lang).exists()
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-25:])
        missing = [l for l in proc.stderr.splitlines() if l.startswith("[i18n] missing")]
        if missing:
            tail = "\n".join(missing) + "\n" + tail
            print(f"  ! {scene} ({lang}): {len(missing)} untranslated strings")
        if ok:
            break
    return ok, tail


def render(n: int, q: str, fps: int, lang: str = "en") -> tuple[int, bool, str]:
    ok, tail = render_scene(f"lesson{n:02d}", scene_name(n), q, fps, lang)
    return n, ok, tail


def duration(p: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def parse_srt(text: str):
    blocks = []
    for blk in re.split(r"\n\s*\n", text.strip()):
        lines = blk.strip().splitlines()
        if len(lines) >= 3:
            a, b = [x.strip() for x in lines[1].split("-->")]
            blocks.append((to_sec(a), to_sec(b), "\n".join(lines[2:])))
    return blocks


def to_sec(t: str) -> float:
    h, m, rest = t.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def fmt(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def stream_durations(p: Path) -> dict[str, float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout
    d = {}
    for line in out.split():
        kind, _, val = line.partition(",")
        if val and val != "N/A":
            d[kind] = float(val)
    return d


def check_av(p: Path, tol: float = 0.5):
    d = stream_durations(p)
    if "audio" not in d or abs(d["audio"] - d["video"]) > tol:
        raise RuntimeError(f"{p.name}: audio {d.get('audio')} s vs video {d.get('video')} s")
    return d["video"]


def mux(src: Path, scene: str, dst: Path, srt: Path | None = None, lang: str = "eng"):
    """Mix a scene's narration from its cue sheet and mux it with the rendered video
    (optionally embedding an SRT as a soft subtitle track)."""
    from pydub import AudioSegment

    cues = json.loads((CUE_DIR / f"{scene}.json").read_text(encoding="utf-8"))["cues"]
    vdur = stream_durations(src)["video"]
    track = AudioSegment.silent(duration=int(round(vdur * 1000)), frame_rate=48000).set_channels(2)
    for start, path in cues:
        clip = AudioSegment.from_file(path).set_frame_rate(48000).set_channels(2)
        track = track.overlay(clip, position=int(round(start * 1000)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    wav = dst.parent / f"_{scene}.wav"
    track.export(wav, format="wav")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-i", str(wav)]
    if srt:
        cmd += ["-i", str(srt)]
    cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    if srt:
        cmd += ["-map", "2:s", "-c:s", "mov_text", f"-metadata:s:s:0", f"language={lang}"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-metadata:s:a:0", f"language={lang}", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    wav.unlink()
    check_av(dst)


def finalize(n: int, q: str, fps: int, dst: Path, lang: str = "en"):
    """Mix lesson n's narration from its cue sheet and mux it with the rendered video."""
    mux(video_path(n, q, fps, lang), scene_name(n) + suffix(lang), dst,
        lang=COURSE_LANGS[lang])


DEMO_LANGS = {"en": ("EN", "eng", "English"), "es": ("ES", "spa", "Spanish"),
              "fr": ("FR", "fre", "French")}


def build_demo(langs: list[str], q: str, fps: int, jobs: int, stitch_only: bool):
    """Render the end-to-end demo (demo.py) in each language → output/demo/."""
    dst_dir = OUT / "demo"
    dst_dir.mkdir(parents=True, exist_ok=True)
    scenes = {l: f"Demo{DEMO_LANGS[l][0]}" for l in langs}
    if not stitch_only:
        print(f"Rendering demo {langs} at {QUALITY_DIR[q]}{fps} ...")
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            res = dict(zip(langs, ex.map(lambda l: render_scene("demo", scenes[l], q, fps), langs)))
        for l, (ok, tail) in res.items():
            print(f"  {'OK  ' if ok else 'FAIL'} demo {l}")
            if not ok:
                print(tail)
    for l in langs:
        scene = scenes[l]
        src = scene_video("demo", scene, q, fps)
        if not src.exists():
            print(f"  ! demo {l} not rendered, skipped")
            continue
        base = dst_dir / f"AMD_Lemonade_Server_E2E_Demo_{DEMO_LANGS[l][0]}"
        srt = SUB_DIR / f"{scene}.srt"
        shutil.copy2(srt, base.with_suffix(".srt"))
        mux(src, scene, base.with_suffix(".mp4"), srt, DEMO_LANGS[l][1])
        m, s = divmod(int(duration(base.with_suffix(".mp4"))), 60)
        print(f"  {DEMO_LANGS[l][2]:8s} {base.with_suffix('.mp4')}  ({m}m{s:02d}s)")


def build_short(q: str, fps: int, stitch_only: bool, lang: str = "en"):
    """Render the standalone ~3-minute module overview (summary.py), not built from lessons."""
    scene = "Module1Short"
    if not stitch_only:
        print(f"Rendering short overview [{lang}] at {QUALITY_DIR[q]}{fps} ...")
        ok, tail = render_scene("summary", scene, q, fps, lang)
        print(f"  {'OK  ' if ok else 'FAIL'} short overview [{lang}]")
        if not ok:
            print(tail)
            return
    src = scene_video("summary", scene, q, fps, lang)
    out = OUT if lang == "en" else OUT / lang.upper()
    base = out / f"Module{MODULE_NO}_Full_Course_Short{suffix(lang)}"
    srt = SUB_DIR / f"{scene}{suffix(lang)}.srt"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(srt, base.with_suffix(".srt"))
    mux(src, scene + suffix(lang), base.with_suffix(".mp4"), srt, COURSE_LANGS[lang])
    m, s = divmod(int(duration(base.with_suffix(".mp4"))), 60)
    print(f"Short overview: {base.with_suffix('.mp4')}  ({m}m{s:02d}s)")


def stitch(q: str, fps: int, lang: str = "en"):
    out = OUT if lang == "en" else OUT / lang.upper()
    out.mkdir(parents=True, exist_ok=True)
    parts, subs, chapters, offset = [], [], [], 0.0
    for n, title in enumerate(LESSONS, 1):
        src = video_path(n, q, fps, lang)
        if not src.exists():
            print(f"  ! lesson {n} ({lang}) not rendered at {QUALITY_DIR[q]}{fps}, skipped")
            continue
        title_l = tr(title, lang)
        base = out / f"Module{MODULE_NO}_Lesson{n:02d}_{slug(title_l)}"
        finalize(n, q, fps, base.with_suffix(".mp4"), lang)
        src = base.with_suffix(".mp4")
        srt = SUB_DIR / f"{scene_name(n)}{suffix(lang)}.srt"
        if srt.exists():
            shutil.copy2(srt, base.with_suffix(".srt"))
            for a, b, txt in parse_srt(srt.read_text(encoding="utf-8")):
                subs.append((a + offset, b + offset, txt))
        d = duration(src)
        chapters.append((offset, offset + d, f"{tr('Lesson', lang)} {n}: {title_l}"))
        parts.append(src)
        offset += d
    if not parts:
        print("Nothing to stitch.")
        return

    lst = out / "_concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    meta = out / "_chapters.txt"
    with open(meta, "w", encoding="utf-8") as f:
        f.write(f";FFMETADATA1\ntitle="
                f"{tr(f'Module {MODULE_NO}: Introduction to AMD Lemonade Server', lang)}\n")
        for a, b, t in chapters:
            f.write(f"\n[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\nEND={int(b * 1000)}\n"
                    f"title={t}\n")
    full_srt = out / f"Module{MODULE_NO}_Full_Course{suffix(lang)}.srt"
    with open(full_srt, "w", encoding="utf-8") as f:
        for i, (a, b, t) in enumerate(subs, 1):
            f.write(f"{i}\n{fmt(a)} --> {fmt(b)}\n{t}\n\n")
    full = out / f"Module{MODULE_NO}_Full_Course{suffix(lang)}.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
           "-i", str(meta), "-i", str(full_srt),
           "-map", "0:v", "-map", "0:a", "-map", "2:s", "-map_metadata", "1",
           # re-encode instead of stream copy: concat-copy leaves duplicate timestamps at
           # lesson boundaries, which makes some players stall
           "-map_chapters", "1", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
           "-pix_fmt", "yuv420p", "-r", str(fps), "-c:a", "aac", "-b:a", "192k",
           "-ar", "48000", "-ac", "2", "-c:s", "mov_text",
           "-metadata:s:s:0", f"language={COURSE_LANGS[lang]}",
           "-metadata:s:a:0", f"language={COURSE_LANGS[lang]}",
           "-movflags", "+faststart", str(full)]
    subprocess.run(cmd, check=True)
    lst.unlink()
    meta.unlink()
    check_av(full, tol=1.0)
    m, s = divmod(int(offset), 60)
    print(f"\nFull course: {full}  ({m}m{s:02d}s, {len(parts)} lessons)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-q", "--quality", default="h", choices=list(QUALITY_DIR))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--lessons", type=int, nargs="*", default=list(range(1, len(LESSONS) + 1)))
    ap.add_argument("-j", "--jobs", type=int, default=3, help="lessons rendered in parallel")
    ap.add_argument("--stitch-only", action="store_true")
    ap.add_argument("--demo", nargs="*", choices=list(DEMO_LANGS), metavar="LANG",
                    help="build the end-to-end demo instead (en es fr; default: all)")
    ap.add_argument("--lang", nargs="+", default=["en"], choices=list(COURSE_LANGS),
                    help="course language(s): en (default) es fr")
    ap.add_argument("--short", action="store_true",
                    help="build the ~3-minute module overview (summary.py) instead")
    args = ap.parse_args()

    if args.short:
        for lang in args.lang:
            build_short(args.quality, args.fps, args.stitch_only, lang)
        return

    if args.demo is not None:
        build_demo(args.demo or list(DEMO_LANGS), args.quality, args.fps, args.jobs,
                   args.stitch_only)
        return

    for lang in args.lang:
        if not args.stitch_only:
            print(f"Rendering lessons {args.lessons} [{lang}] at "
                  f"{QUALITY_DIR[args.quality]}{args.fps} ...")
            failed = []
            with ThreadPoolExecutor(max_workers=args.jobs) as ex:
                for n, ok, tail in ex.map(lambda n: render(n, args.quality, args.fps, lang),
                                          args.lessons):
                    print(f"  {'OK  ' if ok else 'FAIL'} lesson {n}")
                    if not ok:
                        failed.append(n)
                        print(tail)
            if failed:
                print(f"Failed lessons: {failed}")
        stitch(args.quality, args.fps, lang)


if __name__ == "__main__":
    main()
