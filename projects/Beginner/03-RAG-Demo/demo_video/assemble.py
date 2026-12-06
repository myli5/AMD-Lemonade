"""Build the final MP4 from the recorded frames, the narration clips and the scene timeline.

    python assemble.py WORK_DIR AUDIO_DIR OUT.mp4
Also writes OUT.srt (captions) next to the video and embeds it as a subtitle track.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
FPS = 30


def ts(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def cues(text, start, dur):
    """Split narration into short caption lines, timed by character count."""
    parts = []
    for sent in re.split(r"(?<=[.!?:])\s+", text):
        while len(sent) > 90:  # break long sentences at a comma or space near the middle
            cut = max(sent.rfind(", ", 0, 90), sent.rfind(" ", 0, 90))
            parts.append(sent[:cut + 1].strip()); sent = sent[cut + 1:].strip()
        parts.append(sent)
    total = sum(len(p) for p in parts)
    t, out = start, []
    for p in parts:
        d = dur * len(p) / total
        out.append((t, t + d, p)); t += d
    return out


def main(work: Path, audio: Path, out: Path):
    tl = json.loads((work / "timeline.json").read_text())
    narr = {s["id"]: s for s in json.loads((HERE / "narration.json").read_text(encoding="utf-8"))["scenes"]}
    durs = json.loads((audio / "durations.json").read_text())
    frames = sorted(tl["frames"])
    scenes, end = tl["scenes"], tl["end"]
    t0 = scenes[0]["start"]

    # every scene must be long enough for its narration
    for a, b in zip(scenes, scenes[1:] + [{"start": end}]):
        span = b["start"] - a["start"]
        if durs[a["id"]] > span:
            sys.exit(f"narration for {a['id']} ({durs[a['id']]:.1f}s) is longer than the scene ({span:.1f}s): re-record")

    # frames -> concat list with real durations, starting at the title scene
    first = max(i for i, (t, _) in enumerate(frames) if t <= t0) if frames[0][0] <= t0 else 0
    frames = frames[first:]
    lines = []
    for i, (t, name) in enumerate(frames):
        start = max(t, t0)
        nxt = frames[i + 1][0] if i + 1 < len(frames) else end
        if nxt <= start:
            continue
        lines += [f"file '{(work / 'frames' / name).as_posix()}'", f"duration {nxt - start:.4f}"]
    lines.append(lines[-2])
    (work / "frames.txt").write_text("\n".join(lines))
    length = end - t0

    # captions
    srt, n = [], 0
    for s in scenes:
        for a, b, text in cues(narr[s["id"]]["text"], s["start"] - t0, durs[s["id"]]):
            n += 1
            srt.append(f"{n}\n{ts(a)} --> {ts(b)}\n{text}\n")
    srt_path = out.with_suffix(".srt")
    srt_path.write_text("\n".join(srt), encoding="utf-8")

    # ffmpeg: video + one delayed input per narration clip, mixed
    cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-f", "concat", "-safe", "0", "-i", str(work / "frames.txt")]
    filt = []
    for i, s in enumerate(scenes, 1):
        cmd += ["-i", str(audio / f"{s['id']}.wav")]
        ms = int((s["start"] - t0) * 1000)
        filt.append(f"[{i}:a]adelay={ms}|{ms}[a{i}]")
    cmd += ["-i", str(srt_path)]
    mix = "".join(f"[a{i}]" for i in range(1, len(scenes) + 1))
    filt.append(f"{mix}amix=inputs={len(scenes)}:normalize=0,apad,atrim=0:{length:.3f},"
                f"afade=t=out:st={length - 1.5:.3f}:d=1.5[aout]")
    filt.append(f"[0:v]fps={FPS},scale=1920:1080:flags=lanczos,format=yuv420p,trim=0:{length:.3f},"
                f"fade=t=in:st=0:d=0.6,fade=t=out:st={length - 1.2:.3f}:d=1.2[vout]")
    cmd += ["-filter_complex", ";".join(filt), "-map", "[vout]", "-map", "[aout]", "-map", f"{len(scenes) + 1}:s",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-c:a", "aac", "-b:a", "192k",
            "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-movflags", "+faststart", str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    print(f"wrote {out} ({length:.1f}s) and {srt_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
