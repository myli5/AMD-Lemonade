"""Generate one narration clip per scene with Lemonade's local Kokoro TTS.

    python make_audio.py OUT_DIR
Writes OUT_DIR/<scene>.wav and OUT_DIR/durations.json.
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
URL = "http://localhost:13305/api/v1/audio/speech"


def duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((HERE / "narration.json").read_text(encoding="utf-8"))
    durations = {}
    for sc in cfg["scenes"]:
        body = json.dumps({"model": "kokoro-v1", "input": sc["speech"], "voice": cfg["voice"],
                           "response_format": "mp3"}).encode()
        req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
        mp3 = out_dir / f"{sc['id']}.mp3"
        mp3.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        wav = out_dir / f"{sc['id']}.wav"  # normalise to 48 kHz stereo for mixing
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3), "-ar", "48000", "-ac", "2", str(wav)], check=True)
        durations[sc["id"]] = round(duration(wav), 3)
        print(f"{sc['id']:10s} {durations[sc['id']]:6.2f}s")
    (out_dir / "durations.json").write_text(json.dumps(durations, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
