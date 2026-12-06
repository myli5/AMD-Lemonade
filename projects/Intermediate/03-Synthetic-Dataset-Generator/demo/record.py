"""Record the demo: synthesise narration with Lemonade's Kokoro TTS, then run every
scene's commands for real (starting from a stopped server) and save the output.

    python demo\\record.py            # TTS + live run  -> demo\\build\\cast.json
    python demo\\render.py            # -> demo\\lemonade_synthgen_demo.mp4
"""
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import SCENES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "demo" / "build"
TTS_DIR = BUILD / "tts"
API = "http://127.0.0.1:13305/api/v1"
BIN = Path(os.environ["LOCALAPPDATA"]) / "lemonade_server" / "bin"
VOICE = os.environ.get("DEMO_VOICE", "af_heart")
PREFIX = (f"$env:PATH += ';{BIN}'; [Console]::OutputEncoding = [Text.Encoding]::UTF8; "
          "$ProgressPreference = 'SilentlyContinue'; $env:PYTHONIOENCODING = 'utf-8'; "
          "$env:PYTHONUNBUFFERED = '1';\n")


# Each command gets its own hidden console + process group, so console control
# events (Ctrl+C / close) in the recorder's tree can't reach the detached server.
ISOLATE = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP


def log(m):
    print(f"[record {time.strftime('%H:%M:%S')}] {m}", flush=True)


def server_up() -> bool:
    try:
        with urllib.request.urlopen(f"{API}/health", timeout=3):
            return True
    except Exception:
        return False


def ps(script: str, timeout: int = 60) -> str:
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", PREFIX + script],
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, cwd=ROOT, creationflags=ISOLATE).stdout


def start_server():
    log("starting Lemonade Server for narration")
    ps("Start-Process LemonadeServer.exe -WindowStyle Hidden")
    for _ in range(60):
        if server_up():
            return
        time.sleep(1)
    sys.exit("Lemonade Server did not come up")


def stop_server():
    """Stop Lemonade and its backend children so the demo starts from zero."""
    ps("$s = Get-CimInstance Win32_Process -Filter \"Name='LemonadeServer.exe'\"; "
       "foreach ($p in $s) { Get-CimInstance Win32_Process -Filter \"ParentProcessId=$($p.ProcessId)\" | "
       "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }; "
       "Stop-Process -Name LemonadeServer, llama-server -Force -ErrorAction SilentlyContinue")
    for _ in range(20):
        if not server_up():
            return
        time.sleep(1)
    sys.exit("could not stop Lemonade Server")


# ----------------------------------------------------------------- narration
def tts(text: str, out: Path):
    raw = out.with_suffix(".raw.wav")
    body = json.dumps({"model": "kokoro-v1", "input": text, "voice": VOICE,
                       "response_format": "wav"}).encode()
    req = urllib.request.Request(f"{API}/audio/speech", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw.write_bytes(r.read())
    # normalise to 16-bit mono 24 kHz so render.py can splice with the wave module
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-ac", "1", "-ar", "24000",
                    "-sample_fmt", "s16", str(out)], check=True)
    raw.unlink()


def make_narration():
    TTS_DIR.mkdir(parents=True, exist_ok=True)
    for sc in SCENES:
        for i, s in enumerate(sc["narration"]):
            spoken = s[1] if isinstance(s, tuple) else s
            out = TTS_DIR / f"{sc['id']}_{i:02d}_{hashlib.sha1((VOICE + spoken).encode()).hexdigest()[:8]}.wav"
            if not out.exists():
                log(f"tts {out.name}")
                tts(spoken, out)
            s_obj = {"caption": s[0] if isinstance(s, tuple) else s, "wav": str(out.relative_to(BUILD))}
            sc.setdefault("_sentences", []).append(s_obj)


# ---------------------------------------------------------------- live run
def run_command(cmd: str, timeout: int = 900) -> dict:
    t0 = time.time()
    p = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", PREFIX + cmd],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT,
                         text=True, encoding="utf-8", errors="replace", creationflags=ISOLATE)
    q: queue.Queue = queue.Queue()

    def reader():
        for line in p.stdout:
            q.put((time.time() - t0, line.rstrip("\r\n")))
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    lines, ended = [], False
    while True:
        try:
            item = q.get(timeout=1.0)
        except queue.Empty:
            if p.poll() is not None and ended is False and time.time() - t0 > 0:
                # process gone; if a detached child holds the pipe, don't wait for it forever
                ended = time.time()
            if ended and time.time() - ended > 2:
                break
            if time.time() - t0 > timeout:
                p.kill()
                lines.append({"t": time.time() - t0, "text": "!! timed out"})
                break
            continue
        if item is None:
            break
        lines.append({"t": round(item[0], 2), "text": item[1]})
    p.wait(timeout=10)
    # trim blank lines at both ends (PowerShell table formatting adds them)
    while lines and not lines[0]["text"].strip():
        lines.pop(0)
    while lines and not lines[-1]["text"].strip():
        lines.pop()
    return {"display": cmd, "lines": lines, "duration": round(time.time() - t0, 2), "exit": p.returncode}


def main(max_takes: int = 3):
    BUILD.mkdir(parents=True, exist_ok=True)
    if not server_up():
        start_server()
    make_narration()
    for take in range(1, max_takes + 1):
        log(f"=== take {take}: stopping Lemonade so the demo starts from a clean state")
        stop_server()
        if record_take():
            return
    sys.exit(f"no clean take after {max_takes} attempts; see {BUILD / 'cast_failed.json'}")


def record_take() -> bool:
    cast = []
    for sc in SCENES:
        rec = {k: v for k, v in sc.items() if k not in ("narration", "commands", "_sentences")}
        rec["sentences"] = sc["_sentences"]
        rec["commands"] = []
        for cmd in sc.get("commands", []):
            log(f"[{sc['id']}] $ {cmd.splitlines()[0][:90]}")
            r = run_command(cmd)
            log(f"    -> {len(r['lines'])} lines, {r['duration']}s, exit {r['exit']}")
            rec["commands"].append(r)
        cast.append(rec)
    # a take is only usable if the key steps really succeeded
    must_pass = {("start", 1), ("load", 0), ("load", 1), ("generate", 0), ("inspect", 1), ("stop", 0)}
    bad = [f"{sc['id']}#{i}" for sc in cast for i, c in enumerate(sc["commands"])
           if (sc["id"], i) in must_pass and c["exit"] != 0]
    out = BUILD / ("cast.json" if not bad else "cast_failed.json")
    out.write_text(json.dumps(cast, indent=1, ensure_ascii=False), encoding="utf-8")
    if bad:
        log(f"take failed at {bad}; saved {out} for inspection")
        return False
    log(f"saved {out}")
    if server_up():
        log("WARNING: Lemonade Server is still running after the stop scene")
    return True


if __name__ == "__main__":
    main()
