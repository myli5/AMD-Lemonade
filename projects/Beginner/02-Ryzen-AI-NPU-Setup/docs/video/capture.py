"""Capture real steps for the narrated setup video.

  python docs/video/capture.py run <id> "<title>" -- <powershell command>
      Runs the command in PowerShell, records the command and its real output
      (redacted) to docs/video/capture/<id>.json, and echoes the output.

  python docs/video/capture.py watch-window "<title substring>" [--seconds N]
      Screenshots ONLY the matching window (e.g. the MSI wizard) whenever it
      changes, into docs/video/capture/shots/. Nothing else on the desktop is captured.

  python docs/video/capture.py note <id> "<title>" "<text>"
      Records a manual step (something a person did, e.g. clicking through a wizard).

Redaction: the Windows user name, user profile path, host name and e-mail-like
strings are replaced before anything is written, so captures are shareable.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTURE = ROOT / "capture"
SHOTS = CAPTURE / "shots"


def _same_len(base: str, original: str) -> str:
    """Replacement with the original's length, so terminal tables stay aligned."""
    return (base + "0" * len(original))[:max(len(original), 1)]


def redact(text: str) -> str:
    user = os.environ.get("USERNAME", "")
    host = socket.gethostname()
    if user and len(user) > 2:
        text = re.sub(rf"(?<![A-Za-z]){re.escape(user)}(?![A-Za-z])", _same_len("dev", user), text, flags=re.I)
    if host:
        text = re.sub(re.escape(host), _same_len("DEV-PC", host), text, flags=re.I)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<email>", text)
    return text


def run(step_id: str, title: str, command: str) -> int:
    CAPTURE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $env:PYTHONIOENCODING='utf-8'; " + command],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr.strip() else "")
    out = redact(out.rstrip())
    rec = {
        "id": step_id, "kind": "command", "title": title, "command": redact(command),
        "output": out, "exit_code": proc.returncode, "seconds": round(time.time() - t0, 1),
        "captured": datetime.now().isoformat(timespec="seconds"),
    }
    (CAPTURE / f"{step_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    sys.stdout.write(out + "\n")
    return proc.returncode


def note(step_id: str, title: str, text: str) -> None:
    CAPTURE.mkdir(parents=True, exist_ok=True)
    rec = {"id": step_id, "kind": "note", "title": title, "text": redact(text),
           "captured": datetime.now().isoformat(timespec="seconds")}
    (CAPTURE / f"{step_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


# ----------------------------------------------------------------- window capture

def _find_windows(substr: str) -> list[tuple[int, str]]:
    user32 = ctypes.windll.user32
    found: list[tuple[int, str]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if substr.lower() in buf.value.lower():
                    found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(cb, 0)
    return found


def watch_window(substr: str, seconds: int) -> None:
    SHOTS.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    deadline = time.time() + seconds
    n = len(list(SHOTS.glob("*.png")))
    print(f"watching for windows titled *{substr}* for {seconds}s", flush=True)
    while time.time() < deadline:
        for _hwnd, title in _find_windows(substr):
            tmp = SHOTS / "_tmp.png"
            r = subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "gdigrab", "-i", f"title={title}",
                 "-frames:v", "1", str(tmp)], capture_output=True)
            if r.returncode == 0 and tmp.exists():
                digest = hashlib.sha1(tmp.read_bytes()).hexdigest()
                if digest not in seen:
                    seen.add(digest)
                    n += 1
                    dest = SHOTS / f"wizard-{n:02d}.png"
                    tmp.replace(dest)
                    print(f"captured {dest.name}: {title}", flush=True)
                else:
                    tmp.unlink(missing_ok=True)
        time.sleep(1.5)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "step":
        # step <steps/NN-name.ps1> "<title>": the script file is the documented command
        script = Path(argv[1])
        body = script.read_text(encoding="utf-8").strip()
        shown = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))
        step_id = script.stem.split("-")[0]
        code = run(step_id, argv[2], body)
        rec = json.loads((CAPTURE / f"{step_id}.json").read_text(encoding="utf-8"))
        rec["command"] = redact(shown)
        rec["script"] = script.name
        (CAPTURE / f"{step_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return code
    if cmd == "run" and "--" in argv:
        i = argv.index("--")
        return run(argv[1], argv[2], " ".join(argv[i + 1:]))
    if cmd == "note":
        note(argv[1], argv[2], argv[3])
        return 0
    if cmd == "watch-window":
        secs = int(argv[argv.index("--seconds") + 1]) if "--seconds" in argv else 3600
        watch_window(argv[1], secs)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
