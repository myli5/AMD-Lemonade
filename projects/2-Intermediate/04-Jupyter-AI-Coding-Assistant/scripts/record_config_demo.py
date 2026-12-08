"""Record a narrated video of notebooks/configure_assistant.ipynb running in JupyterLab.

    python scripts/record_config_demo.py [--out docs/config_demo.mp4] [--headed] [--no-voice]
                                         [--engine auto|kokoro|windows] [--voice NAME]

Uses the same machinery as record_demo.py: JupyterLab on a clean copy of the notebook,
Playwright to run the cells, offline TTS narration (scripts/narration.py) and ffmpeg to mux.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nbformat  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

from record_demo import CHROMIUM_ARGS, H, PORT, ROOT, SCALE, TOKEN, VIDEO_SIZE, W, X264_ARGS, dismiss_toasts, run_cells, start_lab, stop_tree  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "configure_assistant.ipynb"

# Spelled for the TTS: "Jupiter Lab", "Kwen" (Qwen), "rock-em" (ROCm).
SCRIPT: dict[str, str] = {
    "intro": ("In this demo, we'll set up the AI coding assistant in Jupiter Lab, and configure it. "
              "The notebook runs on the Python AI assistant kernel, which we registered during setup."),
    "env": ("First, a quick check of the environment. The kernel runs from the project's virtual environment, "
            "the package is installed, and PyTorch reports the device. Here it's a CPU build; "
            "with rock-em, it would show the Radeon GPU."),
    "settings": ("Every setting is an environment variable with a sensible default. "
                 "This table shows each one, its value, and whether it came from the environment or the default."),
    "configure": ("Now let's configure the backend. We point the assistant at Lemonade Server, pick the Kwen Coder model, "
                  "keep the temperature low for predictable code, and choose a port for the API. "
                  "The table updates right away."),
    "probe": ("Is Lemonade running? Not right now. So auto mode will fall back to the offline mock backend, "
              "and the notebook tells us how to start the real model."),
    "start": ("Next, we load the extension, start the assistant API, and check its status. "
              "The health endpoint returns the same information as JSON."),
    "test": ("Let's send a test request, and ask the assistant to explain this small function. "
             "The answer is labelled with the model, the backend, and the token count."),
    "change": ("To change a setting, update the variable, and start a new API on another port. "
               "Here, I set the temperature to zero, and force the mock backend."),
    "outro": ("The notebook now talks to the new API. To make a configuration permanent, set it in your shell, "
              "with set x on Windows, or in the Docker dot env file. "
              "That's the setup! Next, open the demo notebook, and start coding with the assistant."),
}


def prepare_notebook(workdir: Path) -> Path:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    out = workdir / NOTEBOOK.name
    nbformat.write(nb, out)
    return out


def record(out: Path, headed: bool, voice: bool, voice_name: str | None, engine: str) -> None:
    workdir = Path(tempfile.mkdtemp(prefix="jaa-config-recording-"))
    nb_path = prepare_notebook(workdir)
    ffmpeg = shutil.which("ffmpeg")

    narrator = None
    if voice:
        from narration import Narrator, synthesize

        narrator = Narrator(synthesize(SCRIPT, workdir / "voice", voice=voice_name, engine=engine))

    def say(key: str) -> None:
        if narrator:
            narrator.say(key)

    lab = start_lab(workdir, assistant_env=False)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=not headed, args=CHROMIUM_ARGS)
            ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE,
                                      record_video_dir=str(workdir / "video"), record_video_size=VIDEO_SIZE)
            page = ctx.new_page()
            if narrator:
                narrator.start()
            page.goto(f"http://127.0.0.1:{PORT}/lab/tree/{nb_path.name}?token={TOKEN}&reset")
            page.wait_for_selector(".jp-Notebook .jp-Cell", timeout=60_000)
            page.wait_for_function(
                "() => document.querySelector('.jp-Notebook-ExecutionIndicator')?.getAttribute('data-status') === 'idle'"
                " || document.body.innerText.includes('Idle')", timeout=60_000)
            page.wait_for_timeout(1500)
            dismiss_toasts(page)
            page.locator(".jp-SideBar.jp-mod-left .lm-TabBar-tab.lm-mod-current").first.click()  # hide file browser
            page.wait_for_timeout(500)
            page.locator(".jp-Notebook .jp-Cell").first.click()
            say("intro")
            page.wait_for_timeout(4000)  # title card with the setup commands

            # cell map: 0 title, 1 md, 2 env | 3 md, 4 settings | 5 md, 6 env update, 7 probe
            # 8 md, 9 load_ext, 10 start, 11 status, 12 health | 13 md, 14 mean, 15 explain
            # 16 md, 17 change, 18 base url | 19 md
            say("env")
            run_cells(page, range(0, 3), pause=2.0)
            say("settings")
            run_cells(page, range(3, 5), pause=3.0)
            say("configure")
            run_cells(page, range(5, 7), pause=3.0)
            say("probe")
            run_cells(page, [7], pause=3.0)
            say("start")
            run_cells(page, range(8, 13), pause=1.8)
            say("test")
            run_cells(page, range(13, 16), pause=3.0)
            say("change")
            run_cells(page, range(16, 18), pause=3.0)
            say("outro")
            run_cells(page, range(18, 20), pause=4.0)
            if narrator:
                narrator.finish()
            video_path = Path(page.video.path())
            ctx.close()
            browser.close()
    finally:
        stop_tree(lab)

    out.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg and out.suffix == ".mp4":
        if narrator:
            from narration import mux

            mux(video_path, narrator.cues, out, ffmpeg, X264_ARGS)
        else:
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(video_path), *X264_ARGS,
                            "-movflags", "+faststart", str(out)], check=True)
    else:
        out = out.with_suffix(".webm")
        shutil.copy(video_path, out)
    shutil.rmtree(workdir, ignore_errors=True)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "config_demo.mp4")
    ap.add_argument("--headed", action="store_true", help="show the browser while recording")
    ap.add_argument("--no-voice", action="store_true", help="record without narration")
    ap.add_argument("--engine", default="auto", choices=["auto", "kokoro", "windows"])
    ap.add_argument("--voice", default=None, help="Kokoro voice (af_heart, am_michael, ...) or a Windows voice name")
    a = ap.parse_args()
    record(a.out, a.headed, voice=not a.no_voice, voice_name=a.voice, engine=a.engine)
