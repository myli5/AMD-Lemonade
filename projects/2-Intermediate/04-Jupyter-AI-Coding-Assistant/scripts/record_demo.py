"""Record a screen video of the demo notebook running in JupyterLab.

    python scripts/record_demo.py [--out docs/demo.mp4] [--headed] [--no-voice] [--engine auto|kokoro|windows] [--voice NAME]

Starts JupyterLab on a clean copy of notebooks/demo.ipynb (outputs cleared), drives it
with Playwright (run cells, click "Approve & Run", use the sidebar panel), and converts
the recording to MP4 with ffmpeg, with an offline text-to-speech voice-over (scripts/narration.py). Uses the mock backend unless ASSISTANT_BACKEND says otherwise.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import nbformat
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "notebooks" / "demo.ipynb"
PORT, TOKEN = 8890, "demo-recording"
# The page is laid out at 1920x1080 CSS pixels and rendered at 2x, so the video is true 4K UHD
# (3840x2160): sharp text, same layout as a 1080p screen.
W, H = 1920, 1080
SCALE = 2
VIDEO_SIZE = {"width": W * SCALE, "height": H * SCALE}
# Without this flag Chromium's screencast (which Playwright records) sends frames at CSS size, so the
# video would be 1080p padded with gray; device_scale_factor alone only affects screenshots.
CHROMIUM_ARGS = [f"--force-device-scale-factor={SCALE}"]
# Final H.264 encode; high profile level 5.1 covers 2160p at 25 fps.
X264_ARGS = ["-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
             "-profile:v", "high", "-level:v", "5.1"]


def prepare_notebook(workdir: Path) -> Path:
    """Clean copy of the demo. Two %ai_run cells are dropped: the video clicks the button instead."""
    nb = nbformat.read(DEMO, as_version=4)
    cells, prev = [], None
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
            src = cell.source.strip()
            if src == "%ai_run" and prev and (prev.startswith("%ai optimize") or prev.startswith("%%ai generate")):
                prev = src
                continue
            prev = src
        if cell.cell_type == "markdown" and cell.source.startswith("## 4 · Review and approve"):
            cell.source = ("## 4 · Review and approve\nNothing has run yet. The video clicks **Approve & Run** on the "
                           "proposal above; `%ai_run <id>` does the same from code (used in step 5).")
        cells.append(cell)
    nb.cells = cells
    # The venv's own kernel (python -m ipykernel install --sys-prefix --name jupyter-ai-assistant);
    # a global "python3" kernelspec would not have this package installed.
    nb.metadata["kernelspec"] = {"name": "jupyter-ai-assistant", "display_name": "Python (AI assistant)",
                                 "language": "python"}
    out = workdir / "demo.ipynb"
    nbformat.write(nb, out)
    return out


def port_in_use(port: int) -> bool:
    import socket

    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def stop_tree(proc: subprocess.Popen) -> None:
    """Stop JupyterLab and its kernels (on Windows terminate() leaves child processes running)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()


def start_lab(workdir: Path, assistant_env: bool = True) -> subprocess.Popen:
    """assistant_env=False leaves ASSISTANT_* alone (the configuration notebook sets them itself)."""
    if port_in_use(PORT):
        raise RuntimeError(f"Port {PORT} is busy; stop the process using it first.")
    env = dict(os.environ)
    if assistant_env:
        env.setdefault("ASSISTANT_BACKEND", "mock")
        env["ASSISTANT_API_PORT"] = "8797"
    cmd = [sys.executable, "-m", "jupyterlab", "--no-browser", f"--port={PORT}",
           f"--IdentityProvider.token={TOKEN}", f"--ServerApp.root_dir={workdir}",
           "--LabApp.news_url=", "--LabApp.check_for_updates_class=jupyterlab.NeverCheckForUpdate"]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/api/status?token={TOKEN}", timeout=2).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("JupyterLab did not start")


# ----------------------------------------------------------------------------- driving


def wait_idle(page: Page, timeout: float = 120_000) -> None:
    page.wait_for_function(
        """() => ![...document.querySelectorAll('.jp-Notebook .jp-InputPrompt')]
                   .some(p => p.textContent.includes('*'))""", timeout=timeout)


def run_cells(page: Page, indices, pause: float = 1.2) -> None:
    """Run cells by position. Each cell is clicked first, so focus left in a widget doesn't matter."""
    for i in indices:
        cell = page.locator(".jp-Notebook .jp-Cell").nth(i)
        cell.scroll_into_view_if_needed()
        cell.locator(".jp-InputPrompt").first.click()
        page.keyboard.press("Escape")  # command mode
        page.keyboard.press("Shift+Enter")
        page.wait_for_timeout(250)
        wait_idle(page)
        page.wait_for_timeout(int(pause * 1000))


def click_latest(page: Page, text: str) -> None:
    btn = page.locator("button.widget-button:not([disabled])", has_text=text).last
    try:
        btn.wait_for(state="visible", timeout=20_000)
    except Exception:
        shot = os.environ.get("RECORD_DEBUG_SHOT")
        if shot:
            page.screenshot(path=shot, full_page=False)
        raise
    btn.scroll_into_view_if_needed()
    page.wait_for_timeout(1200)
    btn.hover()
    page.wait_for_timeout(500)
    btn.click()
    page.wait_for_timeout(400)
    wait_idle(page)


def widen_right_sidebar(page: Page, width: int) -> None:
    """Drag the splitter between the notebook and the right sidebar (sidecar) to the left."""
    handles = page.locator("#jp-main-split-panel > .lm-SplitPanel-handle:not(.lm-mod-hidden)")
    if not handles.count():
        return
    box = handles.last.bounding_box()
    if not box:
        return
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(W - width, y, steps=15)
    page.mouse.up()


def dismiss_toasts(page: Page) -> None:
    for label in ("No", "Dismiss"):
        loc = page.locator(".jp-toast-button", has_text=label)
        if loc.count():
            loc.first.click()


def record(out: Path, headed: bool, voice: bool = True, voice_name: str | None = None,
           engine: str = "auto") -> None:
    workdir = Path(tempfile.mkdtemp(prefix="jaa-recording-"))
    nb_path = prepare_notebook(workdir)
    videos = workdir / "video"
    ffmpeg = shutil.which("ffmpeg")

    # Narration is synthesized first so each step can last as long as its spoken line.
    narrator = None
    if voice:
        from narration import SCRIPT, Narrator, synthesize

        narrator = Narrator(synthesize(SCRIPT, workdir / "voice", voice=voice_name, engine=engine))

    def say(key: str) -> None:
        if narrator:
            narrator.say(key)

    lab = start_lab(workdir)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=not headed, args=CHROMIUM_ARGS)
            ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE,
                                      record_video_dir=str(videos), record_video_size=VIDEO_SIZE)
            page = ctx.new_page()
            if narrator:
                narrator.start()  # video time zero
            page.goto(f"http://127.0.0.1:{PORT}/lab/tree/{nb_path.name}?token={TOKEN}&reset")
            page.wait_for_selector(".jp-Notebook .jp-Cell", timeout=60_000)
            page.wait_for_function(
                "() => document.querySelector('.jp-Notebook-ExecutionIndicator')?.getAttribute('data-status') === 'idle'"
                " || document.body.innerText.includes('Idle')", timeout=60_000)
            page.wait_for_timeout(1500)
            dismiss_toasts(page)
            # hide the file browser: more room for the notebook
            page.locator(".jp-SideBar.jp-mod-left .lm-TabBar-tab.lm-mod-current").first.click()
            page.wait_for_timeout(500)
            page.locator(".jp-Notebook .jp-Cell").first.click()
            say("intro")
            page.wait_for_timeout(2500)  # title card

            # 0 title, 1 md, 2 load_ext, 3 start, 4 status
            say("setup")
            run_cells(page, range(0, 5), pause=1.5)
            # 5 md, 6 slow code, 7 %ai explain
            say("explain")
            run_cells(page, range(5, 8), pause=3.0)
            # 8 md, 9 %ai optimize -> proposal, approved with the button
            say("optimize")
            run_cells(page, range(8, 10), pause=3.0)
            say("approve")
            click_latest(page, "Approve & Run")
            page.wait_for_timeout(2500)
            # 10 md (review), 11 timing comparison
            say("timing")
            run_cells(page, range(10, 12), pause=3.0)
            # 12 md, 13 buggy cell (raises), 14 %ai debug, 15 %ai_run + total
            say("debug")
            run_cells(page, range(12, 14), pause=2.0)
            run_cells(page, [14], pause=3.0)
            run_cells(page, [15], pause=2.5)
            # 16 md, 17 %%ai generate -> approved with the button
            say("generate")
            run_cells(page, range(16, 18), pause=3.0)
            click_latest(page, "Approve & Run")
            page.wait_for_timeout(3000)
            # 18 md, 19 %ai_panel -> right sidebar; ask from the panel and approve there
            say("panel")
            run_cells(page, range(18, 20), pause=1.0)
            widen_right_sidebar(page, 560)
            page.wait_for_timeout(1500)
            # pick the slow cell and the Optimize action in the panel
            select = page.locator("select").last
            # ipywidgets renders label spaces as non-breaking spaces; normalise before matching
            idx = select.evaluate(
                "s => [...s.options].findIndex(o => o.text.replace(/\u00a0/g, ' ').includes('import numpy'))")
            if idx < 0:
                raise RuntimeError("slow cell not found in the panel's cell picker")
            select.select_option(index=idx)
            page.wait_for_timeout(1500)
            page.locator(".widget-toggle-buttons button", has_text="Optimize").last.click()
            page.wait_for_timeout(1200)
            panel_ask = page.locator("button.widget-button", has_text="Ask assistant").last
            panel_ask.hover()
            page.wait_for_timeout(1500)
            panel_ask.click()
            page.locator("button.widget-button:not([disabled])", has_text="Approve & Run").last.wait_for(timeout=60_000)
            page.wait_for_timeout(2000)
            say("panel_approve")
            click_latest(page, "Approve & Run")
            page.wait_for_timeout(3000)
            # 20 md, 21 metrics
            say("metrics")
            run_cells(page, range(20, 22), pause=4.0)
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
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo.mp4")
    ap.add_argument("--headed", action="store_true", help="show the browser while recording")
    ap.add_argument("--no-voice", action="store_true", help="record without narration")
    ap.add_argument("--engine", default="auto", choices=["auto", "kokoro", "windows"],
                    help="TTS engine; auto = Kokoro if its model files are in .models/, else Windows voices")
    ap.add_argument("--voice", default=None,
                    help="voice name: Kokoro (af_heart, am_michael, bf_emma, ...) or Windows ('Microsoft David Desktop')")
    a = ap.parse_args()
    record(a.out, a.headed, voice=not a.no_voice, voice_name=a.voice, engine=a.engine)
