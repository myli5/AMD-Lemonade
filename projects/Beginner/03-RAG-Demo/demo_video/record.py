"""Record the demo: drives the real app (Streamlit UI + CLI) in headless Chromium and captures frames
with the Chrome DevTools screencast. Run with a Python that has Playwright installed:

    python record.py WORK_DIR AUDIO_DIR PDF_PATH

WORK_DIR gets frames/, timeline.json (frame + scene timestamps) and answers.json.
The demo uses its own ChromaDB folder (WORK_DIR/demo_chroma) and collection, so the real index is untouched.
"""
import asyncio
import base64
import codecs
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.async_api import async_playwright

HERE = Path(__file__).parent
PROJECT = HERE.parent
PY = str(PROJECT / ".venv" / "Scripts" / "python.exe")
PORT = 8502
W, H, SCALE = 1600, 900, 1.2          # CSS viewport; frames are 1920x1080
PAD = 0.8                             # silence after each narration clip

CURSOR_JS = """
(() => {
  const add = () => {
    if (document.getElementById('__cur')) return;
    const c = document.createElement('div'); c.id = '__cur';
    c.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M4 2l16 9.5-7 1.6-3.6 6.9z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    Object.assign(c.style, {position:'fixed', left:'-50px', top:'-50px', zIndex:2147483647, pointerEvents:'none',
      transform:'translate(-3px,-2px)', filter:'drop-shadow(0 2px 3px rgba(0,0,0,.35))'});
    document.documentElement.appendChild(c);
    const x = sessionStorage.getItem('__cx'), y = sessionStorage.getItem('__cy');
    if (x) { c.style.left = x + 'px'; c.style.top = y + 'px'; }
    document.addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    document.addEventListener('mousedown', e => {
      const r = document.createElement('div');
      Object.assign(r.style, {position:'fixed', left:(e.clientX-18)+'px', top:(e.clientY-18)+'px', width:'36px', height:'36px',
        borderRadius:'50%', background:'rgba(245,180,0,.45)', zIndex:2147483646, pointerEvents:'none',
        transition:'transform .45s ease, opacity .45s ease'});
      document.documentElement.appendChild(r);
      requestAnimationFrame(() => { r.style.transform = 'scale(1.8)'; r.style.opacity = '0'; });
      setTimeout(() => r.remove(), 600);
    }, true);
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', add); else add();
})();
"""


class Recorder:
    def __init__(self, work: Path, durations: dict):
        self.work, self.dur = work, durations
        self.frames_dir = work / "frames"
        self.frames, self.scenes, self.answers = [], [], {}
        self.n = 0
        self.mouse = (W / 2, H / 2)

    # ---- screencast -------------------------------------------------------------------------------
    def on_frame(self, params):
        self.n += 1
        name = f"{self.n:06d}.jpg"
        (self.frames_dir / name).write_bytes(base64.b64decode(params["data"]))
        self.frames.append((params["metadata"]["timestamp"], name))
        asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))

    async def screencast(self):
        try:
            await self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92,
                                                     "maxWidth": int(W * SCALE), "maxHeight": int(H * SCALE)})

    async def goto(self, url, **kw):
        await self.page.goto(url, **kw)
        await self.screencast()

    # ---- scenes -------------------------------------------------------------------------------------
    def scene(self, sid):
        self.t0 = time.time()
        self.cur = sid
        self.scenes.append({"id": sid, "start": self.t0})
        print(f"[{time.strftime('%H:%M:%S')}] scene {sid}", flush=True)

    async def hold(self, extra=0.0):
        left = self.dur[self.cur] + PAD + extra - (time.time() - self.t0)
        if left > 0:
            await asyncio.sleep(left)

    # ---- mouse --------------------------------------------------------------------------------------
    async def move_to(self, loc, steps=28, dx=0.5, dy=0.5):
        await loc.scroll_into_view_if_needed()
        b = await loc.bounding_box()
        x, y = b["x"] + b["width"] * dx, b["y"] + b["height"] * dy
        await self.page.mouse.move(x, y, steps=steps)
        self.mouse = (x, y)
        await self.page.evaluate(f"sessionStorage.setItem('__cx',{x});sessionStorage.setItem('__cy',{y})")

    async def click(self, loc):
        await self.move_to(loc)
        await asyncio.sleep(0.15)
        await self.page.mouse.down(); await self.page.mouse.up()

    # ---- terminal -----------------------------------------------------------------------------------
    async def term_run(self, args, shown, env):
        for ch in shown:
            await self.page.evaluate("c => term.typeChar(c)", ch)
            await asyncio.sleep(0.035)
        await asyncio.sleep(0.5)
        await self.page.evaluate("term.startOutput()")
        proc = await asyncio.create_subprocess_exec(PY, *args, cwd=str(PROJECT), env=env,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        dec, text = codecs.getincrementaldecoder("utf-8")(errors="replace"), ""
        while chunk := await proc.stdout.read(64):
            t = dec.decode(chunk).replace("\r", "")
            text += t
            await self.page.evaluate("t => term.write(t)", t)
        await proc.wait()
        await self.page.evaluate("term.prompt()")
        return text

    # ---- streamlit ----------------------------------------------------------------------------------
    async def ask(self, question, linger=3.0):
        n_before = await self.page.locator('[data-testid="stChatMessage"] [data-testid="stExpander"]').count()
        box = self.page.get_by_placeholder("Ask about your documents...")
        await self.click(box)
        await box.press_sequentially(question, delay=45)
        await asyncio.sleep(0.4)
        await box.press("Enter")
        await self.page.mouse.move(W * 0.62, H * 0.45, steps=20)
        # keep the newest message in view while the answer streams
        deadline = time.time() + 360
        while time.time() < deadline:
            await self.scroll_bottom()
            if await self.page.locator('[data-testid="stChatMessage"] [data-testid="stExpander"]').count() > n_before:
                break
            if await self.page.locator('[data-testid="stAlertContentError"]').count():
                raise RuntimeError("answer failed: " + await self.page.locator('[data-testid="stAlertContentError"]').last.inner_text())
            await asyncio.sleep(0.4)
        else:
            raise TimeoutError("answer did not finish")
        for _ in range(int(linger / 0.5) + 1):   # leave the finished answer on screen to be read
            await self.scroll_bottom()
            await asyncio.sleep(0.5)
        msg =self.page.locator('[data-testid="stChatMessage"]').last
        self.answers[question] = await msg.inner_text()

    async def scroll_bottom(self):
        await self.page.evaluate("""() => {
          const m = [...document.querySelectorAll('[data-testid="stChatMessage"]')].pop();
          if (!m) return;
          // scroll the real scroll container to its end, so nothing hides behind the fixed chat input
          let el = m;
          while (el && !(el.scrollHeight > el.clientHeight && /auto|scroll/.test(getComputedStyle(el).overflowY))) el = el.parentElement;
          (el || document.scrollingElement).scrollTo({top: 1e9, behavior: 'smooth'});
        }""")


async def main(work: Path, audio: Path, pdf: Path):
    durations = json.loads((audio / "durations.json").read_text())
    for d in ("frames", "demo_chroma"):
        shutil.rmtree(work / d, ignore_errors=True)
    (work / "frames").mkdir(parents=True)

    env = dict(os.environ, COLLECTION="demo_video", CHROMA_DIR=str(work / "demo_chroma"),
               PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
    st = subprocess.Popen([PY, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT), "--server.headless", "true",
                           "--server.address", "localhost", "--client.toolbarMode", "minimal",
                           "--browser.gatherUsageStats", "false"],
                          cwd=str(PROJECT), env=env, stdout=open(work / "streamlit.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=2); break
            except Exception:
                time.sleep(1)
        rec = Recorder(work, durations)
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            ctx = await browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
            await ctx.add_init_script(CURSOR_JS)
            page = rec.page = await ctx.new_page()
            rec.cdp = await ctx.new_cdp_session(page)
            rec.cdp.on("Page.screencastFrame", rec.on_frame)
            pages = (HERE / "pages").resolve().as_uri()

            # warm up the models so the first answer doesn't include load time on camera
            await page.goto(f"http://localhost:{PORT}")
            await page.get_by_text("Connected:").wait_for(timeout=60000)

            await rec.goto(f"{pages}/title.html")
            rec.scene("title"); await rec.hold(0.5)

            await rec.goto(f"{pages}/arch.html")
            rec.scene("arch"); await rec.hold()

            await rec.goto(f"{pages}/terminal.html")
            rec.scene("models")
            await asyncio.sleep(0.8)
            await rec.term_run(["cli.py", "models"], "python cli.py models", env)
            await rec.hold()

            await rec.goto(f"http://localhost:{PORT}")
            await page.get_by_text("Connected:").wait_for(timeout=60000)
            await asyncio.sleep(1.0)
            rec.scene("ui")
            await rec.move_to(page.get_by_text("Connected:"), steps=35)
            await asyncio.sleep(2.2)
            await rec.move_to(page.locator('[data-testid="stSidebar"] code').first, steps=25)
            await asyncio.sleep(2.5)
            await rec.move_to(page.locator('[data-testid="stFileUploaderDropzone"]'), steps=30)
            await rec.hold(-0.6)

            rec.scene("ingest")
            browse = page.locator('[data-testid="stFileUploaderDropzone"] button').first
            await rec.move_to(browse)
            async with page.expect_file_chooser() as fc:
                await page.mouse.down(); await page.mouse.up()
            await (await fc.value).set_files(str(pdf))
            idx = page.get_by_role("button", name="Index uploaded PDFs")
            await idx.wait_for(timeout=30000)
            await asyncio.sleep(1.0)
            await rec.click(idx)
            await page.get_by_text("Indexing complete").wait_for(timeout=300000)
            await asyncio.sleep(0.6)
            await rec.move_to(page.get_by_text("chunks)").first, steps=30)
            await rec.hold()

            rec.scene("ask")
            await rec.ask("What are the two NPU profiles and when should I use each?")
            await rec.hold()

            rec.scene("sources")
            exp = page.locator('[data-testid="stExpander"]').last
            await rec.click(exp.locator("summary"))
            await asyncio.sleep(0.8)
            await page.evaluate("""() => { const e = [...document.querySelectorAll('[data-testid="stExpander"]')].pop();
                                           e.scrollIntoView({block: 'start', behavior: 'smooth'}); }""")
            await asyncio.sleep(1.5)
            await rec.move_to(exp.locator("strong").first, steps=25)
            await asyncio.sleep(2.0)
            await page.mouse.wheel(0, 350); await asyncio.sleep(2.0)
            await rec.hold(-1.2)
            await rec.click(exp.locator("summary"))   # collapse again
            await rec.hold()

            rec.scene("followup")
            await rec.ask("How do I switch to the latency one?")
            await rec.hold()

            rec.scene("spanish")
            await rec.click(page.get_by_role("combobox", name="Answer language"))
            await asyncio.sleep(0.6)
            await rec.click(page.get_by_role("option", name="Spanish", exact=True))
            await asyncio.sleep(0.8)
            await rec.ask("¿Qué hace el perfil de latencia de la NPU?", linger=6.0)
            await rec.hold()

            await rec.goto(f"{pages}/terminal.html")
            rec.scene("cli")
            await asyncio.sleep(0.6)
            q = "How do I test the Ryzen AI installation?"
            cli_out = await rec.term_run(["cli.py", "ask", q, "--source", pdf.name],
                                         f'python cli.py ask "{q}" --source {pdf.name}', env)
            rec.answers["CLI: " + q] = cli_out
            await rec.hold(1.5)

            await rec.goto(f"{pages}/outro.html")
            rec.scene("outro"); await rec.hold(1.5)

            end = time.time()
            await rec.cdp.send("Page.stopScreencast")
            await asyncio.sleep(0.3)
            await browser.close()
    finally:
        st.terminate()

    (work / "timeline.json").write_text(json.dumps({"frames": rec.frames, "scenes": rec.scenes, "end": end}, indent=1))
    (work / "answers.json").write_text(json.dumps(rec.answers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rec.frames)} frames, {end - rec.scenes[0]['start']:.1f}s")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])))
