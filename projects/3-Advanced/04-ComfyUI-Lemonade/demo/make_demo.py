"""Build a narrated end-to-end demo video of ComfyUI + Lemonade.

Everything runs locally: narration is Lemonade's Kokoro TTS, the footage is the real
ComfyUI UI (driven by Playwright in Microsoft Edge) running the Lemonade workflows live,
and ffmpeg assembles the result.

    .venv\\Scripts\\python.exe demo\\make_demo.py            # all stages
    .venv\\Scripts\\python.exe demo\\make_demo.py --stage tts record slides assemble

Needs: Lemonade Server (13305) with SD-Turbo-GGUF, Flux-2-Klein-4B, Qwen3-4B-Instruct-2507-GGUF,
RealESRGAN-x4plus, kokoro-v1; ComfyUI running (8188); ffmpeg on PATH; playwright + Edge.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "demo")
BUILD = os.path.join(DEMO, "build")
COMFY_DIR = os.path.join(ROOT, "ComfyUI")
OUTPUT_MP4 = os.path.join(DEMO, "ComfyUI-Lemonade-demo.mp4")

LEMONADE = os.environ.get("LEMONADE_BASE_URL", "http://127.0.0.1:13305")
COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
VOICE = os.environ.get("DEMO_VOICE", "af_sky")

W, H, FPS = 1920, 1080, 30
LEAD_IN, TAIL, SENTENCE_GAP = 0.5, 0.8, 0.35

IDEA = "a cozy bookshop cafe on a rainy evening"

SCENES = [
    ("title", "slide",
     "This is an end-to-end demo of local image generation in ComfyUI, powered by Lemonade Server "
     "on an AMD Radeon 8060S. Every step you will see, the language model, the image models, the upscaler, "
     "and even this narration voice, runs locally on this one machine."),
    ("architecture", "slide",
     "Here is how it fits together. ComfyUI runs on the CPU and provides the node graph. "
     "Four custom Lemonade nodes send requests to Lemonade's OpenAI compatible API. "
     "Lemonade Server runs the models on the GPU: stable diffusion dot c p p on ROCm for images, "
     "llama dot c p p for the language model, and Kokoro for speech. "
     "ComfyUI itself needs no model checkpoints at all."),
    ("setup", "slide",
     "Setup takes four commands. Pull an image model with lemonade pull. "
     "Switch the image backend to ROCm, which this GPU needs. "
     "Run the setup script, which installs ComfyUI with CPU PyTorch and links the custom nodes. "
     "Then start ComfyUI."),
    ("txt2img", "record",
     "Now let's open ComfyUI and load the first workflow. "
     "The Prompt Enhancer node sends a short idea, a cozy bookshop cafe on a rainy evening, "
     "to Qwen 3, a four billion parameter model running in Lemonade. "
     "Its detailed prompt feeds the Lemonade Image Generate node, which uses SD Turbo. "
     "We press Run. The language model writes the prompt, the preview node shows it, "
     "the model unloads itself to free GPU memory, and the image comes back."),
    ("upscale", "record",
     "The second workflow chains generation with upscaling. "
     "A lighthouse at golden hour is generated at five hundred and twelve pixels. "
     "Then the Lemonade Upscale node sends it to Real ESRGAN, "
     "and a two thousand and forty eight pixel image comes back, four times the resolution."),
    ("edit", "record",
     "The third workflow edits an existing image. We load the bookshop cafe picture we just generated, "
     "and ask Flux 2 Klein, four B, to turn the scene into a snowy winter night. "
     "The layout of the scene stays in place, while the weather and the light change around it."),
    ("gallery", "slide",
     "Here are the results side by side. The short idea became a detailed prompt and an image, "
     "which was then edited into a snowy night and a watercolor painting. "
     "Once a model is loaded, an image takes one to two seconds, and an edit about eight."),
    ("outro", "slide",
     "That is the complete pipeline: idea, prompt, image, upscale, and edit, "
     "all running locally through ComfyUI and Lemonade. "
     "The nodes, the workflows, and the script that made this video are in the project folder. "
     "Thanks for watching."),
]

# ------------------------------------------------------------------ helpers
FONT_DIR = r"C:\Windows\Fonts"


def font(name, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


BG = (24, 24, 27)
PANEL = (39, 39, 45)
TEXT = (235, 235, 240)
MUTED = (160, 160, 170)
LEMON = (255, 214, 64)
BLUE = (88, 166, 255)
GREEN = (98, 210, 140)


def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def run(cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{r.stderr[-3000:]}")
    return r.stdout


def probe_duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]).strip())


# ------------------------------------------------------------------ stage: tts
def stage_tts():
    """One Kokoro clip per sentence so subtitles can be timed exactly."""
    for sid, _, narration in SCENES:
        d = os.path.join(BUILD, "audio", sid)
        os.makedirs(d, exist_ok=True)
        timings, parts, t = [], [], LEAD_IN
        for i, sentence in enumerate(sentences(narration)):
            key = hashlib.sha1(f"{VOICE}|{sentence}".encode()).hexdigest()[:10]
            path = os.path.join(d, f"{i:02d}_{key}.wav")
            if not os.path.exists(path):
                req = urllib.request.Request(
                    f"{LEMONADE}/api/v1/audio/speech",
                    data=json.dumps({"model": "kokoro-v1", "input": sentence, "voice": VOICE,
                                     "response_format": "wav"}).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    open(path, "wb").write(r.read())
            dur = probe_duration(path)
            timings.append({"text": sentence, "start": t, "end": t + dur})
            parts.append(path)
            t += dur + SENTENCE_GAP
        # Concatenate sentences with gaps into one narration track per scene.
        out = os.path.join(BUILD, "audio", f"{sid}.wav")
        inputs, filt = [], []
        for i, p in enumerate(parts):
            inputs += ["-i", p]
            filt.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=mono,apad=pad_dur={SENTENCE_GAP}[a{i}]")
        filt.append("".join(f"[a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1,adelay={int(LEAD_IN * 1000)}[out]")
        run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filt), "-map", "[out]", out])
        json.dump(timings, open(os.path.join(BUILD, "audio", f"{sid}.json"), "w"), indent=2)
        print(f"tts {sid}: {probe_duration(out):.1f}s, {len(parts)} sentences")


# ------------------------------------------------------------------ stage: record
def demo_workflows():
    txt2img = {
        "1": {"class_type": "LemonadePromptEnhancer",
              "inputs": {"idea": IDEA, "model": "Qwen3-4B-Instruct-2507-GGUF", "temperature": 0.7,
                         "max_tokens": 300, "seed": 1, "unload_after": True}},
        "2": {"class_type": "LemonadeImageGenerate",
              "inputs": {"prompt": ["1", 0], "model": "SD-Turbo-GGUF", "width": 512, "height": 512,
                         "steps": 4, "cfg_scale": 1.0, "seed": 42, "batch_size": 1}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "demo_txt2img"}},
        "4": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
    }
    upscale = {
        "1": {"class_type": "LemonadeImageGenerate",
              "inputs": {"prompt": "a lighthouse on a rocky coast at golden hour, dramatic clouds, photo",
                         "model": "SD-Turbo-GGUF", "width": 512, "height": 512, "steps": 4,
                         "cfg_scale": 1.0, "seed": 7, "batch_size": 1}},
        "2": {"class_type": "LemonadeUpscale", "inputs": {"image": ["1", 0], "model": "RealESRGAN-x4plus", "upscale_factor": 0.0}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "demo_upscaled"}},
    }
    edit = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "demo_source.png"}},
        "2": {"class_type": "LemonadeImageEdit",
              "inputs": {"image": ["1", 0], "model": "Flux-2-Klein-4B", "width": 0, "height": 0, "steps": 0,
                         "cfg_scale": 0.0, "seed": 42,
                         "prompt": "turn this scene into a snowy winter night, snow falling, snow on the windows and street"}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0], "filename_prefix": "demo_edit_snow"}},
    }
    # node id -> (x, y, w, h) in graph space
    layouts = {
        "txt2img": {"1": (40, 60, 520, 330), "4": (40, 440, 520, 300), "2": (620, 60, 480, 330), "3": (1160, 60, 640, 680)},
        "upscale": {"1": (40, 60, 520, 330), "2": (620, 60, 420, 160), "3": (1100, 60, 700, 680)},
        "edit": {"1": (40, 60, 480, 640), "2": (580, 60, 520, 400), "3": (1160, 60, 640, 640)},
    }
    return {"txt2img": txt2img, "upscale": upscale, "edit": edit}, layouts


JS_LOAD = """async ([wf, layout]) => {
  app.graph.clear();
  await app.loadApiJson(wf, 'demo.json');
  for (const n of app.graph._nodes) {
    const l = layout[String(n.id)];
    if (l) { n.pos = [l[0], l[1]]; n.size = [l[2], l[3]]; }
    for (const w of n.widgets || []) if (w.name === 'control_after_generate') w.value = 'fixed';
  }
  try { await app.extensionManager.setting.set('Comfy.Minimap.Visible', false); } catch (e) {}
  // Fit all nodes into the visible canvas area below the top toolbar.
  const ls = Object.values(layout);
  const minX = Math.min(...ls.map(l => l[0])), minY = Math.min(...ls.map(l => l[1])) - 40;
  const maxX = Math.max(...ls.map(l => l[0] + l[2])), maxY = Math.max(...ls.map(l => l[1] + l[3]));
  const r = app.canvas.canvas.getBoundingClientRect();
  const top = 110, bottom = 150, left = 100, right = 40;
  const aw = r.width - left - right, ah = r.height - top - bottom;
  const s = Math.min(aw / (maxX - minX), ah / (maxY - minY));
  const ds = app.canvas.ds;
  ds.scale = s;
  ds.offset[0] = (left + (aw - (maxX - minX) * s) / 2) / s - minX;
  ds.offset[1] = (top + (ah - (maxY - minY) * s) / 2) / s - minY;
  app.graph.setDirtyCanvas(true, true);
  return app.graph._nodes.map(n => n.type);
}"""

JS_HIDE_TOASTS = """() => {
  document.querySelectorAll('.p-toast, .p-toast-message, [class*="missing-models"], [data-testid*="toast"]')
    .forEach(e => e.remove());
}"""


def comfy_idle():
    q = http_json(f"{COMFY}/queue")
    return not q["queue_running"] and not q["queue_pending"]


def record_scene(browser, sid, wf, layout, wait_after=4.0):
    vdir = os.path.join(BUILD, "video", sid)
    shutil.rmtree(vdir, ignore_errors=True)
    ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=vdir,
                              record_video_size={"width": W, "height": H})
    t0 = time.time()
    page = ctx.new_page()
    page.goto(COMFY, wait_until="networkidle")
    page.wait_for_function("window.app && window.app.graph && window.app.extensionManager", timeout=60000)
    page.wait_for_timeout(1500)
    page.evaluate(JS_LOAD, [wf, layout])
    page.wait_for_timeout(800)
    page.evaluate(JS_HIDE_TOASTS)
    page.mouse.move(W - 5, H - 5)
    t_ready = time.time()
    page.wait_for_timeout(2500)  # let the viewer see the graph before Run

    # Drop ComfyUI's execution cache so the workflow really runs instead of replaying cached outputs.
    urllib.request.urlopen(urllib.request.Request(f"{COMFY}/free", data=b'{"free_memory": true}',
                                                  headers={"Content-Type": "application/json"}), timeout=30).read()
    page.wait_for_timeout(1000)
    before = set(http_json(f"{COMFY}/history").keys())
    page.get_by_role("button", name="Run", exact=True).click()
    deadline = time.time() + 900
    while time.time() < deadline:
        page.wait_for_timeout(500)
        page.evaluate(JS_HIDE_TOASTS)
        hist = http_json(f"{COMFY}/history")
        new = [k for k in hist if k not in before]
        if new and comfy_idle():
            entry = hist[new[0]]
            if entry.get("status", {}).get("status_str") == "error":
                raise RuntimeError(f"{sid}: workflow failed: {entry['status']}")
            break
    else:
        raise RuntimeError(f"{sid}: timed out")
    page.wait_for_timeout(int(wait_after * 1000))
    t_end = time.time()
    page.screenshot(path=os.path.join(BUILD, f"shot_{sid}.png"))
    video_path = str(page.video.path())
    ctx.close()
    meta = {"video": video_path, "trim_start": max(0.0, t_ready - t0 - 0.3), "duration": t_end - t_ready + 0.3,
            "outputs": hist[new[0]].get("outputs", {})}
    json.dump(meta, open(os.path.join(BUILD, f"rec_{sid}.json"), "w"), indent=2)
    print(f"recorded {sid}: {meta['duration']:.1f}s")
    return meta


def latest_output(prefix):
    files = glob.glob(os.path.join(COMFY_DIR, "output", f"{prefix}_*.png"))
    return max(files, key=os.path.getmtime)


def stage_record():
    from playwright.sync_api import sync_playwright
    workflows, layouts = demo_workflows()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        meta = record_scene(browser, "txt2img", workflows["txt2img"], layouts["txt2img"])
        texts = meta["outputs"].get("4", {}).get("text", [])
        open(os.path.join(BUILD, "enhanced_prompt.txt"), "w", encoding="utf-8").write(texts[0] if texts else "")
        shutil.copy(latest_output("demo_txt2img"), os.path.join(COMFY_DIR, "input", "demo_source.png"))
        record_scene(browser, "upscale", workflows["upscale"], layouts["upscale"])
        record_scene(browser, "edit", workflows["edit"], layouts["edit"])
        browser.close()
    # Not filmed: a second edit for the gallery.
    wf = workflows["edit"]
    wf["2"]["inputs"]["prompt"] = "make it a watercolor painting"
    wf["2"]["inputs"]["seed"] = 7
    wf["3"]["inputs"]["filename_prefix"] = "demo_edit_watercolor"
    run([os.path.join(ROOT, ".venv", "Scripts", "python.exe"), os.path.join(ROOT, "scripts", "run_workflow.py"),
         write_tmp_json("watercolor.json", wf), "--comfy", COMFY])


def write_tmp_json(name, obj):
    path = os.path.join(BUILD, name)
    json.dump(obj, open(path, "w"), indent=2)
    return path


# ------------------------------------------------------------------ stage: slides
def canvas():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 8], fill=LEMON)
    d.text((W - 80, 40), "ComfyUI × Lemonade  ·  local image generation", font=font("segoeui.ttf", 26), fill=MUTED, anchor="ra")
    return img, d


def heading(d, text, sub=None):
    d.text((80, 70), text, font=font("segoeuib.ttf", 64), fill=TEXT)
    if sub:
        d.text((82, 160), sub, font=font("segoeuil.ttf", 32), fill=MUTED)


def wrap(d, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        test = f"{line} {word}".strip()
        if d.textlength(test, font=fnt) <= width:
            line = test
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


def box(d, xy, title, lines, color, title_size=34, body_size=26):
    d.rounded_rectangle(xy, radius=18, fill=PANEL, outline=color, width=3)
    x0, y0 = xy[0] + 28, xy[1] + 22
    d.text((x0, y0), title, font=font("segoeuib.ttf", title_size), fill=color)
    y = y0 + title_size + 18
    for ln in lines:
        d.text((x0, y), ln, font=font("segoeui.ttf", body_size), fill=TEXT)
        y += body_size + 12


def arrow(d, p0, p1, label=None, color=MUTED):
    d.line([p0, p1], fill=color, width=5)
    ax, ay = p1
    d.polygon([(ax, ay), (ax - 22, ay - 13), (ax - 22, ay + 13)], fill=color)
    if label:
        f = font("segoeui.ttf", 24)
        tw = d.textlength(label, font=f)
        d.text(((p0[0] + p1[0]) / 2 - tw / 2, p0[1] - 44), label, font=f, fill=MUTED)


def slide_title():
    img, d = canvas()
    d.text((80, 300), "Local image generation", font=font("segoeuib.ttf", 96), fill=TEXT)
    d.text((80, 420), "ComfyUI  ×  Lemonade Server", font=font("segoeuib.ttf", 96), fill=LEMON)
    d.text((84, 580), "Prompt enhancement · text-to-image · 4x upscale · image editing", font=font("segoeuil.ttf", 40), fill=MUTED)
    d.text((84, 650), "AMD Radeon 8060S  ·  everything on one machine, narration included", font=font("segoeuil.ttf", 40), fill=MUTED)
    return img


def slide_architecture():
    img, d = canvas()
    heading(d, "How it fits together", "ComfyUI is the canvas; Lemonade does the GPU work over an OpenAI-compatible API")
    box(d, (80, 300, 620, 860), "ComfyUI  (CPU)", ["Node graph + UI", "", "Lemonade nodes:", "• Prompt Enhancer (LLM)",
                                                      "• Image Generate", "• Image Edit", "• Upscale", "", "No checkpoints needed"], BLUE)
    arrow(d, (630, 580), (790, 580), "HTTP")
    box(d, (800, 300, 1300, 860), "Lemonade Server", ["127.0.0.1:13305", "", "/v1/chat/completions", "/v1/images/generations",
                                                       "/v1/images/edits", "/v1/images/upscale", "/v1/audio/speech"], LEMON)
    arrow(d, (1310, 580), (1430, 580))
    box(d, (1440, 300, 1840, 520), "sd.cpp · ROCm", ["SD-Turbo, Flux-2-Klein", "Real-ESRGAN"], GREEN, 30, 24)
    box(d, (1440, 545, 1840, 700), "llama.cpp", ["Qwen3-4B-Instruct"], GREEN, 30, 24)
    box(d, (1440, 725, 1840, 860), "Kokoro TTS", ["this narration"], GREEN, 30, 24)
    d.text((1440, 880), "Radeon 8060S (gfx1151)", font=font("segoeui.ttf", 26), fill=MUTED)
    return img


def slide_setup():
    img, d = canvas()
    heading(d, "Setup: four commands", "Windows · PowerShell")
    cmds = [
        ("1", "lemonade pull SD-Turbo-GGUF", "download an image model"),
        ("2", "lemonade config set sdcpp.backend=rocm", "use the ROCm image backend"),
        ("3", ".\\scripts\\setup_comfyui.ps1", "ComfyUI + CPU PyTorch, nodes linked in"),
        ("4", ".\\scripts\\run_comfyui.ps1", "open http://127.0.0.1:8188"),
    ]
    y = 280
    for num, cmd, note in cmds:
        d.rounded_rectangle((80, y, 1840, y + 150), radius=16, fill=PANEL)
        d.ellipse((115, y + 45, 175, y + 105), fill=LEMON)
        d.text((145, y + 75), num, font=font("segoeuib.ttf", 34), fill=BG, anchor="mm")
        d.text((220, y + 22), cmd, font=font("consola.ttf", 46), fill=TEXT)
        d.text((222, y + 88), note, font=font("segoeui.ttf", 30), fill=MUTED)
        y += 180
    return img


def fit(path, size):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    return im


def slide_gallery():
    img, d = canvas()
    heading(d, "Results")
    enhanced = open(os.path.join(BUILD, "enhanced_prompt.txt"), encoding="utf-8").read().strip()
    f_small = font("segoeui.ttf", 26)
    d.text((80, 165), f"Idea:  “{IDEA}”", font=font("segoeuib.ttf", 28), fill=LEMON)
    for i, ln in enumerate(wrap(d, f"LLM prompt:  {enhanced}", f_small, 1760)[:3]):
        d.text((80, 210 + i * 36), ln, font=f_small, fill=MUTED)
    tiles = [
        (latest_output("demo_txt2img"), "Generated · SD-Turbo · 512²"),
        (latest_output("demo_edit_snow"), "Edit · Flux-2-Klein · snowy night"),
        (latest_output("demo_edit_watercolor"), "Edit · Flux-2-Klein · watercolor"),
        (latest_output("demo_upscaled"), "Upscaled · Real-ESRGAN · 2048²"),
    ]
    size, gap = 410, 40
    x = (W - (4 * size + 3 * gap)) // 2
    for path, label in tiles:
        im = fit(path, size)
        img.paste(im, (x, 350))
        tw = d.textlength(label, font=f_small)
        d.text((x + size / 2 - tw / 2, 350 + size + 18), label, font=f_small, fill=TEXT)
        x += size + gap
    return img


def slide_outro():
    img, d = canvas()
    d.text((80, 260), "Idea → prompt → image → upscale → edit", font=font("segoeuib.ttf", 72), fill=TEXT)
    d.text((80, 370), "All local. ComfyUI + Lemonade.", font=font("segoeuib.ttf", 72), fill=LEMON)
    y = 540
    for path, what in [("custom_nodes/comfyui-lemonade", "the four nodes"),
                       ("workflows/*_api.json", "ready-to-run workflows"),
                       ("demo/make_demo.py", "the script that built this video")]:
        d.text((84, y + 36), path, font=font("consola.ttf", 36), fill=TEXT, anchor="ls")
        d.text((800, y + 36), what, font=font("segoeui.ttf", 36), fill=MUTED, anchor="ls")
        y += 60
    return img


SLIDES = {"title": slide_title, "architecture": slide_architecture, "setup": slide_setup,
          "gallery": slide_gallery, "outro": slide_outro}


def stage_slides():
    os.makedirs(os.path.join(BUILD, "slides"), exist_ok=True)
    for sid, kind, _ in SCENES:
        if kind == "slide":
            SLIDES[sid]().save(os.path.join(BUILD, "slides", f"{sid}.png"))
            print(f"slide {sid}")


# ------------------------------------------------------------------ stage: assemble
def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(path, cues):
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(cues, 1):
            f.write(f"{i}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{c['text']}\n\n")


def speed_badge(path, factor):
    img = Image.new("RGBA", (240, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, 239, 63), radius=14, fill=(0, 0, 0, 170))
    d.text((120, 32), f"{factor:.1f}× speed", font=font("segoeuib.ttf", 30), fill=LEMON, anchor="mm")
    img.save(path)


# Units are libass's default 384x288 script space (x5 horizontally, x3.75 vertically at 1080p).
SUB_STYLE = ("FontName=Segoe UI,FontSize=10,PrimaryColour=&H00FFFFFF,BackColour=&H99000000,"
             "BorderStyle=4,Outline=0,Shadow=0,MarginV=8,MarginL=40,MarginR=40")


def stage_assemble():
    sdir = os.path.join(BUILD, "scenes")
    os.makedirs(sdir, exist_ok=True)
    all_cues, clips, offset = [], [], 0.0
    for idx, (sid, kind, _) in enumerate(SCENES):
        audio = os.path.join(BUILD, "audio", f"{sid}.wav")
        cues = json.load(open(os.path.join(BUILD, "audio", f"{sid}.json")))
        target = probe_duration(audio) + TAIL
        out = os.path.join(sdir, f"{idx:02d}_{sid}.mp4")
        srt = f"{idx:02d}_{sid}.srt"
        write_srt(os.path.join(sdir, srt), cues)
        vf_tail = f"subtitles={srt}:force_style='{SUB_STYLE}',fade=t=in:st=0:d=0.4,fade=t=out:st={target - 0.4:.3f}:d=0.4,format=yuv420p"

        if kind == "slide":
            cmd = ["ffmpeg", "-y", "-loop", "1", "-framerate", str(FPS), "-i", os.path.join(BUILD, "slides", f"{sid}.png"),
                   "-i", audio, "-filter_complex",
                   f"[0:v]scale={W}:{H},{vf_tail}[v];[1:a]apad,atrim=0:{target:.3f}[a]",
                   "-map", "[v]", "-map", "[a]", "-t", f"{target:.3f}"]
        else:
            meta = json.load(open(os.path.join(BUILD, f"rec_{sid}.json")))
            v = meta["duration"]
            speed = min(max(v / target, 1.0), 8.0)
            if speed > 1.0 and v / speed > target:
                target = v / speed
            badge = os.path.join(sdir, f"badge_{sid}.png")
            speed_badge(badge, speed)
            pad = max(0.0, target - v / speed) + 1.0
            overlay = f"[s][2:v]overlay=(W-w)/2:40[o];[o]" if speed > 1.05 else "[s]null[o];[o]"
            cmd = ["ffmpeg", "-y", "-ss", f"{meta['trim_start']:.3f}", "-t", f"{v:.3f}", "-i", meta["video"],
                   "-i", audio, "-i", badge, "-filter_complex",
                   f"[0:v]setpts=(PTS-STARTPTS)/{speed:.4f},fps={FPS},scale={W}:{H},tpad=stop_mode=clone:stop_duration={pad:.3f}[s];"
                   f"{overlay}{vf_tail}[v];[1:a]apad,atrim=0:{target:.3f}[a]",
                   "-map", "[v]", "-map", "[a]", "-t", f"{target:.3f}"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-r", str(FPS),
                "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", out]
        run(cmd, cwd=sdir)
        dur = probe_duration(out)
        all_cues += [{"text": c["text"], "start": c["start"] + offset, "end": c["end"] + offset} for c in cues]
        offset += dur
        clips.append(out)
        print(f"scene {sid}: {dur:.1f}s")

    listing = os.path.join(sdir, "concat.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{os.path.basename(c)}'\n" for c in clips)
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt", "-c", "copy",
         "-movflags", "+faststart", OUTPUT_MP4], cwd=sdir)
    write_srt(OUTPUT_MP4[:-4] + ".srt", all_cues)
    print(f"wrote {OUTPUT_MP4} ({probe_duration(OUTPUT_MP4):.1f}s)")


STAGES = {"tts": stage_tts, "record": stage_record, "slides": stage_slides, "assemble": stage_assemble}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", nargs="+", choices=list(STAGES), default=list(STAGES))
    for name in ap.parse_args().stage:
        os.makedirs(BUILD, exist_ok=True)
        STAGES[name]()
