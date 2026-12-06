"""HTML title / architecture / GPU / outro slides, rendered to 1920x1080 PNGs with Playwright."""
from __future__ import annotations

import html
from pathlib import Path

CSS = """
* { box-sizing: border-box; margin: 0; }
body { width: 1920px; height: 1080px; background: radial-gradient(ellipse at 30% 20%, #16233a 0%, #0a0f1a 70%);
       color: #e8edf5; font-family: 'Segoe UI', system-ui, sans-serif; display: flex; flex-direction: column;
       justify-content: center; padding: 0 140px; }
h1 { font-size: 92px; font-weight: 700; letter-spacing: -1px; }
h2 { font-size: 54px; font-weight: 600; margin-bottom: 40px; }
.accent { color: #f5d547; }
.sub { font-size: 38px; color: #9fb0c8; margin-top: 28px; line-height: 1.4; }
.tag { align-self: flex-start; font-size: 26px; color: #0a0f1a; background: #f5d547; border-radius: 8px;
       padding: 6px 16px; margin-bottom: 36px; font-weight: 600; }
.stack { display: flex; flex-direction: column; gap: 14px; align-items: center; }
.box { width: 1300px; border-radius: 16px; padding: 18px 28px; text-align: center; background: #121a2a;
       border: 2px solid #26344d; }
.box b { font-size: 34px; display: block; } .box span { font-size: 24px; color: #9fb0c8; }
.row { display: flex; gap: 20px; width: 1300px; } .row .box { width: 50%; }
.arrow { font-size: 28px; color: #5b6b85; line-height: 1; }
.db { border-color: #2f7d5b; background: #0f1f19; } .gpu { border-color: #f5d547; }
.kv { display: grid; grid-template-columns: 420px 1fr; gap: 18px 30px; font-size: 38px; }
.kv div:nth-child(odd) { color: #9fb0c8; } .ok { color: #5fd38d; }
.mono { font-family: Consolas, monospace; }
"""


def _page(body: str) -> str:
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"


def title() -> str:
    return _page("""
      <div class='tag'>Demo</div>
      <h1>Local <span class='accent'>Multimodal AI</span><br>on AMD Ryzen AI</h1>
      <div class='sub'>Chat with PDFs, images and video. Fully local on a Radeon 8060S GPU.<br>
      Streamlit · FastAPI · LangGraph · ROCm · Lemonade · Qdrant</div>""")


def architecture() -> str:
    def box(t, s, cls=""):
        return f"<div class='box {cls}'><b>{t}</b><span>{s}</span></div>"
    a = "<div class='arrow'>↓</div>"
    return _page(f"""
      <div class='stack'>
        {box('Streamlit Interface', 'PDF · Images · Video · Questions')}{a}
        {box('FastAPI + LangGraph', 'Agent orchestration and tool selection')}{a}
        <div class='row'>{box('ROCm worker', 'PyTorch · OCR · Vision · Embeddings')}
                         {box('Lemonade', 'Local LLM · Reasoning · Tool calling')}</div>{a}
        {box('Qdrant Vector Database', 'Document and image embeddings', 'db')}{a}
        {box('AMD Radeon 8060S GPU', 'ROCm · gfx1151', 'gpu')}
      </div>""")


def gpu(health: dict) -> str:
    w, lm = health.get("rocm_worker", {}), health.get("lemonade", {})
    rows = [
        ("GPU", w.get("name", "?")),
        ("Architecture", w.get("arch", "?")),
        ("GPU memory", f"{w.get('total_memory_gb', '?')} GB"),
        ("PyTorch", f"{w.get('torch', '?')}"),
        ("Worker models", ", ".join(w.get("loaded_models", []))),
        ("Lemonade LLM", lm.get("model", "?")),
        ("Qdrant", health.get("qdrant", {}).get("mode", "?")),
    ]
    cells = "".join(f"<div>{html.escape(k)}</div><div class='mono'>{html.escape(str(v))}</div>" for k, v in rows)
    return _page(f"<h2><span class='ok'>●</span> System check: <span class='accent'>GET /health</span></h2><div class='kv'>{cells}</div>")


def outro() -> str:
    return _page("""
      <h1>Upload → <span class='accent'>Extract</span> → Embed → Ask</h1>
      <div class='sub'>Text, tables, charts and scanned pages, indexed on the GPU,<br>
      answered by a local LLM agent with citations and tool calls.<br><br>
      <span class='accent'>No cloud. One AMD Ryzen AI machine.</span></div>""")


def render_all(browser, out_dir: Path, health: dict) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    page = browser.new_page(viewport={"width": 1920, "height": 1080})
    paths = {}
    for name, doc in (("title", title()), ("arch", architecture()), ("gpu", gpu(health)), ("outro", outro())):
        page.set_content(doc)
        paths[name] = out_dir / f"slide_{name}.png"
        page.screenshot(path=str(paths[name]))
    page.close()
    return paths
