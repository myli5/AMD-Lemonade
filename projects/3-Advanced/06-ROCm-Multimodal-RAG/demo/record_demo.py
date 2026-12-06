"""Drive the real Streamlit app with Playwright and record it, logging scene timestamps.

Requires the stack to be running (worker :8765, backend :8080, UI :8501, Lemonade).
Outputs demo/build/: recording.webm, marks.json, slide_*.png
"""
import json
import shutil
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

import slides

HERE = Path(__file__).parent
BUILD = HERE / "build"
UI, API = "http://127.0.0.1:8501", "http://127.0.0.1:8080"
PDF = HERE / "assets" / "helios_annual_report_2026.pdf"
QUESTIONS = json.loads((HERE / "questions.json").read_text())
W, H = 1600, 900


def main():
    BUILD.mkdir(exist_ok=True)
    for d in requests.get(f"{API}/documents").json():  # clean slate
        requests.delete(f"{API}/documents/{d['doc_id']}")
    health = requests.get(f"{API}/health", timeout=30).json()
    assert all(health[k]["ok"] for k in ("rocm_worker", "qdrant", "lemonade")), health

    marks, answers = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        slides.render_all(browser, BUILD, health)

        vid_dir = BUILD / "raw_video"
        shutil.rmtree(vid_dir, ignore_errors=True)
        ctx = browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(vid_dir),
                                  record_video_size={"width": W, "height": H})
        page = ctx.new_page()
        t0 = time.monotonic()

        def mark(name, **extra):
            marks.append({"scene": name, "t": round(time.monotonic() - t0, 2), **extra})
            print(f"{marks[-1]['t']:7.2f}s  {name}")

        page.goto(UI)
        page.get_by_text("ROCm worker").first.wait_for(timeout=60000)
        page.get_by_text("Lemonade").first.wait_for()
        time.sleep(1.5)

        mark("ui")
        time.sleep(5)

        mark("upload")
        page.locator('[data-testid="stFileUploader"] input[type=file]').set_input_files(str(PDF))
        time.sleep(2.5)
        page.get_by_role("button", name="Upload & index").click()
        time.sleep(1)

        mark("processing")
        t_proc = time.monotonic()
        page.get_by_text("Indexed", exact=False).first.wait_for(timeout=600000)
        ingest_s = round(time.monotonic() - t_proc, 1)
        time.sleep(3)

        chat = page.locator('textarea[data-testid="stChatInputTextArea"]')
        for i, q in enumerate(QUESTIONS):
            mark(f"q{i}")
            chat.click()
            chat.press_sequentially(q, delay=28)
            time.sleep(0.6)
            chat.press("Enter")
            t_q = time.monotonic()
            page.wait_for_function(
                "n => document.querySelectorAll('[data-testid=\"stExpander\"]').length >= n", arg=i + 1, timeout=600000)
            latency = round(time.monotonic() - t_q, 1)
            time.sleep(1)
            msg = page.locator('[data-testid="stChatMessage"]').last
            answers.append({"question": q, "answer": msg.inner_text(), "latency_s": latency})
            mark(f"a{i}", latency_s=latency)
            msg.scroll_into_view_if_needed()
            time.sleep(5)  # let the answer be read
            summary = page.locator('[data-testid="stExpander"] summary').last
            summary.click()
            time.sleep(1.5)
            page.mouse.move(W * 0.6, H * 0.5)  # over the chat column, then gently wheel-scroll
            for _ in range(4):
                page.mouse.wheel(0, 110)
                time.sleep(0.9)
            time.sleep(3)
            summary.click()  # collapse again so the next answer starts uncluttered
            time.sleep(0.8)
        mark("end")
        video = page.video.path()
        ctx.close()
        browser.close()

    shutil.move(video, BUILD / "recording.webm")
    shutil.rmtree(vid_dir, ignore_errors=True)
    (BUILD / "marks.json").write_text(json.dumps(
        {"marks": marks, "ingest_s": ingest_s, "answers": answers, "health": health}, indent=2))
    print("ingest", ingest_s, "s; saved", BUILD / "recording.webm")


if __name__ == "__main__":
    main()
