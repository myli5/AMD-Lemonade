# Narrated demo video

`ln-rag-demo.mp4`: about 3 min 20 s, 1080p30, narrated with Lemonade's local Kokoro voice, with an embedded English subtitle track (also in `ln-rag-demo.srt`).

Scenes: title → architecture → `cli.py models` → web UI → upload + index a PDF → question → sources → follow-up → Spanish → `cli.py ask --source` → outro.
Everything on screen is the real app running live; nothing is mocked. The terminal scenes run the real CLI and stream its output into a terminal-styled page.

## Regenerate

Needs Lemonade running (chat, embed and `kokoro-v1` models), ffmpeg, and a Python with Playwright (`pip install playwright && playwright install chromium`).

```
.venv\Scripts\python.exe demo_video\make_audio.py WORK\audio           # narration clips from narration.json
<playwright-python> demo_video\record.py WORK\rec WORK\audio path\to\manual.pdf
.venv\Scripts\python.exe demo_video\assemble.py WORK\rec WORK\audio demo_video\ln-rag-demo.mp4
```

The recorder starts its own Streamlit on port 8502 with `COLLECTION=demo_video` and `CHROMA_DIR=WORK\rec\demo_chroma`, so your real index is never touched.
Each scene is held at least as long as its narration. To change the narration, edit `narration.json` (`text` = captions, `speech` = what the voice says, with phonetic spellings) and rerun all three steps.
LLM answers vary between runs, so check `WORK\rec\answers.json`, and keep the narration generic about answer content.
