# ln-ml — a local ML demo on Lemonade Server

A narrated explainer of **sentence embeddings and semantic search**, plus a narrated walkthrough of the
notebooks that build it. Every model runs on your own machine through
[Lemonade Server](https://lemonade-server.ai). The videos are plain slides (Pillow + matplotlib) put together
by ffmpeg, so no animation library is needed.

| Step | What happens | Served by Lemonade |
|---|---|---|
| 1 | 24 sentences (animals / space / cooking / sports) + a query are embedded | `nomic-embed-text-v1-GGUF` (768-d) |
| 2 | PCA (numpy SVD) projects them to 2-D; cosine similarity ranks the nearest neighbours | — |
| 3 | A local LLM writes the voice-over from the real results | `Qwen3-4B-GGUF` |
| 4 | Each line is voiced | `kokoro-v1` TTS |
| 5 | Title art is generated | `SD-Turbo-GGUF` |
| 6 | Slides are drawn and timed to the audio, then encoded with ffmpeg | — |

## Run

```powershell
pip install -r requirements.txt          # ffmpeg must be on PATH
python main.py                            # -> demo/embedding_explainer.mp4
python main.py --query "Bake bread with a crunchy crust" -p
python main.py --no-llm --no-tts          # built-in script, silent (still needs embeddings)
python main.py --render-only              # re-render build/story.json without calling the models
```

## Notebooks + narrated walkthrough

`notebooks/` walks through the project in order. Each notebook runs on its own and imports the modules from
the project root.

| Notebook | Covers |
|---|---|
| `01_setup_lemonade` | health check, installed models, the four models this project needs |
| `02_embeddings` | dataset, nomic embeddings, cosine similarity heatmap |
| `03_pca_and_search` | PCA from an SVD, 2-D plot with the query, semantic search ranking |
| `04_llm_narration` | chat with Qwen3-4B, generating the narration JSON |
| `05_voice_tts` | Kokoro TTS, WAV duration, waveform |
| `06_images_and_video` | SD-Turbo title art, how slides + audio become clips, running `main.py` |

```powershell
python tour.py            # run every notebook, then build demo/ln-ml_walkthrough.mp4
python tour.py --no-exec  # reuse saved notebook outputs (fast re-render)
```

`tour.py` takes every cell whose metadata has a `"tour": {"narration": ...}` entry and shows its real code and
output. Kokoro speaks the narration. The walkthrough has a project map, a slide per notebook and cell, and a
resources slide, and the explainer video is appended at the end. To change what the video shows or says, edit
the cell metadata in the notebook (in Jupyter: *View → Cell metadata*). Only changed lines are voiced again.

## Configuration (env vars)

| Variable | Default |
|---|---|
| `LEMONADE_BASE_URL` | `http://localhost:13305/api/v1` |
| `LEMONADE_CHAT_MODEL` | `Qwen3-4B-GGUF` |
| `LEMONADE_EMBED_MODEL` | `nomic-embed-text-v1-GGUF` |
| `LEMONADE_TTS_MODEL` / `LEMONADE_TTS_VOICE` | `kokoro-v1` / `af_heart` |
| `LEMONADE_IMAGE_MODEL` | `SD-Turbo-GGUF` |

## Files

- `lemonade.py`: a small stdlib-only client for the OpenAI-compatible API (chat, embeddings, speech, images, health)
- `build_story.py`: the dataset, embeddings → PCA → nearest neighbours, LLM narration (falls back to a built-in script), TTS → `build/story.json`
- `slides.py`: draws every slide (Pillow, with Pygments for code)
- `video.py`: turns slides + narration into clips with ffmpeg and joins them
- `explainer.py`: the embedding explainer video, from `story.json`
- `main.py`: a single CLI for the explainer
- `notebooks/`: the six-part walkthrough (saved with outputs)
- `tour.py`: the narrated notebook walkthrough video
