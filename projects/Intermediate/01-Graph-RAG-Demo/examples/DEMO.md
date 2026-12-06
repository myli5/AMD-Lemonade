# Demo kit

Reproduces the three headline results. Run from the project root with Lemonade and Neo4j running.

| # | Shows | Run | Uses |
|---|---|---|---|
| 1 | **Ingestion**: sample docs → entities, relations, communities, with timings | `python examples/demo_ingest.py --reset` | `data/sample/*.md` (3 docs) |
| 2 | **Answers**: mode routing, citations, first-token latency, expected-term check | `python examples/demo_ask.py` | `examples/demo_questions.json` |
| 3 | **Web API**: background ingest with progress, file-type rejection, streamed chat + subgraph | `python cli.py serve`, then `python examples/demo_api.py` | `data/upload_demo/` |

`--reset` **wipes the Neo4j database**. Leave it off to keep existing data (unchanged documents are skipped).

## Sample files

```
data/sample/                        Demo 1 corpus (history of radioactivity)
  radioactivity_pioneers.md         Becquerel, Marie & Pierre Curie, Nobel prizes
  rutherford_and_the_atom.md        Rutherford, Geiger-Marsden, Bohr, Chadwick
  the_curie_legacy.md               Irène & Frédéric Joliot-Curie, Ève Curie, curium
data/upload_demo/                   Demo 3 uploads: one file per supported reader
  lise_meitner_fission.txt          plain text: Meitner, Hahn, Frisch and nuclear fission
  lawrence_cyclotron.html           web page: Ernest Lawrence, the cyclotron, Berkeley Radiation Laboratory
                                    (nav, styles and scripts are stripped; headings and paragraphs are kept)
  chien_shiung_wu.pdf               PDF: Wu, Columbia, the parity experiment
                                    (regenerate: python examples/make_sample_pdf.py)
  nobel_laureates.csv               CSV: 16 laureates 1903-1957 (year, prize, laureate, country, known for)
  unsupported_notes.rtf             rejected on purpose: HTTP 400 "unsupported file type"
```

The documents share people, places and prizes on purpose (Curie ↔ Joliot-Curie, Rutherford ↔ Bohr ↔ Chadwick,
Hahn ↔ Meitner, Lawrence ↔ Seaborg ↔ Berkeley ↔ Wu, Wu ↔ Lee & Yang). The CSV links all of them through their
Nobel prizes. That way entities merge across files and the graph has cross-document paths and communities.

## Expected numbers (Bonsai-8B-gguf, 1-bit, local)

| Metric | Typical |
|---|---|
| Demo 1: 3 docs / 5 chunks | ~45–50 entities, ~45–50 relations, 7–8 communities, ~3 min |
| Demo 2: retrieval / first token / full answer | local & global: ~0.1 s / ~2–4 s / ~5–8 s; cypher: ~5 s / ~7 s / ~9 s |
| Demo 3: 4 uploads / 6 chunks | ~2.5 min, +~40 entities, +~50 relations; `.rtf` → HTTP 400 |

Counts vary slightly between runs because extraction samples at temperature 0.1. `demo_ask.py` flags
answers missing their expected terms as `CHECK`. With a 1-bit model, expect an occasional miss or an
uncited claim. A larger `CHAT_MODEL` in `.env` improves both without code changes.

## Narrated demo video

`examples/record_demo.py` records a voice-narrated walkthrough of the web UI:
`demo_video/lemonade_graphrag_demo.mp4` (about 3 min, **4K UHD 3840×2160, 30 fps**), with subtitles embedded and
also saved as `.srt`. Edge lays the page out at 1920×1080 and renders it at 2× device pixels. Frames come straight
from Edge's screencast, so text and the graph are rendered natively in 4K, not upscaled. Use `--scale 1` for 1080p.

* **Voice:** Kokoro TTS served by Lemonade (`kokoro-v1`, voice `af_heart`), so no cloud services are used.
  Install it once with `lemonade pull kokoro-v1`, or from Lemonade's model manager.
* **Video:** Playwright drives the real UI in Microsoft Edge with a visible cursor. Every answer is generated live.
* **Honest editing:** silent extraction time is cut, and the cut is marked on screen ("⏩ N s of processing skipped").
  If the small model's Cypher query finds nothing and the assistant falls back to graph search, the narration
  for that scene switches to say so.

```powershell
.\.venv\Scripts\pip install playwright                   # drives the installed Microsoft Edge; no browser download
.\.venv\Scripts\python examples\record_demo.py            # RESETS Neo4j, ingests data/sample, records in 4K
.\.venv\Scripts\python examples\record_demo.py --scale 1  # 1920x1080 instead
.\.venv\Scripts\python examples\record_demo.py --voice am_michael   # other Kokoro voices: bf_emma, am_adam, ...
```
Also requires ffmpeg on PATH; it encodes the final H.264 video. A 4K take captures about 2,500 frames, roughly 1 GB
of temporary JPEGs, which are deleted afterwards (keep them with `--keep-frames`). Edit `NARRATION` in the script to
change what is said. Clips are cached per text and voice.

## In the web UI

After Demo 3, open http://127.0.0.1:8080:
- Ask *"How did Niels Bohr build on Rutherford's work?"*: the answer streams with `[S#]` citations, and the Graph tab shows the subgraph used.
- Ingest tab: drop `data/upload_demo/unsupported_notes.rtf` to see the rejection, or any supported file to see the progress bar.
- Graph tab: type `Marie Curie`, pick 2 hops, then click a node for its description, sources and communities.
