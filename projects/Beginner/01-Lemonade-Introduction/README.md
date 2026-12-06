# Module 1: Introduction to AMD Lemonade Server — narrated Manim course

A narrated video course built with [Manim Community](https://www.manim.community/)
(animation) and `edge-tts` (neural narration). Each lesson is one Manim scene, and the
voice-over is generated from the script in the scene code, so editing the text
regenerates both audio and subtitles.

| # | Lesson | File |
|---|--------|------|
| 1 | Introduction to AMD Lemonade Server | `lesson01.py` |
| 2 | Local vs. cloud-based inference | `lesson02.py` |
| 3 | Lemonade architecture and components | `lesson03.py` |
| 4 | The Lemonade Server REST API | `lesson04.py` |
| 5 | Supported AMD hardware platforms | `lesson05.py` |
| 6 | AMD Ryzen AI architecture | `lesson06.py` |
| 7 | CPU, integrated GPU, and NPU roles | `lesson07.py` |
| 8 | Operating systems and software requirements | `lesson08.py` |
| 9 | Installation and configuration | `lesson09.py` |

## Requirements

* Python 3.10+, `pip install manim edge-tts`
* FFmpeg/ffprobe on `PATH`
* No LaTeX needed (all text uses `Text`).
* Internet access for `edge-tts`. Without it, narration falls back to the offline
  Windows SAPI voice.

## Build

```powershell
python build.py                 # 1080p30, all lessons → output/
python build.py -q l --fps 15   # fast low-res preview
python build.py -q k --fps 60   # 4K60
python build.py --lessons 4     # re-render one lesson, then re-stitch
python build.py --stitch-only   # only reassemble from existing renders
```

`output/` receives:

* `Module1_LessonNN_<title>.mp4` + `.srt`: one video per lesson
* `Module1_Full_Course.mp4`: every lesson, with chapter markers and soft English subtitles
* `Module1_Full_Course.srt`: combined subtitles

Render a single scene directly: `manim -pql lesson03.py Lesson03`.

## Short version (~3 minutes)

`summary.py` (scene `Module1Short`) is a standalone overview of the whole module in about
three minutes. It has its own condensed script and is not cut from the lesson videos.

```powershell
python build.py --short          # → output/Module1_Full_Course_Short.mp4 (+ .srt)
python build.py --short --lang es   # → output/ES/Module1_Full_Course_Short_ES.mp4 (+ .srt)
```

Its Spanish text is the `Module1Short` section of `i18n/es.json`. The Spanish narration is
worded a little more tightly than a literal translation to keep the video near three minutes.

## Course languages (English, Spanish, French)

```powershell
python build.py --lang es fr     # → output/ES/ and output/FR/
python build.py --lang fr --lessons 7   # re-render one French lesson, then re-stitch
```

| Language | Voice | Output |
|---|---|---|
| English | en-US-AndrewNeural | `output/` |
| Spanish (Latin America) | es-MX-JorgeNeural | `output/ES/…`, `Module1_Full_Course_ES.mp4` |
| French | fr-FR-YvesNeural | `output/FR/…`, `Module1_Full_Course_FR.mp4` |

The lesson code is shared by all languages. `T()` labels, narration and code comments
pass through `tr()` in `common.py`, which looks each English string up in
`i18n/<lang>.json`. Missing translations fall back to English and are reported during the
build. Pronunciation rules per language are `PRONOUNCE_ES` / `PRONOUNCE_FR`.

After changing English text in a lesson, refresh the catalogue and translate the new keys:

```powershell
$env:COURSE_EXTRACT="1"; python -m manim render -ql --dry_run lesson03.py Lesson03
# → i18n/_strings/Lesson03.json lists every string; add the new ones to es.json / fr.json
```

The same dry run with `$env:COURSE_LANG="es"` (and `--media_dir media/es`) checks a
translated layout without rendering. Text that leaves the frame or overlaps other text is
listed in `media/layout/<Scene>_ES.txt`.

## End-to-end demo (English, Spanish, French)

`demo.py` is a standalone narrated walkthrough, about 3–4 minutes long, in seven steps:
install → verify → get a model → chat → call the API → build an app → configure.

```powershell
python build.py --demo           # all three languages → output/demo/
python build.py --demo es        # just Spanish
```

| Language | Scene | Voice | Output |
|---|---|---|---|
| English | `DemoEN` | en-US-AndrewNeural | `output/demo/AMD_Lemonade_Server_E2E_Demo_EN.mp4` |
| Spanish (Latin America) | `DemoES` | es-MX-JorgeNeural | `…_Demo_ES.mp4` |
| French | `DemoFR` | fr-FR-YvesNeural | `…_Demo_FR.mp4` |

Each MP4 has the subtitles embedded (and a matching `.srt` beside it). All text lives in the
`S` dictionary in `demo.py`. Commands, URLs and code are the same in every language; only
comments and sample prompts are translated. To add a language, add an `S` entry, a
voice in `VOICES`, pronunciation `RULES`, a `DemoXX` class, and an entry in
`DEMO_LANGS` in `build.py`.

Terminal output and chat answers in the demo are illustrative, not captured from a real run.

## How narration works

`common.py` defines `NarratedScene`. Inside a scene:

```python
with self.voiceover("Lemonade listens on localhost:13305.") as t:
    self.play(FadeIn(box), run_time=t(0.3))   # t(x) = x × narration length
```

* Audio is cached in `media/voice/` (keyed by voice + text), so re-renders are fast.
* Manim's own audio muxing is **not** used: in Manim 0.22 it can silently drop most
  of the soundtrack. Each scene writes a cue sheet (`media/audio_cues/`), and
  `build.py` mixes the narration and muxes it with ffmpeg. It also fails the build if
  any file's audio and video lengths differ. So `manim -p …` previews are silent; use
  `build.py` for files with sound.
* If edge-tts keeps failing, the build stops rather than switching to a different
  voice. Set `COURSE_ALLOW_SAPI=1` to accept the offline Windows voice.
* The block always waits until the narration ends, which keeps picture and voice in sync.
* `PRONOUNCE` in `common.py` maps written terms to spoken forms (e.g. `13305` →
  "one three three zero five", `ROCm` → "rock-M"). Captions keep the written form.
* Change the voice or speed with environment variables, e.g.
  `$env:COURSE_VOICE="en-US-AriaNeural"; $env:COURSE_RATE="-5%"`.
  List voices with `edge-tts --list-voices`.

## Content sources

Facts were checked against the Lemonade project README
(github.com/lemonade-sdk/lemonade) and the docs at lemonade-server.ai/docs (API,
CLI, configuration, install pages), as read in December 2026. Key values: default port
**13305**, base path `/api/v1` (or `/v1`), server daemon `lemond`, CLI `lemonade`,
Windows installer `lemonade.msi`.

Two topics are general AMD material that the Lemonade docs do not cover:

* Ryzen AI chip specs (core counts, CUs, TOPS) in Lesson 6
* The hybrid NPU-prefill / iGPU-decode split in Lesson 7

The Lemonade project moves quickly, so re-check commands and platform tables before
publishing.
