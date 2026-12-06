# Multilingual Podcast Generator (Lemonade + FFmpeg)

Turns a topic (optionally grounded in a text file or web page) into a finished two-host podcast
episode in one or more languages. Everything runs locally:

| Stage | Tool |
|---|---|
| Outline → dialogue script → translation | **Lemonade Server** chat model (e.g. `Bonsai-8B-gguf`, `Qwen3-4B-GGUF`) |
| Voices for both hosts | **Lemonade Server** `kokoro-v1` text-to-speech (`/audio/speech`) |
| Stitching, music bed with ducking, loudness (-16 LUFS), chapters, MP3/M4A | **FFmpeg** |

No Python packages are needed; it uses only the standard library.

## Requirements

- Python 3.10+
- [Lemonade Server](https://lemonade-server.ai) running, with a chat model and `kokoro-v1` downloaded:
  `lemonade-server pull kokoro-v1`
- FFmpeg on `PATH` (`winget install Gyan.FFmpeg`)

The tool finds Lemonade on `localhost:13305` or `localhost:8000`. If it runs somewhere else, set
`--base-url` or `LEMONADE_BASE_URL`.

## Usage

```powershell
# 3-minute episode in English, Spanish and Japanese, with a synthesized music bed
python -m podcast_gen "Why honeybees dance" -l en,es,ja -m 3 --music builtin

# Ground it in a source, use your own hosts and music, output M4A with chapters
python -m podcast_gen "This week's AI news" --source notes.txt --hosts "Maya,Leo" `
    -l en,fr,pt --music bed.mp3 -f m4a

# Write each language from scratch instead of translating the first one
python -m podcast_gen "Street food around the world" -l es,it,hi --mode native

# Review and edit the scripts first, then render them
python -m podcast_gen "Black holes" -l en,zh --script-only
python -m podcast_gen --from-script output\<run>\script_en.json output\<run>\script_zh.json

python -m podcast_gen --list-languages     # languages and default voices
python -m podcast_gen --list-voices        # all Kokoro voices
python -m podcast_gen "..." --voices es:ef_dora,em_santa   # override voices per language
```

### Output (`output/<timestamp>-<topic>/`)

- `podcast_<lang>.mp3`: the mastered episode, with ID3 title, artist and language tags and one chapter per segment
- `podcast_<lang>.srt`: subtitles with speaker names, timed from the real clip lengths
- `script_<lang>.md`: a readable transcript
- `script_<lang>.json`: an editable script you can pass back with `--from-script`
- `.cache/`: TTS clips cached by text and voice, so re-rendering after small edits is fast

## How it works

1. **Outline.** The LLM plans 3–8 segments sized to `--minutes` (about 150 words per minute) and picks a title.
2. **Dialogue.** Each segment is written separately. The model gets the outline and the last few lines
   so far, which keeps long episodes coherent even on small local models. Replies are parsed leniently:
   `A:`, `Alex:`, `**Alex:**`, full-width colons, and stage directions like `(laughs)` are stripped.
3. **Localization.** In `translate` mode the first language's script is translated in numbered batches.
   If a batch comes back with lines missing, it is retried one line at a time.
4. **Voices.** Each turn is sent to Kokoro, split at sentence boundaries if it is long, and converted to
   16-bit mono PCM. The turns are then joined with natural gaps: shorter for the same speaker, longer
   on a speaker change, longest between segments.
5. **Mastering.** FFmpeg adds the optional music bed (fade-in intro and outro, side-chain ducked under
   the voices), runs `loudnorm`, writes the chapters and encodes the file.

## Languages

`en`, `en-gb`, `es`, `fr`, `hi`, `it`, `ja`, `pt` (Brazilian), `zh` (Mandarin). Kokoro has only one
French voice, so the two French hosts use the same voice at different speeds.

**Check these by ear: `ja`, `zh`, `hi`.** In testing, Lemonade's Kokoro took 2–3× longer to read
Japanese and Chinese text than the same content in English or Spanish. That suggests its
text-to-phoneme step for those languages may not be right. Listen to a sample before you publish.

## Validating a run

```powershell
python -m podcast_gen.validate output\<run>
```

It checks each language and prints PASS, WARN or FAIL. It also writes `validation.json` and exits with
code 1 on any FAIL, so it can run in CI.

| Check | What it catches |
|---|---|
| files | missing episode, `.srt` or `.md` |
| script | empty lines, or only one host speaking |
| writing system | text in the wrong script, e.g. romaji or English left in `ja`/`zh`/`hi` |
| translated | lines left identical to the source language |
| chapters / language tag | metadata missing from the episode |
| loudness | not at about −16 LUFS, or peaks close to clipping |
| subtitles | cue count ≠ line count, cues out of order or past the end |
| length vs others | one language much longer or shorter than the median, a sign the voice isn't pronouncing that language properly |
| asr *(optional)* | transcribes the first 60 s with Whisper and compares it with the script (character error rate) |

The asr check needs Lemonade running and a transcription model:
`lemonade-server pull Whisper-Small` (0.5 GB), or `Whisper-Large-v3-Turbo` (1.6 GB), which is
more accurate for `ja`, `zh` and `hi`. Use `--no-asr` to skip it.

## Demo video

```powershell
python demo\make_demo.py                     # writes demo\demo.mp4 (about 3 minutes)
python demo\make_demo.py --topic "Coffee" --languages en,fr,pt
```

The script runs every step for real. It starts Lemonade Server if it isn't running and checks
`lemonade status`, lists the languages, generates an episode, validates it, and plays the opening of
each language version. It records the terminal output and renders it as terminal frames with FFmpeg.
Kokoro narrates each scene, and the playback scenes show a waveform with live subtitles.
Intermediate files go in `demo\build\` and the generated episode in `demo\run\`.

## Tests

```powershell
python -m unittest tests.test_script
```
