# ComfyUI image generation with Lemonade

ComfyUI custom nodes that send image work to a local [Lemonade Server](https://lemonade-server.ai)
through its OpenAI-compatible API. Lemonade runs the models on the GPU
(stable-diffusion.cpp / TheNoise backends), so ComfyUI itself runs on CPU PyTorch and needs no checkpoints.

| Node | Lemonade endpoint | What it does |
|---|---|---|
| **Lemonade Image Generate** | `POST /api/v1/images/generations` | Text â†’ image (SD-Turbo, SDXL, Z-Image, Flux-2-Klein, Qwen-Imageâ€¦) |
| **Lemonade Image Edit** | `POST /api/v1/images/edits` | Image(s) + prompt (+ optional mask) â†’ image (edit models such as Flux-2-Klein) |
| **Lemonade Upscale** | `POST /api/v1/images/upscale` | ESRGAN upscaling (RealESRGAN-x4plus, Remacriâ€¦) |
| **Lemonade Prompt Enhancer (LLM)** | `POST /api/v1/chat/completions` | A local LLM turns a short idea into a detailed diffusion prompt |

Model dropdowns are filled from the server's model list at ComfyUI startup (downloaded models first).
Models that are not downloaded yet are fetched by Lemonade on first use.

## Setup (Windows)

```powershell
# 1. Lemonade Server running on http://127.0.0.1:13305, with an image model
lemonade pull SD-Turbo-GGUF
lemonade config set sdcpp.backend=rocm   # AMD GPUs: see Troubleshooting

# 2. ComfyUI + CPU PyTorch in .venv, nodes linked into ComfyUI/custom_nodes
.\scripts\setup_comfyui.ps1

# 3. Start ComfyUI and open http://127.0.0.1:8188, search the node menu for "Lemonade"
.\scripts\run_comfyui.ps1
```

To use the nodes in an existing ComfyUI, copy or link `custom_nodes/comfyui-lemonade` into its
`custom_nodes` folder. They have no dependencies beyond what ComfyUI already ships.

## Workflows

`workflows/*_api.json` are API-format workflows. Drag one onto the ComfyUI canvas, or queue it from a terminal:

```powershell
.\.venv\Scripts\python.exe scripts\run_workflow.py workflows\lemonade_txt2img_api.json --set "1.idea=a castle in the clouds"
.\.venv\Scripts\python.exe scripts\run_workflow.py workflows\lemonade_txt2img_upscale_api.json --set 1.seed=123
```

- `lemonade_txt2img_api.json`: Prompt Enhancer (Qwen3-4B-Instruct) â†’ Image Generate (SD-Turbo-GGUF) â†’ Save
- `lemonade_txt2img_upscale_api.json`: Image Generate â†’ Upscale 4x (RealESRGAN-x4plus) â†’ Save
- `lemonade_edit_api.json`: Load `ComfyUI/input/bookshop.png` â†’ Image Edit (Flux-2-Klein-4B) â†’ Save

Images land in `ComfyUI/output/`.

## Demo video

`demo/ComfyUI-Lemonade-demo.mp4` (3:37, 1080p, with `.srt` subtitles) is a narrated end-to-end walkthrough.
`demo/make_demo.py` rebuilds it from scratch, fully local: Kokoro TTS via Lemonade for the narration,
Playwright + Edge recording the ComfyUI UI while the workflows run live, ffmpeg for assembly.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright      # once; uses the installed Edge
.\.venv\Scripts\python.exe demo\make_demo.py               # stages: tts record slides assemble
```

Needs Lemonade and ComfyUI running, `kokoro-v1` plus the workflow models pulled, and ffmpeg on PATH.
Edit the `SCENES` list to change the narration.

## Settings

| Env var | Default | |
|---|---|---|
| `LEMONADE_BASE_URL` | `http://127.0.0.1:13305` | Default for each node's `server_url` input |
| `LEMONADE_API_KEY` | (none) | Sent as a Bearer token when set |
| `LEMONADE_TIMEOUT` | `900` | Seconds per image request (first use includes the model load) |

Sensible sampler values: Turbo models `steps 1â€“4, cfg 1.0`; SD-1.5/SDXL `steps 20â€“30, cfg 5â€“7`.
`steps 0` / `cfg 0` mean "use the model's own default".

## Troubleshooting

- **`sd-server failed to start`** â€“ On a Radeon 8060S (Strix Halo) the Vulkan sd-cpp backend exits right
  after loading. Install and select ROCm: `lemonade backends install sd-cpp:rocm` then
  `lemonade config set sdcpp.backend=rocm`.
- **`generate_image returned no results`** â€“ Another model (usually the LLM, which reserves a large
  KV cache) holds the GPU memory. The Prompt Enhancer unloads its LLM afterwards (`unload_after`), and the
  image nodes unload all models and retry once when they hit this error.
- **`sd-server request failed` on Image Edit with a mask** â€“ Lemonade 2026.49's sd-cpp backend fails every
  masked edit (tested with Flux-2-Klein-4B and SD-Turbo; the backend reports "generate_image returned no
  results"). Unmasked edits work. Leave the mask input disconnected and describe the region in the prompt instead.
- **Model missing from a dropdown** â€“ The list is read when ComfyUI starts; restart ComfyUI after
  pulling a model, or after starting Lemonade if it was down (a built-in fallback list is shown then).
