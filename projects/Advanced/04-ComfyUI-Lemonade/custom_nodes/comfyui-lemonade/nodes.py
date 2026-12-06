"""ComfyUI nodes that run image generation on a local Lemonade Server."""

from __future__ import annotations

import io
import json

import numpy as np
import torch
from PIL import Image

from . import lemonade_client as lc

CATEGORY = "Lemonade"
MAX_SEED = 2**31 - 1

# Model lists are read from the server when ComfyUI starts; restart ComfyUI (or
# click "Refresh" after restarting Lemonade) to see newly pulled models.
IMAGE_MODELS = lc.models_with_label(
    "image", exclude=("upscaling", "video"),
    fallback=["SD-Turbo-GGUF", "SD-Turbo", "SDXL-Turbo", "SD-1.5", "SDXL-Base-1.0", "Z-Image-Turbo",
              "Flux-2-Klein-4B"],
)
EDIT_MODELS = lc.models_with_label("edit", fallback=["Flux-2-Klein-4B", "Flux-2-Klein-9B-GGUF"])
UPSCALE_MODELS = lc.models_with_label(
    "upscaling", fallback=["RealESRGAN-x4plus", "RealESRGAN-x4plus-anime"],
)


def _llm_models() -> list[str]:
    # Non-thinking instruct models answer fastest and cleanest for prompt rewriting.
    preferred = ["Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-GGUF", "Qwen3-0.6B-GGUF"]
    ids = lc.models_with_label("chat", fallback=preferred)
    return [m for m in preferred if m in ids] + [m for m in ids if m not in preferred]


LLM_MODELS = _llm_models()


# ---------------------------------------------------------------- conversions
def png_to_tensor(png_list: list[bytes]) -> torch.Tensor:
    """PNG bytes -> ComfyUI IMAGE tensor [B, H, W, 3] float32 in 0..1."""
    arrays = []
    for b in png_list:
        img = Image.open(io.BytesIO(b)).convert("RGB")
        arrays.append(np.asarray(img, dtype=np.float32) / 255.0)
    h, w = arrays[0].shape[:2]
    # Keep the batch rectangular even if the backend returned mixed sizes.
    arrays = [a if a.shape[:2] == (h, w) else
              np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS),
                         dtype=np.float32) / 255.0
              for a in arrays]
    return torch.from_numpy(np.stack(arrays))


def tensor_to_png(t: torch.Tensor) -> bytes:
    """One image [H, W, C] (or mask [H, W]) in 0..1 -> PNG bytes."""
    arr = (t.detach().cpu().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _server_input():
    return ("STRING", {"default": lc.DEFAULT_URL, "tooltip": "Lemonade Server base URL"})


# ---------------------------------------------------------------- nodes
class LemonadeImageGenerate:
    """Text-to-image on Lemonade Server (sd.cpp / TheNoise backends)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "a cozy cabin in a snowy forest at dusk, warm light, photo"}),
                "model": (IMAGE_MODELS, {"default": IMAGE_MODELS[0]}),
                "width": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 4, "min": 0, "max": 150,
                                  "tooltip": "0 = the model's own default. Turbo models: 1-4, SD-1.5/SDXL: 20-30."}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1,
                                        "tooltip": "0 = the model's own default. Turbo models want ~1.0."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
            },
            "optional": {"server_url": _server_input()},
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "generation_info")
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, prompt, model, width, height, steps, cfg_scale, seed, batch_size, server_url=lc.DEFAULT_URL):
        pngs, info = lc.generate(server_url, model, prompt, width, height, steps, cfg_scale, seed, batch_size)
        return (png_to_tensor(pngs), json.dumps(info, indent=2))


class LemonadeImageEdit:
    """Image + prompt (+ optional mask) -> image, for edit-capable models such as Flux-2-Klein."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": "make it a watercolor painting"}),
                "model": (EDIT_MODELS, {"default": EDIT_MODELS[0]}),
                "width": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 64, "tooltip": "0 = source size"}),
                "height": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 64, "tooltip": "0 = source size"}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 150, "tooltip": "0 = model default"}),
                "cfg_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "0 = model default"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "White (1.0) areas are edited, black kept. "
                                             "Not working on Lemonade's sd-cpp backend as of 2026.49."}),
                "server_url": _server_input(),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, prompt, model, width, height, steps, cfg_scale, seed, mask=None, server_url=lc.DEFAULT_URL):
        refs = [tensor_to_png(img) for img in image]  # a batch becomes multiple reference images
        mask_png = tensor_to_png(mask[0]) if mask is not None else None
        try:
            pngs = lc.edit(server_url, model, prompt, refs, mask_png, width, height, steps, cfg_scale, seed)
        except lc.LemonadeError as e:
            if mask_png is None:
                raise
            raise lc.LemonadeError(f"{e} -- masked edits fail on Lemonade's sd-cpp backend (2026.49); "
                                   "disconnect the mask to edit the whole image.") from None
        return (png_to_tensor(pngs),)


class LemonadeUpscale:
    """Upscale every image of a batch with an ESRGAN-style model on Lemonade."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (UPSCALE_MODELS, {"default": UPSCALE_MODELS[0]}),
                "upscale_factor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 8.0, "step": 0.5,
                                             "tooltip": "0 = model's native factor (TheNoise models only accept other values)"}),
            },
            "optional": {"server_url": _server_input()},
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, model, upscale_factor, server_url=lc.DEFAULT_URL):
        pngs = [lc.upscale(server_url, model, tensor_to_png(img), upscale_factor) for img in image]
        return (png_to_tensor(pngs),)


ENHANCE_SYSTEM = (
    "You write prompts for a text-to-image diffusion model. Rewrite the user's idea as ONE vivid, "
    "concrete prompt of at most 60 words: subject, setting, composition, lighting, style, camera/medium "
    "details. Comma-separated phrases. Output only the prompt, no preamble, no quotes."
)


class LemonadePromptEnhancer:
    """Expand a short idea into a detailed diffusion prompt with a local LLM on Lemonade."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "idea": ("STRING", {"multiline": True, "default": "a fox in the snow"}),
                "model": (LLM_MODELS, {"default": LLM_MODELS[0]}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 300, "min": 16, "max": 4096}),
                "seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED}),
                "unload_after": ("BOOLEAN", {"default": True,
                                             "tooltip": "Unload the LLM afterwards so the image model has the GPU memory"}),
            },
            "optional": {
                "system_prompt": ("STRING", {"multiline": True, "default": ENHANCE_SYSTEM}),
                "server_url": _server_input(),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, idea, model, temperature, max_tokens, seed, unload_after=True, system_prompt=ENHANCE_SYSTEM,
            server_url=lc.DEFAULT_URL):
        text = lc.chat(server_url, model, system_prompt, idea, temperature, max_tokens, seed)
        if unload_after:
            try:
                lc.unload(server_url, model)
            except lc.LemonadeError:
                pass
        return (text or idea,)


NODE_CLASS_MAPPINGS = {
    "LemonadeImageGenerate": LemonadeImageGenerate,
    "LemonadeImageEdit": LemonadeImageEdit,
    "LemonadeUpscale": LemonadeUpscale,
    "LemonadePromptEnhancer": LemonadePromptEnhancer,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LemonadeImageGenerate": "Lemonade Image Generate",
    "LemonadeImageEdit": "Lemonade Image Edit",
    "LemonadeUpscale": "Lemonade Upscale",
    "LemonadePromptEnhancer": "Lemonade Prompt Enhancer (LLM)",
}
