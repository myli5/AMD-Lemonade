"""Stage 3: merge the LoRA adapter into the base model and convert it to GGUF for Lemonade (llama.cpp)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .config import PipelineConfig
from .utils import log

LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"


def merge_adapter(cfg: PipelineConfig, adapter_dir: str) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .train import configure_hub_kernels, dtype_kwarg

    configure_hub_kernels(cfg.train.use_hub_kernels)
    merged_dir = cfg.run_dir / "merged"
    log.info("Merging adapter %s into %s", adapter_dir, cfg.model.base)
    # Merge on CPU in fp16 to keep GPU memory free and the result exact enough for GGUF conversion.
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model.base, trust_remote_code=cfg.model.trust_remote_code, **dtype_kwarg(torch.float16))
    model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(str(merged_dir))
    log.info("Merged model saved to %s", merged_dir)
    return merged_dir


def ensure_llama_cpp(cfg: PipelineConfig) -> Path:
    root = Path(cfg.export.llama_cpp_dir)
    script = root / "convert_hf_to_gguf.py"
    if script.exists():
        return root
    if not cfg.export.auto_clone_llama_cpp:
        raise FileNotFoundError(
            f"{script} not found. Clone {LLAMA_CPP_REPO} to {root} or set export.auto_clone_llama_cpp: true")
    root.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("git"):
        log.info("Cloning llama.cpp (shallow) into %s", root)
        subprocess.run(["git", "clone", "--depth", "1", LLAMA_CPP_REPO, str(root)], check=True)
    else:
        _download_llama_cpp_zip(root)
    if not script.exists():
        raise FileNotFoundError(f"llama.cpp fetched but {script} is missing")
    return root


def _download_llama_cpp_zip(root: Path) -> None:
    """Fallback when git isn't installed: fetch the source archive of llama.cpp's default branch."""
    import tempfile
    import urllib.request
    import zipfile

    url = f"{LLAMA_CPP_REPO}/archive/refs/heads/master.zip"
    log.info("git not found; downloading %s", url)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "llama.cpp.zip"
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp)
        top = next(p for p in Path(tmp).iterdir() if p.is_dir() and p.name.startswith("llama.cpp"))
        shutil.move(str(top), str(root))
    log.info("llama.cpp source extracted to %s", root)


def _run(cmd: list[str], env: dict | None = None) -> None:
    log.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


def convert_to_gguf(cfg: PipelineConfig, model_dir: Path, stem: str) -> Path:
    ec = cfg.export
    root = ensure_llama_cpp(cfg)
    gguf_dir = cfg.run_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    out = gguf_dir / f"{stem}-{ec.outtype.upper()}.gguf"

    env = dict(os.environ)
    # Use the repo's own gguf-py so the converter and library versions always match.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str((root / "gguf-py").resolve()), env.get("PYTHONPATH")]))
    _run([sys.executable, str(root / "convert_hf_to_gguf.py"), str(model_dir),
          "--outfile", str(out), "--outtype", ec.outtype], env=env)

    if ec.quantize:
        qbin = ec.quantize_bin or shutil.which("llama-quantize")
        if not qbin:
            raise FileNotFoundError("export.quantize is set but no llama-quantize binary was found (set export.quantize_bin)")
        qout = gguf_dir / f"{stem}-{ec.quantize.upper()}.gguf"
        _run([qbin, str(out), str(qout), ec.quantize])
        out = qout

    log.info("GGUF written: %s (%.1f MB)", out, out.stat().st_size / 1e6)
    return out


def model_stem(cfg: PipelineConfig) -> str:
    return cfg.lemonade.model_name.split(".", 1)[-1]  # user.foo -> foo


def export(cfg: PipelineConfig, train_outputs: dict) -> dict:
    merged = merge_adapter(cfg, train_outputs["adapter_dir"])
    gguf = convert_to_gguf(cfg, merged, model_stem(cfg))
    outputs = {"merged_dir": str(merged), "gguf_path": str(gguf.resolve())}

    if cfg.evaluate.baseline_model == "auto":
        # Convert the untouched base model with identical settings for an apples-to-apples comparison.
        from huggingface_hub import snapshot_download

        base_dir = Path(snapshot_download(cfg.model.base, allow_patterns=[
            "*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "*.py"]))
        base_gguf = convert_to_gguf(cfg, base_dir, model_stem(cfg) + "-base")
        outputs["baseline_gguf_path"] = str(base_gguf.resolve())
    return outputs
