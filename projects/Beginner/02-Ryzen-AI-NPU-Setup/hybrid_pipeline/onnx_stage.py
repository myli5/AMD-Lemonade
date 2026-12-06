"""ONNX Runtime image-classification stage, used for both the NPU and the iGPU.

``run_onnx_stage(spec)`` is self-contained and JSON-in/JSON-out so it can run in
this process or in a worker interpreter (see ``worker.py``). That matters on Ryzen
AI: the Vitis AI EP lives in the Ryzen AI conda env's own onnxruntime build, which
may not include DirectML, so the two stages can run in different interpreters.
"""

from __future__ import annotations

import glob
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .stats import latency_stats

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PATH_OPTION_KEYS = {"cache_dir", "config_file", "xclbin"}


class StageError(RuntimeError):
    pass


# --------------------------------------------------------------------------- helpers

def load_labels(path: str | None) -> list[str]:
    if not path or not Path(path).exists():
        return []
    labels = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        # synset.txt: "n01440764 tench, Tinca tinca" -> "tench"
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[0].startswith("n") and parts[0][1:].isdigit():
            line = parts[1]
        labels.append(line.split(",")[0].strip())
    return labels


def input_layout(shape: list[Any]) -> tuple[str, int, int, int | None]:
    """Return (layout, height, width, fixed_batch) from an ONNX input shape."""
    dims = list(shape) + [None] * (4 - len(shape))

    def as_int(v, default):
        return v if isinstance(v, int) and v > 0 else default

    fixed_batch = dims[0] if isinstance(dims[0], int) and dims[0] > 0 else None
    if as_int(dims[1], 0) in (1, 3):
        return "NCHW", as_int(dims[2], 224), as_int(dims[3], 224), fixed_batch
    if as_int(dims[3], 0) in (1, 3):
        return "NHWC", as_int(dims[1], 224), as_int(dims[2], 224), fixed_batch
    return "NCHW", 224, 224, fixed_batch


def preprocess(path: str, layout: str, height: int, width: int, dtype: str) -> np.ndarray:
    """Standard ImageNet preprocessing: resize (keep aspect), center crop, normalise."""
    img = Image.open(path).convert("RGB")
    scale = 256 / 224
    short = int(round(min(height, width) * scale))
    w, h = img.size
    if w < h:
        new_w, new_h = short, int(round(h * short / w))
    else:
        new_w, new_h = int(round(w * short / h)), short
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left, top = (new_w - width) // 2, (new_h - height) // 2
    img = img.crop((left, top, left + width, top + height))
    arr = np.asarray(img, dtype=np.float32)  # HWC, 0..255
    if dtype in ("tensor(uint8)",):
        out = arr.astype(np.uint8)
    else:
        out = (arr / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        out = out.astype(np.float16 if dtype == "tensor(float16)" else np.float32)
    if layout == "NCHW":
        out = out.transpose(2, 0, 1)
    return out


def to_probabilities(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    already = np.all(x >= 0) and np.allclose(x.sum(axis=-1), 1.0, atol=1e-2)
    if already:
        return x
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def top_k(probs: np.ndarray, labels: list[str], k: int) -> list[dict[str, Any]]:
    offset = 1 if labels and probs.shape[-1] == len(labels) + 1 else 0  # TF "background" class
    idx = np.argsort(probs)[::-1][:k]
    out = []
    for i in idx:
        li = int(i) - offset
        label = labels[li] if 0 <= li < len(labels) else f"class_{int(i)}"
        out.append({"index": int(i), "label": label, "prob": float(probs[i])})
    return out


def list_images(paths: list[str]) -> list[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    out: list[str] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            out += sorted(str(f) for f in path.iterdir() if f.suffix.lower() in exts)
        elif path.exists():
            out.append(str(path))
        else:
            out += sorted(glob.glob(p))
    return out


def vitisai_offload_report(cache_dir: str | None, cache_key: str | None) -> dict[str, Any] | None:
    """Parse the Vitis AI EP compile report to show how many ops really run on the NPU."""
    if not cache_dir:
        return None
    # Ryzen AI 1.9+: context.json lists each accelerator partition's nodes, and
    # original_graph_nodes.json the whole graph. Present for cached runs too.
    if cache_key:
        ctx_path = Path(cache_dir) / cache_key / "context.json"
        orig_path = Path(cache_dir) / cache_key / "original_graph_nodes.json"
        if ctx_path.exists() and orig_path.exists():
            try:
                ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
                total = len(json.loads(orig_path.read_text(encoding="utf-8")))
                per_dev: dict[str, int] = {}
                for part in ctx.get("metaDef", []):
                    dev = part.get("device", "?")
                    per_dev[dev] = per_dev.get(dev, 0) + len(part.get("nodes", []))
                on_npu = sum(per_dev.values())
                if total:
                    per_dev["CPU"] = max(0, total - on_npu)
                    return {
                        "source": "Vitis AI EP cache (context.json)",
                        "device_nodes": per_dev,
                        "npu_node_fraction": on_npu / total,
                        "partitions": len(ctx.get("metaDef", [])),
                    }
            except (OSError, ValueError, TypeError):
                pass
    candidates = []
    if cache_key:
        candidates.append(Path(cache_dir) / cache_key / "vitisai_ep_report.json")
    candidates += list(Path(cache_dir).glob("*/vitisai_ep_report.json"))
    for path in candidates:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            stats = {d.get("name"): d.get("nodeNum") for d in data.get("deviceStat", []) if isinstance(d, dict)}
            total = stats.get("all") or sum(v for k, v in stats.items() if isinstance(v, int))
            npu = sum(v for k, v in stats.items() if k and k.upper() in ("NPU", "IPU", "DPU", "AIE") and isinstance(v, int))
            return {
                "report": str(path),
                "device_nodes": stats,
                "npu_node_fraction": (npu / total) if total else None,
            }
    return None


# --------------------------------------------------------------------------- stage

def _resolve_providers(ort, spec: dict[str, Any]) -> tuple[list[Any], str | None]:
    available = ort.get_available_providers()
    wanted = [p for p in spec["providers"] if p in available]
    if wanted:
        opts = dict(spec.get("provider_options") or {})
        for key in PATH_OPTION_KEYS & opts.keys():
            if opts[key]:
                opts[key] = str(Path(opts[key]).resolve())
                if key == "cache_dir":
                    Path(opts[key]).mkdir(parents=True, exist_ok=True)
        if not opts.get("config_file"):
            opts.pop("config_file", None)
        primary = wanted[0]
        # ORT provider options are a string->string map.
        providers: list[Any] = [(primary, {k: str(v) for k, v in opts.items()})] if opts else [primary]
        providers += [p for p in wanted[1:]]
        if "CPUExecutionProvider" not in wanted:
            providers.append("CPUExecutionProvider")  # for ops the accelerator EP rejects
        return providers, None
    reason = (
        f"none of {spec['providers']} available in this onnxruntime build "
        f"(available: {available})"
    )
    if spec.get("strict"):
        raise StageError(reason)
    fallback = [p for p in spec.get("fallback_providers", []) if p in available]
    if not fallback:
        raise StageError(reason + "; no fallback provider available either")
    return fallback, reason


def run_onnx_stage(spec: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "role": spec["role"],
        "pid": os.getpid(),
        "model": spec["model"],
        "providers_requested": spec["providers"],
    }
    try:
        import onnxruntime as ort
    except ImportError as exc:
        result.update(status="error", error=f"onnxruntime not importable: {exc}")
        return result
    result["onnxruntime_version"] = ort.__version__

    try:
        if not Path(spec["model"]).exists():
            raise StageError(f"model not found: {spec['model']} (run `hybrid-ai models`)")
        images = list_images(spec["images"])
        if not images:
            raise StageError(f"no images found in {spec['images']}")
        labels = load_labels(spec.get("labels"))
        providers, fallback_reason = _resolve_providers(ort, spec)

        so = ort.SessionOptions()
        if any((p[0] if isinstance(p, tuple) else p) == "DmlExecutionProvider" for p in providers):
            so.enable_mem_pattern = False  # required by DirectML EP
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Wall-clock phase marks (epoch seconds) so the orchestrator can cut telemetry
        # into "compile" and "inference" windows even when this runs in another process.
        phases: dict[str, float] = {"init_start": time.time()}
        result["phases"] = phases
        t = time.perf_counter()
        session = ort.InferenceSession(spec["model"], sess_options=so, providers=providers)
        result["session_init_s"] = time.perf_counter() - t
        phases["init_end"] = time.time()
        active = session.get_providers()
        result["providers_active"] = active
        result["fallback_reason"] = fallback_reason
        intended = spec["providers"][0]
        result["on_intended_device"] = bool(active) and active[0] == intended
        if intended == "VitisAIExecutionProvider" and result["on_intended_device"]:
            opts = spec.get("provider_options") or {}
            result["npu_offload"] = vitisai_offload_report(
                str(Path(opts["cache_dir"]).resolve()) if opts.get("cache_dir") else None,
                opts.get("cache_key"),
            )

        inp = session.get_inputs()[0]
        layout, height, width, fixed_batch = input_layout(inp.shape)
        batch = fixed_batch or max(1, int(spec.get("batch_size", 1)))
        result["input"] = {
            "name": inp.name, "shape": [str(d) for d in inp.shape], "dtype": inp.type,
            "layout": layout, "height": height, "width": width,
        }
        result["batch_size"] = batch

        # Preprocess (CPU), timed per image.
        tensors, pre_ms = [], []
        for path in images:
            t = time.perf_counter()
            tensors.append(preprocess(path, layout, height, width, inp.type))
            pre_ms.append((time.perf_counter() - t) * 1000)
        result["preprocess"] = latency_stats(pre_ms)

        # Inference: images are grouped into batches (padded by repetition).
        warmup, iters = int(spec.get("warmup", 3)), int(spec.get("iterations", 20))
        # Keep each batch busy for at least min_run_s so 200 ms telemetry sampling
        # actually sees the accelerator working (a 6 ms model x 20 runs is invisible).
        min_run_s = float(spec.get("min_run_s", 0))
        latencies: list[float] = []
        first_batch_ms = None
        outputs_per_image: list[np.ndarray] = []
        batches = list(range(0, len(tensors), batch))
        phases["infer_start"] = time.time()
        for start in batches:
            chunk = tensors[start:start + batch]
            real = len(chunk)
            while len(chunk) < batch:
                chunk.append(chunk[len(chunk) % real])
            feed = {inp.name: np.stack(chunk)}
            t = time.perf_counter()
            out = session.run(None, feed)[0]
            if first_batch_ms is None:
                first_batch_ms = (time.perf_counter() - t) * 1000
            for _ in range(max(0, warmup - 1)):
                session.run(None, feed)
            budget_end = time.perf_counter() + min_run_s / len(batches)
            n = 0
            while n < iters or time.perf_counter() < budget_end:
                t = time.perf_counter()
                session.run(None, feed)
                latencies.append((time.perf_counter() - t) * 1000)
                n += 1
            outputs_per_image += [out[i] for i in range(real)]
        phases["infer_end"] = time.time()
        result["first_run_ms"] = first_batch_ms
        result["latency"] = latency_stats(latencies)
        mean_ms = result["latency"].get("mean_ms")
        result["throughput_ips"] = (batch * 1000.0 / mean_ms) if mean_ms else None

        t = time.perf_counter()
        k = int(spec.get("top_k", 5))
        predictions = []
        for path, logits in zip(images, outputs_per_image):
            probs = to_probabilities(np.asarray(logits).reshape(-1))
            predictions.append({"image": Path(path).name, "path": path, "top": top_k(probs, labels, k)})
        result["postprocess_ms"] = (time.perf_counter() - t) * 1000
        result["predictions"] = predictions
        result["status"] = "ok" if result["on_intended_device"] else "fallback"
    except StageError as exc:
        result.update(status="error", error=str(exc))
    except Exception as exc:  # report, don't crash the orchestrator
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    return result
