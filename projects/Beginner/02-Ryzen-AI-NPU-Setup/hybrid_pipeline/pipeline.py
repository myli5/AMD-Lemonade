"""Pipeline orchestrator: NPU vision -> iGPU cross-check/throughput -> Lemonade LLM."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .config import PROJECT_ROOT, resolve_path
from .devices import discover, resolve_stage_python
from .lemonade import LemonadeClient, describe_device, discover_base_url
from .onnx_stage import list_images, run_onnx_stage
from .telemetry import Recorder

STAGES = [
    ("npu", "Vision classify", "NPU", "Vitis AI EP"),
    ("igpu", "Cross-check + batch", "iGPU", "DirectML EP"),
    ("llm", "Reason over results", "LLM", "Lemonade"),
]


class Pipeline:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.strict = bool(cfg["pipeline"].get("strict"))
        tel = cfg["telemetry"]
        self.recorder = Recorder(
            interval_s=max(0.05, tel["interval_ms"] / 1000.0),
            llm_server_names=list(tel.get("llm_server_process_names", [])),
        )
        # Live state polled by the terminal UI.
        self.state: dict[str, Any] = {
            key: {"status": "pending", "detail": ""} for key, *_ in STAGES
        }
        self.llm_text = ""
        self.results: dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    def _images(self) -> list[str]:
        return [str(resolve_path(p)) for p in self.cfg["pipeline"]["images"]]

    def _onnx_spec(self, role: str) -> dict[str, Any]:
        c = self.cfg[role]
        opts = dict(c.get("provider_options") or {})
        for key in ("cache_dir", "config_file", "xclbin"):
            if opts.get(key):
                opts[key] = str(resolve_path(opts[key]))
        return {
            "role": role,
            "model": str(resolve_path(c["model"])),
            "labels": str(resolve_path(c["labels"])) if c.get("labels") else None,
            "providers": list(c["providers"]),
            "fallback_providers": list(c.get("fallback_providers") or []),
            "provider_options": opts,
            "warmup": c.get("warmup", 3),
            "iterations": c.get("iterations", 20),
            "min_run_s": c.get("min_run_s", 3.0),
            "batch_size": c.get("batch_size", 1),
            "top_k": c.get("top_k", 5),
            "images": list_images(self._images()),
            "strict": self.strict,
        }

    def _run_onnx(self, role: str) -> dict[str, Any]:
        spec = self._onnx_spec(role)
        python = resolve_stage_python(self.cfg[role].get("python") or "", spec["providers"][0])
        if not python:
            return run_onnx_stage(spec)
        # Out-of-process: a different interpreter (e.g. the Ryzen AI conda env).
        with tempfile.TemporaryDirectory(prefix=f"hybrid_{role}_") as tmp:
            spec_path, out_path = Path(tmp) / "spec.json", Path(tmp) / "out.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            log_path = Path(tmp) / "worker.log"
            with open(log_path, "w", encoding="utf-8", errors="replace") as log:
                proc = subprocess.Popen(
                    [python, "-m", "hybrid_pipeline.worker", str(spec_path), str(out_path)],
                    cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT,
                )
                self.recorder.register_pid(proc.pid)
                proc.wait()
            if out_path.exists():
                result = json.loads(out_path.read_text(encoding="utf-8"))
            else:
                result = {"role": role, "status": "error",
                          "error": f"worker exited with {proc.returncode} and no result"}
            result["worker_python"] = python
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            tail = log_text.splitlines()[-30:]
            if result.get("status") == "error" and tail:
                result["worker_log_tail"] = tail
            if not result.get("npu_offload") and result.get("on_intended_device"):
                result["npu_offload"] = self._offload(spec, parse_vitisai_log(log_text))
            return result

    @staticmethod
    def _offload(spec: dict[str, Any], parsed: dict[str, Any] | None) -> dict[str, Any] | None:
        """The EP prints operator placement only when it compiles; keep it beside the
        compiled model so cached runs can still report it."""
        opts = spec.get("provider_options") or {}
        if not opts.get("cache_dir"):
            return parsed
        path = Path(opts["cache_dir"]) / (opts.get("cache_key") or "") / "hybrid_offload.json"
        if parsed:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(parsed), encoding="utf-8")
            except OSError:
                pass
            return parsed
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            cached["source"] = "Vitis AI EP log (from the compile that produced the cached model)"
            return cached
        return None

    def _stage(self, key: str, fn) -> dict[str, Any]:
        self.state[key] = {"status": "running", "detail": ""}
        self.recorder.begin(key)
        t0 = time.perf_counter()
        try:
            result = fn()
        except Exception as exc:  # never lose the run's telemetry over one stage
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        wall = time.perf_counter() - t0
        self.recorder.end(key)
        result["wall_s"] = wall
        status = result.get("status", "ok")
        detail = result.get("error") or result.get("reason") or result.get("fallback_reason") or ""
        self.state[key] = {"status": status, "detail": detail, "wall_s": wall}
        return result

    # ------------------------------------------------------------------ stages
    def _llm(self) -> dict[str, Any]:
        c = self.cfg["llm"]
        base = discover_base_url(c.get("base_url") or "auto")
        if base is None:
            msg = f"Lemonade not reachable (configured: {c.get('base_url')}); start it with `lemonade-server serve`"
            return {"status": "error", "error": msg} if self.strict else {"status": "skipped", "reason": msg}
        client = LemonadeClient(base, timeout_s=c.get("timeout_s", 300))
        model, info = client.resolve_model(c.get("model") or "")
        prompt = build_prompt(self.results.get("npu"), self.results.get("igpu"), self.results.get("cross_check"))
        if prompt is None:
            return {"status": "skipped", "reason": "no vision results to reason over"}

        # Load explicitly so model load time is not counted as time-to-first-token.
        backend = client.backend_info(model)
        load_s = None
        if backend is None:
            self.state["llm"]["detail"] = f"loading {model}"
            load_s = client.load(model)
            backend = client.backend_info(model)
        if backend and backend.get("pid"):
            self.recorder.set_llm_pids({int(backend["pid"])})

        messages = [
            {"role": "system", "content": c.get("system_prompt", "")},
            {"role": "user", "content": prompt},
        ]

        def on_token(piece: str) -> None:
            self.llm_text += piece

        gen = client.chat_stream(model, messages, int(c["max_tokens"]), float(c["temperature"]), on_token)
        server = client.stats()
        recipe = (backend or {}).get("recipe") or (info or {}).get("recipe")
        return {
            "status": "ok",
            "base_url": base,
            "model": model,
            "recipe": recipe,
            "device": describe_device(recipe, (backend or {}).get("device")),
            "backend": backend,
            "load_s": load_s,
            "prompt": prompt,
            **gen,
            "server_stats": server,
        }

    # ------------------------------------------------------------------ run
    def run(self, on_baseline=None) -> dict[str, Any]:
        rec = self.recorder
        started = datetime.now(timezone.utc)
        rec.start()
        devices = discover(self.cfg, include_lemonade=self.cfg["llm"]["enabled"])
        if on_baseline:
            on_baseline()
        rec.measure_baseline(float(self.cfg["telemetry"].get("idle_baseline_s", 0)))

        t0 = time.perf_counter()
        for key, *_ in STAGES:
            if not self.cfg[key].get("enabled", True):
                self.state[key] = {"status": "disabled", "detail": ""}
                self.results[key] = {"status": "disabled"}
                continue
            if key == "llm":
                self.results["cross_check"] = cross_check(self.results.get("npu"), self.results.get("igpu"))
                fn = self._llm
            else:
                fn = lambda k=key: self._run_onnx(k)  # noqa: E731
            self.results[key] = self._stage(key, fn)
            if self.strict and self.results[key].get("status") in ("error", "fallback"):
                break
        if "cross_check" not in self.results:
            self.results["cross_check"] = cross_check(self.results.get("npu"), self.results.get("igpu"))
        end_to_end = time.perf_counter() - t0
        time.sleep(rec.interval_s * 2)  # let the sampler catch the tail
        rec.stop()

        for w in rec.windows:
            if w.end is not None and w.name in self.results:
                res = self.results[w.name]
                res["telemetry"] = rec.window_stats(w.start, w.end)
                res["window"] = {"start": w.start, "end": w.end}
                ph = res.get("phases") or {}
                # Sub-windows from the stage's own wall-clock marks: utilisation and
                # power during inference must not be diluted by model compile time.
                for name, a, b in (("compile", "init_start", "init_end"),
                                   ("inference", "infer_start", "infer_end")):
                    if a in ph and b in ph:
                        s, e = rec.wall_to_t(ph[a]), rec.wall_to_t(ph[b])
                        res.setdefault("phase_windows", {})[name] = {"start": s, "end": e}
                        res[f"telemetry_{name}"] = rec.window_stats(s, e)

        return {
            "schema": 1,
            "tool": f"hybrid-ai-pipeline {__version__}",
            "started_utc": started.isoformat(timespec="seconds"),
            "config_source": self.cfg.get("_source"),
            "strict": self.strict,
            "devices": devices,
            "stages": {k: self.results.get(k, {"status": "not_run"}) for k, *_ in STAGES},
            "cross_check": self.results.get("cross_check"),
            "end_to_end_s": end_to_end,
            "telemetry": {
                "interval_s": rec.interval_s,
                "available": rec.available,
                "adapters": rec.adapters,
                "baseline": rec.baseline,
                "samples": rec.samples,
            },
        }


# --------------------------------------------------------------------------- analysis

_STAT_LINE = re.compile(r"stat\.cpp:\d+\]\s+(.*?)\s+(\d+)\s*$")


def parse_vitisai_log(text: str) -> dict[str, Any] | None:
    """Operator placement from the Vitis AI EP log ('[Vitis AI EP] No. of Operators :')."""
    ops: dict[str, int] = {}
    section = None
    for line in text.splitlines():
        if "No. of Operators" in line:
            section, ops = "ops", {}
            continue
        if "No. of Subgraphs" in line:
            section = None
            continue
        if section == "ops":
            m = _STAT_LINE.search(line)
            if m:
                ops[m.group(1).strip()] = int(m.group(2))
    if not ops:
        return None
    total = sum(ops.values())
    npu = sum(v for k, v in ops.items() if k.upper() in ("NPU", "IPU", "AIE"))
    return {
        "source": "Vitis AI EP log",
        "device_nodes": ops,
        "npu_node_fraction": npu / total if total else None,
        "running_on_npu": "Actually running on NPU" in text,
    }


def cross_check(npu: dict | None, igpu: dict | None) -> dict[str, Any] | None:
    """Compare top-1 predictions of the two devices for the same images."""
    if not npu or not igpu or npu.get("status") not in ("ok", "fallback") \
            or igpu.get("status") not in ("ok", "fallback"):
        return None
    a = {p["image"]: p["top"] for p in npu.get("predictions", [])}
    b = {p["image"]: p["top"] for p in igpu.get("predictions", [])}
    rows = []
    for image in a:
        if image not in b or not a[image] or not b[image]:
            continue
        ta, tb = a[image][0], b[image][0]
        rows.append({
            "image": image,
            "npu_top1": ta["label"], "npu_prob": ta["prob"],
            "igpu_top1": tb["label"], "igpu_prob": tb["prob"],
            "agree": ta["index"] == tb["index"],
        })
    if not rows:
        return None
    same_model = npu.get("model") == igpu.get("model")
    return {
        "same_model": same_model,
        "images": len(rows),
        "top1_agreement": sum(r["agree"] for r in rows) / len(rows),
        "rows": rows,
    }


def build_prompt(npu: dict | None, igpu: dict | None, xcheck: dict | None) -> str | None:
    primary = npu if npu and npu.get("predictions") else igpu if igpu and igpu.get("predictions") else None
    if primary is None:
        return None
    device = "NPU" if primary is npu else "iGPU"
    lines = [f"Image classification results from the {device} model "
             f"({Path(primary.get('model', '')).name}, ImageNet classes, top-{len(primary['predictions'][0]['top'])}):"]
    for p in primary["predictions"]:
        top = "; ".join(f"{t['label']} {t['prob']:.1%}" for t in p["top"])
        lines.append(f"- {p['image']}: {top}")
    if xcheck:
        disagreements = [r for r in xcheck["rows"] if not r["agree"]]
        lines.append(
            f"\niGPU cross-check top-1 agreement: {xcheck['top1_agreement']:.0%} over {xcheck['images']} images."
        )
        for r in disagreements:
            lines.append(f"- {r['image']}: NPU says {r['npu_top1']}, iGPU says {r['igpu_top1']}")
    lines.append(
        "\nFor each image, give a one-sentence description of what it most likely shows, "
        "and flag any result that is low-confidence (top-1 below 50%) or where the devices disagree. "
        "Finish with one line summarising overall confidence."
    )
    return "\n".join(lines)


def save_result(result: dict[str, Any], results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = results_dir / f"run-{stamp}.json"
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return path


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use `hybrid-ai run`")
