"""Command line entry point: `ftpipe run -c configs/x.yaml` (or `python -m ftpipe ...`)."""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .pipeline import STAGES, run
from .utils import setup_logging


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ftpipe", description="Automated LoRA fine-tuning pipeline for Lemonade Server")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("-c", "--config", required=True, help="pipeline YAML config")
        sp.add_argument("-s", "--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. -s train.epochs=1")

    r = sub.add_parser("run", help="run the pipeline (all stages, resumable)")
    common(r)
    r.add_argument("--from", dest="from_stage", choices=STAGES, help="start at this stage")
    r.add_argument("--to", dest="to_stage", choices=STAGES, help="stop after this stage")
    r.add_argument("--force", action="store_true", help="redo selected stages even if already done")

    for stage in STAGES:
        sp = sub.add_parser(stage, help=f"run only the '{stage}' stage")
        common(sp)
        sp.add_argument("--force", action="store_true")

    st = sub.add_parser("status", help="show stage status for a run")
    common(st)

    sub.add_parser("check", help="check the environment (torch/GPU, Lemonade reachability)").add_argument(
        "-c", "--config", default=None)

    args = p.parse_args(argv)

    if args.cmd == "check":
        return check(args.config)

    cfg = load_config(args.config, args.overrides)
    setup_logging(cfg.run_dir)

    if args.cmd == "status":
        from .utils import RunState

        state = RunState(cfg.run_dir)
        for s in STAGES:
            info = state.data["stages"].get(s, {})
            print(f"{s:<10} {info.get('status', 'pending'):<8} {info.get('updated', '')}")
        return 0

    if args.cmd == "run":
        lo = STAGES.index(args.from_stage) if args.from_stage else 0
        hi = STAGES.index(args.to_stage) + 1 if args.to_stage else len(STAGES)
        stages = STAGES[lo:hi]
    else:
        stages = [args.cmd]

    try:
        state = run(cfg, stages, force=args.force)
    except Exception:
        return 1
    ev = state.outputs("evaluate")
    if ev and "gate" in ev:
        print(json.dumps({k: ev[k] for k in ev if k in ("finetuned", "baseline", "improvement", "gate")}, indent=2))
        print(f"Report: {cfg.run_dir / 'report.md'}")
        return 0 if ev["gate"]["passed"] else 2
    return 0


def check(config_path: str | None) -> int:
    from .config import PipelineConfig

    cfg = load_config(config_path) if config_path else PipelineConfig()
    ok = True
    try:
        import torch

        dev = "cuda/rocm" if torch.cuda.is_available() else "cpu only"
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-"
        hip = getattr(torch.version, "hip", None)
        print(f"[ok]   torch {torch.__version__} ({dev}, device: {name}{', HIP ' + hip if hip else ''})")
    except ImportError:
        print("[warn] torch not installed - needed for train/export stages")
        ok = False
    for mod in ("transformers", "peft", "datasets", "accelerate"):
        try:
            m = __import__(mod)
            print(f"[ok]   {mod} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"[warn] {mod} not installed - pip install -e .[train]")
            ok = False
    from .lemonade import LemonadeClient, LemonadeError

    try:
        c = LemonadeClient(cfg.lemonade.base_url, cfg.lemonade.api_key)
        print(f"[ok]   Lemonade Server at {cfg.lemonade.base_url}{c.prefix}: {c.health_summary()}")
    except LemonadeError as exc:
        print(f"[warn] {exc}")
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
