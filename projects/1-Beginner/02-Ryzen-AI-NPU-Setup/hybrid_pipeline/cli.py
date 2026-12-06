"""Command line: `hybrid-ai devices | models | run | report`."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.table import Table

from .config import load_config, resolve_path

console = Console()


def cmd_devices(args, cfg) -> int:
    from .devices import discover

    info = discover(cfg)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    t = Table(title="Hybrid pipeline: device discovery", show_header=False)
    t.add_column(style="bold")
    t.add_column()
    t.add_row("Host / OS", f"{info['host']} · {info['os']}")
    t.add_row("CPU", info["cpu"])
    t.add_row("GPU(s)", ", ".join(info["gpus"]) or "n/a")
    t.add_row("NPU (PnP)", ", ".join(info["npus"]) or "not reported")
    t.add_row("Ryzen AI SW", info["ryzen_ai_install"] or "[yellow]not found (set RYZEN_AI_INSTALLATION_PATH)[/]")
    for role, o in info["onnxruntime"].items():
        provs = o.get("providers") or []
        mark = lambda p: f"[green]{p}[/]" if p in provs else f"[dim]{p} ✕[/]"  # noqa: E731
        t.add_row(f"onnxruntime ({role})",
                  f"{o.get('version', o.get('error', '?'))} · {o['python']}\n"
                  + "  ".join(mark(p) for p in ("VitisAIExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")))
    lem = info["lemonade"]
    if lem["reachable"]:
        models = "\n".join(f"{m['id']}{'  [green]loaded[/]' if m.get('loaded') else ''}  [dim]({m['device']})[/]"
                           for m in lem["models"][:12])
        version = f" v{lem['version']}" if lem.get("version") else ""
        t.add_row("Lemonade", f"[green]reachable[/]{version} {lem['base_url']}\n"
                              f"[dim]chat models:[/]\n{models or 'none downloaded'}")
    else:
        t.add_row("Lemonade", f"[yellow]not reachable[/] at {lem['base_url']} (start it with `lemonade-server serve`)")

    from .telemetry import Recorder
    import time

    rec = Recorder(interval_s=0.25)
    rec.start()
    time.sleep(1.2)
    rec.stop()
    s = rec.latest()
    avail = [k for k, v in rec.available.items() if v]
    t.add_row("Telemetry", ", ".join(avail) or "none")
    t.add_row("Adapters", ", ".join(f"{role}={luid}" for luid, role in rec.adapters.items() if role != "other") or "n/a")
    if s.get("platform_w") is not None or s.get("package_w") is not None:
        t.add_row("Power now", f"platform {s.get('platform_w', 0):.1f} W · package {s.get('package_w', 0):.1f} W")
    console.print(t)
    return 0


def cmd_models(args, cfg) -> int:
    from .models import download_all

    console.print("[bold]Downloading models, labels and sample images[/]")
    download_all(force=args.force, log=console.print)
    return 0


def _apply_overrides(cfg, args) -> None:
    if args.images:
        cfg["pipeline"]["images"] = args.images
    if args.strict:
        cfg["pipeline"]["strict"] = True
    if args.no_npu:
        cfg["npu"]["enabled"] = False
    if args.no_igpu:
        cfg["igpu"]["enabled"] = False
    if args.no_llm:
        cfg["llm"]["enabled"] = False
    if args.iterations:
        cfg["npu"]["iterations"] = cfg["igpu"]["iterations"] = args.iterations
    if args.llm_model:
        cfg["llm"]["model"] = args.llm_model
    if args.lemonade_url:
        cfg["llm"]["base_url"] = args.lemonade_url
    if args.npu_python:
        cfg["npu"]["python"] = args.npu_python
    if args.igpu_python:
        cfg["igpu"]["python"] = args.igpu_python


def cmd_run(args, cfg) -> int:
    from .display import live_view, summary
    from .pipeline import Pipeline, save_result
    from .report import write_report

    _apply_overrides(cfg, args)
    p = Pipeline(cfg)
    if args.plain:
        result = p.run()
    else:
        with Live(get_renderable=lambda: live_view(p), console=console, refresh_per_second=6, transient=True):
            result = p.run()
    console.print(summary(result))

    out_dir = resolve_path(cfg["pipeline"]["results_dir"])
    json_path = save_result(result, out_dir)
    html_path = write_report(result, json_path.with_suffix(".html"))
    console.print(f"\n[bold]Results[/] {json_path}\n[bold]Report[/]  {html_path}")
    if args.open:
        webbrowser.open(html_path.resolve().as_uri())
    statuses = [s.get("status") for s in result["stages"].values()]
    if "error" in statuses or (cfg["pipeline"]["strict"] and "fallback" in statuses):
        return 1
    return 0


def cmd_report(args, cfg) -> int:
    from .report import write_report

    src = Path(args.result)
    result = json.loads(src.read_text(encoding="utf-8"))
    out = write_report(result, Path(args.out) if args.out else src.with_suffix(".html"))
    console.print(f"Report written: {out}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hybrid-ai", description="AMD Ryzen AI hybrid NPU + iGPU pipeline")
    ap.add_argument("-c", "--config", help="TOML config (default: configs/default.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("devices", help="detect NPU/iGPU, ONNX Runtime EPs, Lemonade and telemetry")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_devices)

    m = sub.add_parser("models", help="download default ONNX models, labels and sample images")
    m.add_argument("--force", action="store_true")
    m.set_defaults(fn=cmd_models)

    r = sub.add_parser("run", help="run the pipeline and write JSON + HTML report")
    r.add_argument("--images", nargs="+", help="image files or folders")
    r.add_argument("--iterations", type=int, help="timed iterations for both ONNX stages")
    r.add_argument("--strict", action="store_true", help="fail instead of falling back to another device")
    r.add_argument("--no-npu", action="store_true")
    r.add_argument("--no-igpu", action="store_true")
    r.add_argument("--no-llm", action="store_true")
    r.add_argument("--llm-model", help="Lemonade model id")
    r.add_argument("--lemonade-url", help="e.g. http://localhost:8000/api/v1")
    r.add_argument("--npu-python", help="interpreter for the NPU stage (Ryzen AI conda env)")
    r.add_argument("--igpu-python", help="interpreter for the iGPU stage (env with onnxruntime-directml)")
    r.add_argument("--plain", action="store_true", help="no live view")
    r.add_argument("--open", action="store_true", help="open the HTML report when done")
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report", help="re-render the HTML report from a results JSON")
    rp.add_argument("result")
    rp.add_argument("--out")
    rp.add_argument("--open", action="store_true")
    rp.set_defaults(fn=cmd_report)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    return args.fn(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
