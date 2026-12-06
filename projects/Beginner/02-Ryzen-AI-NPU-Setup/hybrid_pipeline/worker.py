"""Out-of-process stage host: ``python -m hybrid_pipeline.worker spec.json out.json``.

Results go through files, not stdout, because the Vitis AI EP logs heavily to stdout.
"""

from __future__ import annotations

import json
import sys


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2:
        print("usage: python -m hybrid_pipeline.worker <spec.json> <out.json>", file=sys.stderr)
        return 2
    from .onnx_stage import run_onnx_stage

    with open(argv[0], encoding="utf-8") as fh:
        spec = json.load(fh)
    result = run_onnx_stage(spec)
    with open(argv[1], "w", encoding="utf-8") as fh:
        json.dump(result, fh)
    return 0 if result.get("status") != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
