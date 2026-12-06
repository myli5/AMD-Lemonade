"""Re-render the narrated video from a recorded run (output/run.json) without re-running the demo."""
import json
import sys
from pathlib import Path

from lemonade_dmm import video

out = Path(sys.argv[1] if len(sys.argv) > 1 else "output")
run = json.loads((out / "run.json").read_text(encoding="utf-8"))
path = video.build_video(run["scenes"], out, run["models"], scale_gb=run["scale_gb"])
print(f"Video: {path.resolve()}")
