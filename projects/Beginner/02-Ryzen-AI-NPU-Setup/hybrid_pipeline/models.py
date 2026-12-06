"""Download the default models, ImageNet labels and sample images."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from .config import PROJECT_ROOT

ASSETS = [
    # (url, destination relative to project root)
    ("https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet50-v1-12.onnx",
     "models/resnet50-v1-12.onnx"),
    ("https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
     "models/mobilenetv2-12.onnx"),
    ("https://raw.githubusercontent.com/onnx/models/main/validated/vision/classification/synset.txt",
     "models/synset.txt"),
    ("https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg", "assets/images/dog.jpg"),
    ("https://storage.googleapis.com/download.tensorflow.org/example_images/grace_hopper.jpg",
     "assets/images/grace_hopper.jpg"),
    ("https://upload.wikimedia.org/wikipedia/commons/2/26/YellowLabradorLooking_new.jpg",
     "assets/images/labrador.jpg"),
]


def download_all(force: bool = False, log=print) -> list[Path]:
    out = []
    for url, rel in ASSETS:
        dest = PROJECT_ROOT / rel
        if dest.exists() and not force:
            log(f"  have  {rel}")
            out.append(dest)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        log(f"  fetch {rel}")
        req = urllib.request.Request(url, headers={"User-Agent": "hybrid-ai-pipeline/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(dest)
        out.append(dest)
    return out
