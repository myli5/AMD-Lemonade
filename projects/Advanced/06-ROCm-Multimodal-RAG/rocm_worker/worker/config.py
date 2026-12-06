"""Runtime configuration for the ROCm worker (all values overridable via env vars)."""
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()

# Models (downloaded from Hugging Face on first use, cached in HF_HOME)
TEXT_EMBED_MODEL = os.getenv("TEXT_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TEXT_QUERY_PREFIX = os.getenv(
    "TEXT_QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)
CLIP_MODEL = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
CAPTION_MODEL = os.getenv("CAPTION_MODEL", "Salesforce/blip-image-captioning-base")
OCR_LANGS = [s.strip() for s in os.getenv("OCR_LANGS", "en").split(",") if s.strip()]

# Extraction tuning
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
MIN_PAGE_TEXT = int(os.getenv("MIN_PAGE_TEXT", "50"))  # fewer chars => treat page as scanned, OCR it
MIN_IMAGE_SIDE = int(os.getenv("MIN_IMAGE_SIDE", "120"))  # skip icons / logos
VECTOR_FIGURE_MIN_DRAWINGS = int(os.getenv("VECTOR_FIGURE_MIN_DRAWINGS", "40"))
FIGURE_OCR = os.getenv("FIGURE_OCR", "true").lower() in ("1", "true", "yes")
# Figures whose OCR text is at least this long are described by that text instead of the auto-caption
OCR_TRUST_CHARS = int(os.getenv("OCR_TRUST_CHARS", "30"))
OCR_MAX_SIDE = int(os.getenv("OCR_MAX_SIDE", "2000"))

# Video
VIDEO_FRAME_INTERVAL = float(os.getenv("VIDEO_FRAME_INTERVAL", "5"))  # seconds
VIDEO_MAX_FRAMES = int(os.getenv("VIDEO_MAX_FRAMES", "120"))

WARMUP = os.getenv("WARMUP", "false").lower() in ("1", "true", "yes")


def resolve_data_path(rel_path: str) -> Path:
    """Resolve a path relative to DATA_DIR, refusing anything that escapes it."""
    p = (DATA_DIR / rel_path).resolve()
    if p != DATA_DIR and DATA_DIR not in p.parents:
        raise ValueError(f"Path escapes data dir: {rel_path}")
    return p


def asset_dir(doc_id: str) -> Path:
    d = DATA_DIR / "assets" / doc_id
    d.mkdir(parents=True, exist_ok=True)
    return d
