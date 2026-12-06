"""Extraction pipelines: PDF (text, tables, images, charts), single images and video.

Each pipeline returns points ready for Qdrant:
  text_points  -> text-embedding vectors (chunks, tables, OCR, figure descriptions)
  image_points -> CLIP vectors (images, chart renders, video frames)
"""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

from . import config
from .models import caption_images, clip_images, embed_texts, ocr_image


# --------------------------------------------------------------------------- helpers
def chunk_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for p in paragraphs:
        if len(p) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            step = max(size - overlap, 1)
            chunks.extend(p[i : i + size] for i in range(0, len(p), step))
            continue
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p if overlap else p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def table_to_markdown(rows: list[list]) -> str:
    rows = [[("" if c is None else str(c)).replace("\n", " ").strip() for c in r] for r in rows if r]
    rows = [r for r in rows if any(r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _render_page(page, dpi: int) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def _rel(path: Path) -> str:
    return path.resolve().relative_to(config.DATA_DIR).as_posix()


def build_points(text_items: list[dict], figures: list[tuple[Path, dict]]) -> dict:
    """Run vision models on figures, then embed every text item."""
    image_points: list[dict] = []
    if figures:
        images = [Image.open(p).convert("RGB") for p, _ in figures]
        captions = caption_images(images)
        vectors = clip_images(images)
        ocrs = [ocr_image(im) if config.FIGURE_OCR else "" for im in images]
        for (path, meta), cap, vec, ocr in zip(figures, captions, vectors, ocrs):
            payload = {**meta, "asset": _rel(path), "caption": cap, "ocr_text": ocr[:2000]}
            where = f"page {meta['page']}" if meta.get("page") else f"{meta.get('timestamp', 0):.0f}s"
            # Small captioners hallucinate the content of charts and scans ("a graph of flu patients").
            # When OCR finds real text, that text describes the figure; the caption is kept only in the payload.
            if len(ocr) >= config.OCR_TRUST_CHARS:
                label = ocr.split("\n")[0][:160]
                desc = f"[{meta['kind']} at {where}] Text in image: {ocr}"
            else:
                label = cap
                desc = f"[{meta['kind']} at {where}] {cap}" + (f"\nText in image: {ocr}" if ocr else "")
            image_points.append({"vector": vec, "payload": {**payload, "content": label}})
            text_items.append({**payload, "kind": f"{meta['kind']}_description", "content": desc})

    vectors = embed_texts([t["content"] for t in text_items])
    text_points = [{"vector": v, "payload": t} for v, t in zip(vectors, text_items)]
    return {"text_points": text_points, "image_points": image_points}


# --------------------------------------------------------------------------- inspect
def inspect(path: Path, source_type: str) -> dict:
    if source_type == "pdf":
        import pymupdf as fitz

        with fitz.open(path) as doc:
            return {"page_count": doc.page_count}
    if source_type == "video":
        import cv2

        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        return {"duration_s": round(frames / fps, 1)}
    return {"page_count": 1}


# --------------------------------------------------------------------------- PDF
def process_pdf(path: Path, doc_id: str, filename: str, page_start: int = 0, page_end: int | None = None) -> dict:
    import pymupdf as fitz

    assets = config.asset_dir(doc_id)
    text_items: list[dict] = []
    figures: list[tuple[Path, dict]] = []

    with fitz.open(path) as doc:
        end = min(page_end or doc.page_count, doc.page_count)
        for pno in range(page_start, end):
            page = doc[pno]
            base = {"doc_id": doc_id, "filename": filename, "source_type": "pdf", "page": pno + 1}

            # 1) Text layer, or OCR if the page is scanned
            text, kind = page.get_text("text").strip(), "text"
            if len(text) < config.MIN_PAGE_TEXT:
                ocr_text = ocr_image(_render_page(page, dpi=200))
                if len(ocr_text) > len(text):
                    text, kind = ocr_text, "ocr"
            for i, chunk in enumerate(chunk_text(text)):
                text_items.append({**base, "kind": kind, "chunk": i, "content": chunk})

            # 2) Tables -> markdown
            try:
                tables = page.find_tables().tables
            except Exception:
                tables = []
            for t_i, table in enumerate(tables):
                md = table_to_markdown(table.extract())
                if md:
                    text_items.append({**base, "kind": "table", "chunk": t_i, "content": md})

            # 3) Embedded raster images (photos, raster charts)
            page_images = page.get_images(full=True)
            for info in page_images:
                xref = info[0]
                out = assets / f"img_{xref}.png"
                if out.exists():  # same image already extracted from an earlier page
                    continue
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.colorspace is None or pix.width < config.MIN_IMAGE_SIDE or pix.height < config.MIN_IMAGE_SIDE:
                        continue
                    if pix.colorspace.n > 3:  # CMYK etc.
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    pix.save(str(out))
                except Exception:
                    continue
                figures.append((out, {**base, "kind": "image"}))

            # 4) Vector graphics (most charts) -> render the page as a figure
            if not page_images and not tables:
                try:
                    n_drawings = len(page.get_drawings())
                except Exception:
                    n_drawings = 0
                if n_drawings >= config.VECTOR_FIGURE_MIN_DRAWINGS:
                    out = assets / f"page_{pno + 1}.png"
                    _render_page(page, dpi=150).save(out)
                    figures.append((out, {**base, "kind": "chart"}))

    return build_points(text_items, figures)


# --------------------------------------------------------------------------- image
def process_image(path: Path, doc_id: str, filename: str) -> dict:
    base = {"doc_id": doc_id, "filename": filename, "source_type": "image", "page": 1, "kind": "image"}
    return build_points([], [(path, base)])


# --------------------------------------------------------------------------- video
def process_video(path: Path, doc_id: str, filename: str) -> dict:
    import cv2

    assets = config.asset_dir(doc_id)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {filename}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    interval = config.VIDEO_FRAME_INTERVAL
    if duration > 0:
        interval = max(interval, duration / config.VIDEO_MAX_FRAMES)

    base = {"doc_id": doc_id, "filename": filename, "source_type": "video"}
    figures: list[tuple[Path, dict]] = []
    t = 0.0
    while t <= max(duration, 0):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        out = assets / f"frame_{int(t):06d}.png"
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(out)
        figures.append((out, {**base, "kind": "video_frame", "timestamp": round(t, 1)}))
        t += interval
    cap.release()

    summary = {
        **base,
        "kind": "video_summary",
        "content": f"Video '{filename}', duration {duration:.0f} seconds, {len(figures)} frames sampled.",
    }
    return build_points([summary], figures)
