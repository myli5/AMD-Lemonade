"""Ingestion: send uploads to the ROCm container, store resulting embeddings in Qdrant."""
from __future__ import annotations

import logging

from .config import settings
from .registry import DocumentRegistry
from .vector_store import VectorStore
from .worker_client import WorkerClient

log = logging.getLogger(__name__)

SOURCE_TYPES = {
    ".pdf": "pdf",
    **{e: "image" for e in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")},
    **{e: "video" for e in (".mp4", ".mov", ".avi", ".mkv", ".webm")},
}


def ingest_document(doc_id: str, registry: DocumentRegistry, worker: WorkerClient, store: VectorStore) -> None:
    doc = registry.get(doc_id)
    if not doc:
        return
    counts = {"text": 0, "images": 0}

    def index(result: dict) -> None:
        counts["text"] += store.upsert(store.text, result["text_points"])
        counts["images"] += store.upsert(store.images, result["image_points"])

    common = {"doc_id": doc_id, "filename": doc["filename"], "path": doc["path"], "source_type": doc["source_type"]}
    try:
        registry.update(doc_id, status="processing", progress=0.0, message="Inspecting file")
        info = worker.inspect(doc["path"], doc["source_type"])
        registry.update(doc_id, **info)

        if doc["source_type"] == "pdf":
            pages = info["page_count"]
            for start in range(0, pages, settings.pdf_batch_pages):
                end = min(start + settings.pdf_batch_pages, pages)
                registry.update(doc_id, message=f"Extracting pages {start + 1}-{end} of {pages}")
                index(worker.process(**common, page_start=start, page_end=end))
                registry.update(doc_id, progress=end / pages)
        else:
            registry.update(doc_id, message=f"Analysing {doc['source_type']}")
            index(worker.process(**common))

        registry.update(
            doc_id, status="ready", progress=1.0, chunks=counts["text"], images=counts["images"],
            message=f"Indexed {counts['text']} text chunks and {counts['images']} images",
        )
    except Exception as e:  # surface failure in the UI
        log.exception("Ingestion failed for %s", doc_id)
        registry.update(doc_id, status="error", message=f"{type(e).__name__}: {e}")
