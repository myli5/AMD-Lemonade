"""Tiny JSON-file registry of uploaded documents and their ingestion status."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class DocumentRegistry:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._docs: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}
        # Jobs interrupted by a restart can't resume.
        for d in self._docs.values():
            if d["status"] in ("queued", "processing"):
                d.update(status="error", message="Interrupted by restart; re-upload the file.")
        self._save()

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._docs, indent=2))
        tmp.replace(self.path)

    def add(self, doc: dict) -> dict:
        with self._lock:
            doc.setdefault("created_at", time.time())
            self._docs[doc["doc_id"]] = doc
            self._save()
            return dict(doc)

    def update(self, doc_id: str, **fields) -> None:
        with self._lock:
            if doc_id in self._docs:
                self._docs[doc_id].update(fields)
                self._save()

    def get(self, doc_id: str) -> dict | None:
        with self._lock:
            d = self._docs.get(doc_id)
            return dict(d) if d else None

    def list(self) -> list[dict]:
        with self._lock:
            return sorted((dict(d) for d in self._docs.values()), key=lambda d: d["created_at"], reverse=True)

    def delete(self, doc_id: str) -> None:
        with self._lock:
            self._docs.pop(doc_id, None)
            self._save()
