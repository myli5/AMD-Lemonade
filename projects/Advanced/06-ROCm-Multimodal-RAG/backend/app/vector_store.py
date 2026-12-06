"""Qdrant vector database: document-text and image embeddings."""
from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from .config import settings


class VectorStore:
    def __init__(self):
        if settings.qdrant_url:
            self.client = QdrantClient(url=settings.qdrant_url)
            self.mode = f"server ({settings.qdrant_url})"
        else:
            self.client = QdrantClient(path=str(settings.data_dir / "qdrant"))
            self.mode = "embedded"
        self.text = settings.text_collection
        self.images = settings.image_collection

    def _ensure(self, name: str, dim: int) -> None:
        if self.client.collection_exists(name):
            return
        self.client.create_collection(name, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        if settings.qdrant_url:  # payload indexes are a no-op in embedded mode
            self.client.create_payload_index(name, "doc_id", PayloadSchemaType.KEYWORD)

    def upsert(self, name: str, points: list[dict]) -> int:
        if not points:
            return 0
        self._ensure(name, len(points[0]["vector"]))
        structs = [PointStruct(id=str(uuid.uuid4()), vector=p["vector"], payload=p["payload"]) for p in points]
        for i in range(0, len(structs), 256):
            self.client.upsert(name, points=structs[i : i + 256])
        return len(structs)

    def search(self, name: str, vector: list[float], k: int, doc_ids: list[str] | None = None):
        if not self.client.collection_exists(name):
            return []
        flt = Filter(must=[FieldCondition(key="doc_id", match=MatchAny(any=doc_ids))]) if doc_ids else None
        return self.client.query_points(name, query=vector, limit=k, query_filter=flt, with_payload=True).points

    def page_items(self, doc_id: str, page: int) -> list[dict]:
        if not self.client.collection_exists(self.text):
            return []
        flt = Filter(must=[
            FieldCondition(key="doc_id", match=MatchValue(value=doc_id)),
            FieldCondition(key="page", match=MatchValue(value=page)),
        ])
        points, _ = self.client.scroll(self.text, scroll_filter=flt, limit=500, with_payload=True)
        items = [p.payload for p in points]
        return sorted(items, key=lambda p: (p.get("kind", ""), p.get("chunk", 0)))

    def delete_doc(self, doc_id: str) -> None:
        flt = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        for name in (self.text, self.images):
            if self.client.collection_exists(name):
                self.client.delete(name, points_selector=FilterSelector(filter=flt))

    def ping(self) -> dict:
        return {"mode": self.mode, "collections": [c.name for c in self.client.get_collections().collections]}
