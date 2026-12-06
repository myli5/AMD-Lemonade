"""Ingestion: documents -> chunks -> (LLM) entities & relations -> Neo4j, with embeddings."""
from __future__ import annotations

import hashlib
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from .config import settings
from .llm import Lemonade
from .store import GraphStore, entity_key

log = logging.getLogger(__name__)
Progress = Callable[[str, float], None]

SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".csv", ".json", ".html", ".htm", ".rst"}

ENTITY_TYPES = ["Person", "Organization", "Location", "Event", "Concept", "Element", "Award", "Work",
                "Date", "Technology", "Product", "Other"]

EXTRACT_SYSTEM = """Extract a knowledge graph from the TEXT.
entities: the important people, organizations, places, events, concepts, substances, awards and works.
  Use full names, never pronouns. description: what the TEXT says about it, max 15 words.
relations: facts linking two entities. relation is UPPER_SNAKE_CASE, e.g. WORKED_AT, DISCOVERED, MARRIED_TO,
  CHILD_OF, RECEIVED, FOUNDED, BORN_IN, LOCATED_IN, PART_OF. source and target are entity names.
  description: the fact in max 12 words. strength: 1-10, how central the fact is to the TEXT.
Only facts stated in the TEXT."""

# llama.cpp compiles this schema into a grammar, so even small/quantized models return well-formed output.
# maxLength bounds every string so a small model can't loop inside one value until max_tokens.
_NAME = {"type": "string", "minLength": 1, "maxLength": 80}
_DESC = {"type": "string", "maxLength": 140}
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {"type": "array", "maxItems": 18, "items": {
            "type": "object",
            "properties": {"name": _NAME, "type": {"type": "string", "enum": ENTITY_TYPES}, "description": _DESC},
            "required": ["name", "type", "description"]}},
        "relations": {"type": "array", "maxItems": 22, "items": {
            "type": "object",
            "properties": {"source": _NAME, "relation": {"type": "string", "minLength": 2, "maxLength": 40},
                           "target": _NAME, "description": _DESC,
                           "strength": {"type": "integer", "minimum": 1, "maximum": 10}},
            "required": ["source", "relation", "target", "description", "strength"]}},
    },
    "required": ["entities", "relations"],
}


# ---------------------------------------------------------------- reading & chunking
def read_file(path: Path) -> str:
    return read_bytes(path.name, path.read_bytes())


def read_bytes(filename: str, data: bytes) -> str:
    """Turns an uploaded/on-disk file into plain text for chunking (shared by CLI and web upload)."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        import io

        from pypdf import PdfReader

        return "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    text = data.decode("utf-8-sig", errors="ignore")
    if suffix in {".html", ".htm"}:
        text = re.sub(r"<(script|style|nav|footer)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
        text = re.sub(r"</(p|h[1-6]|li|section|article|aside|div|tr)>", "\n\n", text, flags=re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        import html

        text = html.unescape(text)
    elif suffix == ".csv":
        # one self-describing paragraph per row, so every chunk keeps the column names
        import csv
        import io

        rows = list(csv.DictReader(io.StringIO(text)))
        text = "\n\n".join("; ".join(f"{k}: {v}" for k, v in row.items() if k and v) for row in rows)
    return text


def chunk_text(text: str, size: int = settings.chunk_size, overlap: int = settings.chunk_overlap) -> list[str]:
    """Paragraph/sentence-aware chunking with character overlap."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    pieces: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            pieces.append(para)
        else:  # split long paragraphs on sentence boundaries
            pieces.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip())

    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        while len(piece) > size:  # pathological: no sentence breaks
            chunks.append(piece[:size])
            piece = piece[size - overlap :]
        if buf and len(buf) + len(piece) + 2 > size:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            buf = (tail + "\n" + piece).strip() if overlap else piece
        else:
            buf = f"{buf}\n\n{piece}" if buf else piece
    if buf:
        chunks.append(buf)
    return chunks


# ---------------------------------------------------------------- extraction
def _clean_type(t: str, default: str = "Other") -> str:
    t = re.sub(r"[^A-Za-z ]", "", str(t or "")).strip()
    return "".join(w.capitalize() for w in t.split()) or default


def _clean_rel(t: str) -> str:
    t = re.sub(r"[^A-Za-z0-9]+", "_", str(t or "")).strip("_").upper()
    return t[:60] or "RELATED_TO"


def extract(llm: Lemonade, text: str) -> tuple[list[dict], list[dict]]:
    data = llm.chat_json(
        [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": f"TEXT:\n{text}"}],
        schema=EXTRACT_SCHEMA, max_tokens=3000, temperature=0.1,
    )
    if not data:
        data = {"entities": [], "relations": []}
    entities: dict[str, dict] = {}
    for e in data.get("entities") or []:
        if not isinstance(e, dict):
            continue
        name = str(e.get("name") or "").strip()
        key = entity_key(name)
        if not key or len(key) > 120:
            continue
        cur = entities.setdefault(key, {"key": key, "name": name, "type": _clean_type(e.get("type")), "description": ""})
        desc = str(e.get("description") or "").strip()
        if entity_key(desc) == key:  # small models sometimes just echo the name
            desc = ""
        if desc and desc not in cur["description"]:
            cur["description"] = (cur["description"] + " " + desc).strip()

    relations: dict[tuple, dict] = {}
    for r in data.get("relations") or []:
        if not isinstance(r, dict):
            continue
        try:
            strength = max(1.0, min(10.0, float(r.get("strength") or 5))) / 10
        except (TypeError, ValueError):
            strength = 0.5
        rel_type = _clean_rel(r.get("relation") or r.get("type"))
        desc = str(r.get("description") or "").strip()
        if _clean_rel(desc) == rel_type:  # echo of the relation name carries no information
            desc = ""
        for src in _split_names(str(r.get("source") or ""), entities):
            for tgt in _split_names(str(r.get("target") or ""), entities):
                sk, tk = entity_key(src), entity_key(tgt)
                if not sk or not tk or sk == tk:
                    continue
                for k, n in ((sk, src), (tk, tgt)):  # make sure endpoints exist
                    entities.setdefault(k, {"key": k, "name": n, "type": "Other", "description": ""})
                rel = relations.setdefault((sk, tk, rel_type), {"source": sk, "target": tk, "type": rel_type,
                                                               "description": desc, "strength": strength})
                rel["strength"] = max(rel["strength"], strength)
    return list(entities.values()), list(relations.values())


def _split_names(name: str, known: dict[str, dict]) -> list[str]:
    """'Marie Curie and Pierre Curie' -> both names, but only when every part is a known entity."""
    name = name.strip()
    parts = [p.strip() for p in re.split(r",\s*(?:and\s+)?|\s+and\s+|\s*&\s*", name) if p.strip()]
    if len(parts) > 1 and all(entity_key(p) in known for p in parts):
        return parts
    return [name]


# ---------------------------------------------------------------- pipeline
class Ingestor:
    def __init__(self, store: GraphStore, llm: Lemonade):
        self.store, self.llm = store, llm

    def ensure_schema(self) -> int:
        dim = len(self.llm.embed_one("dimension probe", kind="document"))
        self.store.setup_schema(dim)
        return dim

    def ingest_text(self, name: str, text: str, source: str = "", progress: Progress | None = None, force: bool = False) -> dict:
        progress = progress or (lambda msg, frac: log.info("%s (%.0f%%)", msg, frac * 100))
        doc_id = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]
        if not force and self.store.document_exists(doc_id):
            progress(f"{name}: already ingested, skipping", 1.0)
            return {"document": name, "skipped": True}

        chunks = chunk_text(text)
        if not chunks:
            return {"document": name, "chunks": 0}
        progress(f"{name}: embedding {len(chunks)} chunks", 0.05)
        vectors = self.llm.embed(chunks, kind="document")
        rows = [{"id": f"{doc_id}-{i}", "index": i, "text": c, "embedding": v} for i, (c, v) in enumerate(zip(chunks, vectors))]
        self.store.upsert_document(doc_id, name, source or name, rows)

        n_ent = n_rel = done = 0
        with ThreadPoolExecutor(max_workers=max(1, settings.extract_workers)) as pool:
            futures = {pool.submit(extract, self.llm, r["text"]): r["id"] for r in rows}
            for fut in as_completed(futures):
                done += 1
                try:
                    ents, rels = fut.result()
                    self.store.upsert_extraction(futures[fut], ents, rels)
                    n_ent += len(ents)
                    n_rel += len(rels)
                except Exception as e:
                    log.exception("extraction failed for chunk %s: %s", futures[fut], e)
                progress(f"{name}: extracted chunk {done}/{len(rows)}", 0.1 + 0.8 * done / len(rows))

        progress(f"{name}: embedding entities", 0.92)
        self.embed_pending_entities()
        progress(f"{name}: done", 1.0)
        return {"document": name, "chunks": len(rows), "entities": n_ent, "relations": n_rel}

    def ingest_path(self, path: Path, progress: Progress | None = None, force: bool = False) -> list[dict]:
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
        results = []
        for f in files:
            results.append(self.ingest_text(f.name, read_file(f), source=str(f), progress=progress, force=force))
        return results

    def embed_pending_entities(self) -> int:
        total = 0
        while batch := self.store.entities_needing_embedding(256):
            texts = [f"{e['name']} ({e['type']}): {e['description']}" for e in batch]
            vecs = self.llm.embed(texts, kind="document")
            self.store.set_entity_embeddings([{"key": e["key"], "embedding": v} for e, v in zip(batch, vecs)])
            total += len(batch)
        return total
