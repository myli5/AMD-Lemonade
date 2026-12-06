"""ChromaDB vector store with Lemonade (or local) embeddings and hybrid retrieval."""
import re
from pathlib import Path

import chromadb

from . import lemonade
from .config import settings
from .ingest import load_pdf


class Embedder:
    def __init__(self):
        self.backend = settings.embed_backend
        if self.backend == "chroma":
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._fn = DefaultEmbeddingFunction()
            self.name = "chroma-default-all-MiniLM-L6-v2"
        else:
            self.name = settings.embed_model
        # nomic-embed models expect task prefixes
        self._nomic = "nomic" in self.name.lower()

    def _run(self, texts: list[str]) -> list[list[float]]:
        if self.backend == "chroma":
            return [list(map(float, v)) for v in self._fn(texts)]
        return lemonade.embed(texts)

    def documents(self, texts: list[str]) -> list[list[float]]:
        return self._run([f"search_document: {t}" if self._nomic else t for t in texts])

    def query(self, text: str) -> list[float]:
        return self._run([f"search_query: {text}" if self._nomic else text])[0]


class PDFStore:
    def __init__(self):
        self.embedder = Embedder()
        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.col = self.client.get_or_create_collection(
            settings.collection,
            metadata={"hnsw:space": "cosine", "embed_model": self.embedder.name},
        )
        stored = (self.col.metadata or {}).get("embed_model")
        if stored and stored != self.embedder.name:
            raise RuntimeError(
                f"Collection '{settings.collection}' was built with '{stored}' but current embedder is "
                f"'{self.embedder.name}'. Use a different COLLECTION or run `python cli.py reset`."
            )

    # ---------- ingestion ----------
    def ingest(self, path: str | Path, log=print) -> int:
        path = Path(path)
        chunks, digest = load_pdf(path, settings.chunk_size, settings.chunk_overlap)
        existing = self.col.get(where={"source": path.name}, include=["metadatas"])
        if existing["ids"]:
            complete = len(existing["ids"]) == len(chunks)
            if complete and all(m.get("file_hash") == digest for m in existing["metadatas"]):
                log(f"= {path.name}: unchanged, skipped")
                return 0
            self.col.delete(where={"source": path.name})
            log(f"~ {path.name}: changed, re-indexing")
        if not chunks:
            log(f"! {path.name}: no extractable text (scanned PDF? run OCR first)")
            return 0
        B = 64
        try:
            for i in range(0, len(chunks), B):
                batch = chunks[i : i + B]
                self.col.add(
                    ids=[f"{digest}-{c.meta['chunk']}" for c in batch],
                    documents=[c.text for c in batch],
                    embeddings=self.embedder.documents([c.text for c in batch]),
                    metadatas=[c.meta for c in batch],
                )
        except BaseException:
            # never leave a half-indexed file behind (it would be skipped as "unchanged" next time)
            self.col.delete(where={"source": path.name})
            raise
        log(f"+ {path.name}: {len(chunks)} chunks")
        return len(chunks)

    def ingest_many(self, paths: list[str], log=print) -> int:
        files: list[Path] = []
        for p in map(Path, paths):
            files.extend(sorted(p.rglob("*.pdf")) if p.is_dir() else [p])
        return sum(self.ingest(f, log) for f in files)

    def sources(self) -> dict[str, int]:
        metas = self.col.get(include=["metadatas"])["metadatas"]
        counts: dict[str, int] = {}
        for m in metas:
            counts[m["source"]] = counts.get(m["source"], 0) + 1
        return counts

    def delete_source(self, name: str):
        self.col.delete(where={"source": name})

    def reset(self):
        self.client.delete_collection(settings.collection)

    # ---------- retrieval ----------
    @staticmethod
    def _identifiers(query: str) -> list[str]:
        """Exact-match terms that dense embeddings handle poorly: register names, part numbers, hex, flags."""
        toks = re.findall(r"[A-Za-z0-9_.\-/:x]+", query)
        ids = [
            t.strip(".:")
            for t in toks
            if len(t) >= 3 and (re.search(r"\d", t) or "_" in t or (t.isupper() and len(t) >= 3) or t.startswith("-"))
        ]
        return list(dict.fromkeys(ids))[:4]

    def search(self, query: str, k: int | None = None, sources: list[str] | None = None) -> list[dict]:
        k = k or settings.top_k
        n = k * 3 if settings.rerank_model else k * 2
        where = {"source": {"$in": sources}} if sources else None
        qvec = self.embedder.query(query)

        hits: dict[str, dict] = {}

        def collect(res, bonus=0.0):
            for id_, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
                score = 1 - dist + bonus
                if id_ not in hits or hits[id_]["score"] < score:
                    hits[id_] = {"id": id_, "text": doc, "meta": meta, "score": score}

        total = self.col.count()
        if total == 0:
            return []
        collect(self.col.query(query_embeddings=[qvec], n_results=min(n, total), where=where))

        # Lexical boost: chunks that literally contain an identifier from the question
        for term in self._identifiers(query):
            res = self.col.query(
                query_embeddings=[qvec], n_results=min(k, total), where=where,
                where_document={"$contains": term},
            )
            collect(res, bonus=0.15)

        ranked = sorted(hits.values(), key=lambda h: h["score"], reverse=True)[:n]

        if settings.rerank_model and ranked:
            try:
                scores = lemonade.rerank(query, [h["text"] for h in ranked])
                for h, s in zip(ranked, scores):
                    h["score"] = s
                ranked.sort(key=lambda h: h["score"], reverse=True)
            except Exception as e:  # reranker optional; fall back to vector order
                print(f"[rerank skipped: {e}]")
        return ranked[:k]
