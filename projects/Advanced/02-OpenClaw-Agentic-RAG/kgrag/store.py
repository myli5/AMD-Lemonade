"""Storage: ChromaDB vector store + NetworkX knowledge graph persisted to disk."""
from __future__ import annotations

import json
from pathlib import Path

import chromadb
import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
STORE_DIR = ROOT / "store"
CHROMA_DIR = STORE_DIR / "chroma"
GRAPH_PATH = STORE_DIR / "graph.json"
COMMUNITIES_PATH = STORE_DIR / "communities.json"

COLL_CHUNKS = "chunks"          # raw text chunks (classic vector RAG)
COLL_ENTITIES = "entities"      # entity name + description (graph entry points)
COLL_COMMUNITIES = "communities"  # community reports (GraphRAG global search)


def client() -> chromadb.ClientAPI:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def collection(name: str, reset: bool = False):
    c = client()
    if reset:
        try:
            c.delete_collection(name)
        except Exception:
            pass
    # Embeddings are computed by Lemonade and passed in explicitly.
    return c.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)


def save_graph(g: nx.MultiDiGraph) -> None:
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_PATH.write_text(json.dumps(nx.node_link_data(g, edges="links"), indent=1), encoding="utf-8")


def load_graph() -> nx.MultiDiGraph:
    if not GRAPH_PATH.exists():
        raise FileNotFoundError("No graph found. Run `python -m kgrag.cli ingest` first.")
    data = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="links")


def save_communities(items: list[dict]) -> None:
    COMMUNITIES_PATH.write_text(json.dumps(items, indent=1), encoding="utf-8")


def load_communities() -> list[dict]:
    return json.loads(COMMUNITIES_PATH.read_text(encoding="utf-8")) if COMMUNITIES_PATH.exists() else []
