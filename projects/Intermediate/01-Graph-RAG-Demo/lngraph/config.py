"""Settings loaded from environment / .env."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


@dataclass(frozen=True)
class Settings:
    # Lemonade
    lemonade_base_url: str = field(default_factory=lambda: _env("LEMONADE_BASE_URL", "http://localhost:13305/api/v1").rstrip("/"))
    lemonade_api_key: str = field(default_factory=lambda: _env("LEMONADE_API_KEY", "lemonade"))
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "Bonsai-8B-gguf"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "nomic-embed-text-v1-GGUF"))
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "jina-reranker-v1-tiny-en-GGUF"))
    embed_doc_prefix: str = field(default_factory=lambda: _env("EMBED_DOC_PREFIX", "search_document: "))
    embed_query_prefix: str = field(default_factory=lambda: _env("EMBED_QUERY_PREFIX", "search_query: "))
    request_timeout: float = field(default_factory=lambda: float(_env("REQUEST_TIMEOUT", "300")))
    # Neo4j
    neo4j_uri: str = field(default_factory=lambda: _env("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: _env("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: _env("NEO4J_PASSWORD", "graphrag-lemonade"))
    neo4j_database: str = field(default_factory=lambda: _env("NEO4J_DATABASE", "neo4j"))
    # Pipeline
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "1200")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "150")))
    extract_workers: int = field(default_factory=lambda: int(_env("EXTRACT_WORKERS", "2")))
    max_communities: int = field(default_factory=lambda: int(_env("MAX_COMMUNITIES", "60")))


settings = Settings()
