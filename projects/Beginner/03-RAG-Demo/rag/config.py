import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    base_url: str = os.getenv("LEMONADE_BASE_URL", "http://localhost:13305/api/v1")
    api_key: str = os.getenv("LEMONADE_API_KEY", "lemonade")
    chat_model: str = os.getenv("CHAT_MODEL", "Qwen3-4B-Instruct-2507-GGUF")
    embed_backend: str = os.getenv("EMBED_BACKEND", "lemonade").lower()
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text-v1-GGUF")
    rerank_model: str = os.getenv("RERANK_MODEL", "")
    chroma_dir: str = os.getenv("CHROMA_DIR", "./chroma_db")
    collection: str = os.getenv("COLLECTION", "tech_pdfs")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k: int = int(os.getenv("TOP_K", "6"))
    # Language the PDFs are written in (questions are translated to it for search)
    doc_language: str = os.getenv("DOC_LANGUAGE", "English")
    # Default answer language; empty or "auto" = reply in the question's language
    answer_language: str = os.getenv("ANSWER_LANGUAGE", "")


settings = Settings()
