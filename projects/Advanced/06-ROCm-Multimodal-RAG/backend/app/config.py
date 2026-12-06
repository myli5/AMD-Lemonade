from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ENV = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(_PROJECT_ENV), extra="ignore")

    # Lemonade (OpenAI-compatible local LLM server)
    lemonade_base_url: str = "http://127.0.0.1:13305/api/v1"
    lemonade_api_key: str = "lemonade"  # Lemonade ignores it; the OpenAI client requires one
    lemonade_model: str = "Qwen3-4B-GGUF"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 4096  # reasoning models (Qwen3) spend tokens thinking before answering
    # Qwen3-style thinking. Off = fast, direct answers; small models can otherwise reason
    # until the token budget runs out. Sent as chat_template_kwargs.enable_thinking.
    llm_thinking: bool = False

    # ROCm worker
    rocm_worker_url: str = "http://127.0.0.1:8765"

    # Qdrant: empty URL => embedded on-disk Qdrant under DATA_DIR/qdrant (no server needed)
    qdrant_url: str = ""
    text_collection: str = "doc_text"
    image_collection: str = "doc_images"

    data_dir: Path = Path("./data")

    # Agent
    agent_mode: str = "tools"  # "tools" = LangGraph tool-calling agent, "rag" = retrieve + answer only
    top_k: int = 6
    image_top_k: int = 3
    max_agent_steps: int = 12
    pdf_batch_pages: int = 10


settings = Settings()
settings.data_dir = settings.data_dir.resolve()
settings.data_dir.mkdir(parents=True, exist_ok=True)
