"""Application configuration (env + paths).

OpenAI-compatible servers (DeepSeek, local Ollama with compat layer, etc.) share
the same client shape: base_url + api_key + model name.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Chat (OpenAI-compatible)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.deepseek.com"
    chat_model: str = "deepseek-chat"

    # Embeddings — many teams use a separate embedding endpoint; defaults follow chat URL
    embedding_api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-3-small"

    chroma_persist_dir: str = ""
    chroma_collection: str = "enterprise_kb"

    def resolved_chroma_dir(self) -> Path:
        root = project_root()
        p = self.chroma_persist_dir or str(root / "data" / "chroma")
        return Path(p)

    def resolved_embedding_key(self) -> str:
        return self.embedding_api_key or self.openai_api_key

    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.openai_base_url


settings = Settings()
