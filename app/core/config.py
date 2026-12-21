"""Centralized application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

SupportedProvider = Literal["groq", "gemini"]


class Settings(BaseSettings):
    """Validated application settings backed by environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="127.0.0.1", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT", ge=1, le=65535)

    # Cloud AI Provider Configuration (Groq)
    llm_provider: SupportedProvider = Field(default="groq", alias="LLM_PROVIDER")
    groq_model: str | None = Field(default=None, alias="GROQ_MODEL")
    llm_model: str = Field(
        default="openai/gpt-oss-20b",
        alias="LLM_MODEL",
        min_length=1,
    )
    llm_max_tokens: int = Field(default=2048, alias="LLM_MAX_TOKENS", gt=0)
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE", ge=0.0, le=2.0)
    llm_request_timeout: float = Field(default=30.0, alias="LLM_REQUEST_TIMEOUT", gt=0)
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES", ge=0, le=5)

    # Cloud AI API Keys (never hardcoded; stored as SecretStr to prevent accidental logging)
    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")

    # Local persistent paths (Phase 06 vector store & Phase 03 documents)
    chroma_persist_dir: str = Field(default="chroma_db", alias="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(
        default="rag_documents",
        alias="CHROMA_COLLECTION_NAME",
        min_length=1,
    )
    documents_dir: str = Field(default="data/documents", alias="DOCUMENTS_DIR")

    # Text splitting configuration (Phase 04)
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE", gt=0)
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP", ge=0)

    # Embedding configuration (HuggingFace Sentence Transformers, 384-dim)
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
        min_length=1,
    )

    # Retrieval configuration (Phase 07)
    retrieval_top_k: int = Field(default=3, alias="RETRIEVAL_TOP_K", gt=0)

    # Conversation memory & future PostgreSQL persistence (Phase 09)
    chat_history_limit: int = Field(default=10, alias="CHAT_HISTORY_LIMIT", gt=0)
    database_url: SecretStr | None = Field(default=None, alias="DATABASE_URL")

    # Authentication & JWT configuration (Phase 11)
    secret_key: SecretStr | None = Field(default=None, alias="SECRET_KEY")
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    access_token_expire_minutes: int = Field(
        default=30,
        alias="ACCESS_TOKEN_EXPIRE_MINUTES",
        gt=0,
    )

    # FastAPI server settings (Phase 10)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"],
        alias="CORS_ORIGINS",
    )
    max_upload_size_mb: int = Field(default=10, alias="MAX_UPLOAD_SIZE_MB", gt=0)

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @model_validator(mode="after")
    def validate_chunk_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than "
                f"CHUNK_SIZE ({self.chunk_size})."
            )
        return self

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("llm_model", "groq_model", "embedding_model", "chroma_collection_name", mode="before")
    @classmethod
    def strip_model(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("jwt_algorithm", mode="before")
    @classmethod
    def validate_jwt_algorithm(cls, value: object) -> object:
        if isinstance(value, str):
            algo = value.strip().upper()
            if algo not in {"HS256", "HS384", "HS512"}:
                raise ValueError(
                    f"Unsupported JWT_ALGORITHM '{algo}'. Allowed: HS256, HS384, HS512."
                )
            return algo
        return value

    def get_database_url(self) -> str:
        """Return configured DATABASE_URL or default local SQLite file URL."""
        if self.database_url is not None:
            raw = self.database_url.get_secret_value().strip()
            if raw:
                return raw
        default_sqlite = (PROJECT_ROOT / "data" / "app.db").resolve()
        return f"sqlite:///{default_sqlite.as_posix()}"

    def get_secret_key(self) -> str | None:
        """Return the configured JWT secret key, or None if unset."""
        if self.secret_key is None:
            return None
        raw = self.secret_key.get_secret_value().strip()
        return raw or None

    def get_groq_model(self) -> str:
        """Return the active Groq model name (prefers `GROQ_MODEL`, falls back to `LLM_MODEL`)."""
        if self.groq_model:
            return self.groq_model
        return self.llm_model

    def get_api_key_for_provider(self, provider: SupportedProvider | None = None) -> str | None:
        """Return the raw API key for the given (or active) provider, or None if unset."""
        target = provider or self.llm_provider
        secret_map: dict[SupportedProvider, SecretStr | None] = {
            "groq": self.groq_api_key,
            "gemini": self.gemini_api_key,
        }
        secret = secret_map.get(target)
        if secret is None:
            return None
        raw = secret.get_secret_value().strip()
        return raw or None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
