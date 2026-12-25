"""
12-Factor Configuration with Fail-Fast Validation
=================================================
Library: `pydantic-settings`
Why we validate cross-field invariants here:
  RAG pipelines have subtle config traps (like `chunk_overlap >= chunk_size`
  causing an infinite loop, or changing `embedding_dim` silently breaking vector
  math). Validating these at startup prevents silent production outages.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Secrets ---
    gemini_api_key: SecretStr = Field(..., description="Google AI Studio API key")
    app_api_key: SecretStr = Field(..., description="Client key required in X-API-Key header")

    # --- Gemini Models ---
    gemini_model: str = Field(default="gemini-4-hydrogen", min_length=3)
    gemini_embedding_model: str = Field(default="gemini-embedding-001", min_length=3)
    # Matryoshka dimensions supported by gemini-embedding-001: 128..3072 (768/1536/3072 recommended)
    embedding_dim: int = Field(default=768, ge=128, le=3072)
    # Google's batch embedding API caps at 100 strings/request; 50 gives safe headroom
    embedding_batch_size: int = Field(default=50, ge=1, le=100)

    # --- Storage ---
    db_path: str = Field(default="data/docupulse.db", min_length=1)

    # --- Chunking & Hybrid Retrieval ---
    chunk_size_chars: int = Field(default=1200, ge=300, le=3000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=600)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_candidates_per_channel: int = Field(default=20, ge=5, le=100)
    # Standard Reciprocal Rank Fusion smoothing constant (Cormack et al., 2009)
    rrf_k: int = Field(default=60, ge=1, le=200)
    # Abstention floor: if top vector cosine < threshold AND no BM25 lexical hit, abstain
    min_vector_similarity: float = Field(default=0.35, ge=0.0, le=1.0)
    max_context_chars: int = Field(default=8000, ge=1000, le=60_000)
    max_document_chars: int = Field(default=200_000, ge=500, le=1_000_000)

    # --- Runtime, Security & Backpressure ---
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    gemini_timeout_seconds: int = Field(default=30, ge=5, le=120)
    max_concurrent_llm_calls: int = Field(default=10, ge=1, le=100)
    max_request_body_bytes: int = Field(default=262_144, ge=4096, le=5_242_880)
    rate_limit_requests: int = Field(default=30, ge=1, le=10_000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    @field_validator("gemini_api_key", "app_api_key")
    @classmethod
    def reject_placeholder_secrets(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw or raw.startswith("replace_with_"):
            raise ValueError(
                "Secret is empty or still set to the .env.example placeholder. "
                "Update your .env file with real credentials."
            )
        return SecretStr(raw)

    @model_validator(mode="after")
    def validate_chunk_geometry(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be strictly less than chunk_size_chars.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton settings accessor. Call `get_settings.cache_clear()` in tests."""
    return Settings()  # type: ignore[call-arg]