"""
API Contracts & Gemini Grounded Structured Output Schemas
=========================================================
Library: `pydantic` (v2)
Key AI Engineering Patterns:
  1. Strict input hygiene: strips control characters and validates tenant
     `namespace` and `doc_id` with safe allowlist regexes.
  2. `GroundedModelOutput`: passed to Gemini's `response_schema` so the LLM
     explicitly declares `grounded: bool` and exact `cited_chunk_ids` (like
     ["C1", "C3"]) that our Python Citation Auditor verifies programmatically.
"""

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
NAMESPACE_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
DOC_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"


def _clean_text(value: str) -> str:
    return _CONTROL_CHARS_RE.sub("", value).strip()


# --- Document Ingestion Schemas ---

class DocumentIngestRequest(BaseModel):
    """Payload accepted by `POST /v1/documents`."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(
        ...,
        pattern=DOC_ID_PATTERN,
        description="Stable identifier for idempotent updates (e.g., 'refund-policy-v2').",
        examples=["refund-policy-2026"],
    )
    namespace: str = Field(
        default="default",
        pattern=NAMESPACE_PATTERN,
        description="Tenant/collection boundary isolating documents and searches.",
    )
    title: str = Field(..., min_length=2, max_length=200)
    content: str = Field(..., min_length=20, max_length=200_000)
    source_uri: str | None = Field(default=None, max_length=500)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("title", "content")
    @classmethod
    def sanitize_fields(cls, value: str) -> str:
        cleaned = _clean_text(value)
        if not cleaned:
            raise ValueError("Field cannot be blank or control characters only.")
        return cleaned


class DocumentIngestResponse(BaseModel):
    request_id: str
    doc_id: str
    namespace: str
    status: Literal["indexed", "skipped_unchanged"]
    chunk_count: int
    content_hash: str
    embedding_model: str
    embedding_dim: int
    latency_ms: float


class DocumentSummary(BaseModel):
    doc_id: str
    namespace: str
    title: str
    content_hash: str
    source_uri: str | None = None
    chunk_count: int
    embedding_model: str
    embedding_dim: int
    updated_at: str


class DocumentListResponse(BaseModel):
    namespace: str
    total: int
    documents: list[DocumentSummary]


# --- Grounded Q&A Schemas ---

class AskRequest(BaseModel):
    """Payload accepted by `POST /v1/ask` and `POST /v1/ask/stream`."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Natural language question to answer using retrieved knowledge.",
        examples=["What is the refund window for Enterprise customers?"],
    )
    namespace: str = Field(
        default="default",
        pattern=NAMESPACE_PATTERN,
        description="Tenant/collection namespace to search.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of fused context chunks passed to Gemini.",
    )

    @field_validator("question")
    @classmethod
    def sanitize_question(cls, value: str) -> str:
        cleaned = _clean_text(value)
        if len(cleaned) < 3:
            raise ValueError("question must contain at least 3 printable characters.")
        return cleaned


class GroundedModelOutput(BaseModel):
    """
    Exact JSON contract enforced on Gemini via `response_schema`.
    Separating `grounded` + `cited_chunk_ids` from prose lets us audit
    hallucinations deterministically in Python after generation.
    """

    grounded: bool = Field(
        ...,
        description=(
            "True ONLY if the provided context explicitly contains enough facts "
            "to answer the user's question. False if the context is missing or insufficient."
        ),
    )
    answer: str = Field(
        ...,
        min_length=5,
        max_length=3000,
        description=(
            "Direct, concise answer citing supporting context chunks inline like [C1], [C2]. "
            "If grounded=false, politely state that the available documents do not contain the answer."
        ),
    )
    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Exact citation IDs used to support the answer (e.g., ['C1', 'C2']). Empty if grounded=false.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence from 0.0 to 1.0 that the answer is fully supported by the cited chunks.",
    )


class CitationSource(BaseModel):
    """Transparent retrieval diagnostics returned alongside the answer."""

    citation_id: str  # e.g., "C1"
    chunk_id: str
    doc_id: str
    title: str
    section_path: str
    excerpt: str
    rrf_score: float
    vector_score: float | None = None
    bm25_rank: int | None = None
    vector_rank: int | None = None


class RetrievalTelemetry(BaseModel):
    """Full end-to-end RAG observability (retrieval + generation + cost)."""

    embedding_ms: float = Field(default=0.0, ge=0.0)
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    generation_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(..., ge=0.0)
    candidates_vector: int = Field(default=0, ge=0)
    candidates_bm25: int = Field(default=0, ge=0)
    chunks_sent_to_llm: int = Field(default=0, ge=0)
    abstained_before_llm: bool = False
    dropped_invalid_citations: list[str] = Field(default_factory=list)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thinking_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class AskResponse(BaseModel):
    """Final envelope returned by `POST /v1/ask`."""

    request_id: str
    prompt_version: str
    model: str
    namespace: str
    grounded: bool
    answer: str
    confidence: float
    citations: list[CitationSource]
    retrieved_sources: list[CitationSource]
    telemetry: RetrievalTelemetry


class ErrorResponse(BaseModel):
    """Consistent error envelope across all 4xx/5xx responses."""

    error_code: str
    message: str
    request_id: str
    details: dict[str, Any] | None = None