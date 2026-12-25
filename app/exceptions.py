"""
Domain Exceptions
=================
Maps internal LLM, embedding, chunking, and storage failures to clean,
predictable HTTP status codes without leaking raw SDK traces to callers.
"""


class AIServiceError(Exception):
    """Base domain exception for all RAG pipeline errors."""

    status_code: int = 500
    error_code: str = "ai_service_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class DocumentProcessingError(AIServiceError):
    """Raised when an uploaded or submitted document is empty, corrupt, or unsupported."""

    status_code = 400
    error_code = "document_processing_error"


class NamespaceDimensionMismatchError(AIServiceError):
    """
    Raised when stored embeddings were created with a different `embedding_dim`
    than the current runtime configuration (requires re-indexing).
    """

    status_code = 409
    error_code = "embedding_dimension_mismatch"


class UpstreamRateLimitError(AIServiceError):
    """Raised when Gemini returns HTTP 429."""

    status_code = 429
    error_code = "upstream_rate_limited"


class UpstreamTimeoutError(AIServiceError):
    """Raised when an embedding or generation call exceeds our SLA timeout."""

    status_code = 504
    error_code = "upstream_timeout"


class UpstreamUnavailableError(AIServiceError):
    """Raised when Gemini returns 5xx or fails after retries."""

    status_code = 503
    error_code = "upstream_unavailable"


class ContentSafetyBlockedError(AIServiceError):
    """Raised when input or output is blocked by Gemini safety policies."""

    status_code = 422
    error_code = "content_blocked_by_safety_policy"


class MalformedModelOutputError(AIServiceError):
    """Raised when Gemini returns empty, truncated, or schema-invalid output."""

    status_code = 502
    error_code = "malformed_model_output"