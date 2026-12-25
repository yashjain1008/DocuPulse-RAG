"""
Gemini Embedding & Grounded Generation Client
=============================================
Library: `google-genai` (official async SDK) + `tenacity` + `numpy`

Critical Production Details Implemented Here:
  1. Asymmetric Embedding Task Types:
     `RETRIEVAL_DOCUMENT` (with document `title`) when indexing chunks vs.
     `RETRIEVAL_QUERY` when embedding user questions—significantly boosts recall.
  2. Manual L2 Normalization for Truncated MRL Vectors:
     When using `gemini-embedding-001` with `output_dimensionality < 3072` (e.g., 768),
     Google's docs require manual L2 normalization (`vec / ||vec||`) so cosine
     similarity remains accurate.
  3. Batching & Length Verification:
     Splits large docs into batches of `<= 50` chunks and asserts the SDK returns
     exactly 1 vector per chunk (catching silent aggregation bugs if someone swaps
     to `gemini-embedding-2` without updating batch formatting).
  4. Backpressure + Selective Retries + Additive Thinking Token Accounting.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
import logging
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import numpy as np
from pydantic import ValidationError
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.config import Settings
from app.exceptions import (
    ContentSafetyBlockedError,
    MalformedModelOutputError,
    UpstreamRateLimitError,
    UpstreamTimeoutError,
    UpstreamUnavailableError,
)
from app.prompts import GROUNDED_QA_SYSTEM_INSTRUCTION, STREAM_QA_SYSTEM_INSTRUCTION
from app.schemas import GroundedModelOutput

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_SAFETY_FINISH_REASONS = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, genai_errors.APIError):
        return exc.code in _RETRYABLE_STATUS_CODES
    return isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError))


def _l2_normalize(values: list[float]) -> np.ndarray:
    """Converts raw embedding list into a unit-length float32 NumPy vector."""
    arr = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not np.isfinite(norm):
        raise MalformedModelOutputError("Embedding model returned a zero or non-finite vector.")
    return arr / norm


def _extract_usage(usage_metadata: Any) -> tuple[int, int, int, int]:
    """Returns (input_tokens, output_tokens, thinking_tokens, total_tokens)."""
    if usage_metadata is None:
        return 0, 0, 0, 0
    in_tok = int(getattr(usage_metadata, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage_metadata, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(usage_metadata, "thoughts_token_count", 0) or 0)
    tot_tok = int(
        getattr(usage_metadata, "total_token_count", 0) or (in_tok + out_tok + think_tok)
    )
    return in_tok, out_tok, think_tok, tot_tok


def _normalize_finish_reason(value: Any) -> str:
    if value is None:
        return ""
    return str(getattr(value, "value", value)).split(".")[-1].upper()


def _safe_text(obj: Any) -> str:
    try:
        return obj.text or ""
    except ValueError:
        return ""


class GeminiRAGClient:
    """Async production wrapper for Gemini embeddings + grounded generation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_llm_calls)
        timeout_ms = settings.gemini_timeout_seconds * 1000  # SDK expects milliseconds
        self._client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    async def close(self) -> None:
        try:
            await self._client.aio.aclose()
        finally:
            self._client.close()

    def _map_error(self, exc: Exception) -> Exception:
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            return UpstreamTimeoutError("Gemini request timed out. Please retry.")
        if isinstance(exc, genai_errors.APIError):
            if exc.code == 429:
                return UpstreamRateLimitError("Gemini rate limit reached. Retry shortly.")
            if exc.code in {500, 502, 503, 504}:
                return UpstreamUnavailableError("Gemini service temporarily unavailable.")
            logger.error("Non-retryable Gemini API error", extra={"status_code": exc.code})
            return UpstreamUnavailableError("Upstream AI provider rejected the request.")
        return UpstreamUnavailableError("Unexpected error communicating with Gemini.")

    async def embed_documents(self, texts: list[str], title: str) -> list[np.ndarray]:
        """Embeds document chunks in safe batches with L2 normalization."""
        if not texts:
            return []

        batch_size = self._settings.embedding_batch_size
        vectors: list[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            config = types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                title=title,
                output_dimensionality=self._settings.embedding_dim,
            )
            async with self._semaphore:
                try:
                    response = await self._embed_with_retry(batch, config)
                except Exception as exc:
                    raise self._map_error(exc) from exc

            raw_embeddings = getattr(response, "embeddings", None) or []
            if len(raw_embeddings) != len(batch):
                raise MalformedModelOutputError(
                    f"Expected {len(batch)} embeddings, got {len(raw_embeddings)}. "
                    "Verify GEMINI_EMBEDDING_MODEL supports per-string batching."
                )

            for item in raw_embeddings:
                vectors.append(_l2_normalize(list(item.values)))

        return vectors

    async def embed_query(self, query_text: str) -> np.ndarray:
        """Embeds a single user query using `RETRIEVAL_QUERY` + L2 normalization."""
        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=self._settings.embedding_dim,
        )
        async with self._semaphore:
            try:
                response = await self._embed_with_retry(query_text, config)
            except Exception as exc:
                raise self._map_error(exc) from exc

        raw_embeddings = getattr(response, "embeddings", None) or []
        if not raw_embeddings:
            raise MalformedModelOutputError("Embedding API returned no vector for query.")
        return _l2_normalize(list(raw_embeddings[0].values))

    async def _embed_with_retry(
        self, contents: str | list[str], config: types.EmbedContentConfig
    ) -> Any:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential_jitter(initial=1.0, max=8.0),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                return await asyncio.wait_for(
                    self._client.aio.models.embed_content(
                        model=self._settings.gemini_embedding_model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=self._settings.gemini_timeout_seconds,
                )
        raise UpstreamUnavailableError("Embedding retry loop exited unexpectedly.")

    async def generate_grounded_answer(
        self, prompt: str
    ) -> tuple[GroundedModelOutput, tuple[int, int, int, int]]:
        """Generates a strictly grounded JSON answer + token telemetry."""
        config = types.GenerateContentConfig(
            system_instruction=GROUNDED_QA_SYSTEM_INSTRUCTION,
            temperature=0.1,  # Low temperature maximizes factual fidelity to context
            max_output_tokens=1536,
            response_mime_type="application/json",
            response_schema=GroundedModelOutput,
        )
        async with self._semaphore:
            try:
                response = await self._generate_with_retry(prompt, config)
            except Exception as exc:
                raise self._map_error(exc) from exc

        parsed = self._validate_grounded_response(response)
        usage = _extract_usage(getattr(response, "usage_metadata", None))
        return parsed, usage

    async def _generate_with_retry(
        self, prompt: str, config: types.GenerateContentConfig
    ) -> Any:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential_jitter(initial=1.0, max=8.0),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                return await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self._settings.gemini_model,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=self._settings.gemini_timeout_seconds,
                )
        raise UpstreamUnavailableError("Generation retry loop exited unexpectedly.")

    def _validate_grounded_response(self, response: Any) -> GroundedModelOutput:
        prompt_feedback = getattr(response, "prompt_feedback", None)
        if prompt_feedback and getattr(prompt_feedback, "block_reason", None):
            raise ContentSafetyBlockedError("Query or context blocked by safety policy.")

        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            raise MalformedModelOutputError("Model returned no candidates.")

        finish_reason = _normalize_finish_reason(getattr(candidates[0], "finish_reason", None))
        if finish_reason in _SAFETY_FINISH_REASONS:
            raise ContentSafetyBlockedError("Response blocked by safety policy.")

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, GroundedModelOutput):
            return parsed

        raw_text = _safe_text(response)
        if not raw_text:
            raise MalformedModelOutputError("Model returned an empty response.")

        try:
            return GroundedModelOutput.model_validate_json(raw_text)
        except ValidationError as exc:
            if finish_reason == "MAX_TOKENS":
                raise MalformedModelOutputError("Response truncated before completing JSON.") from exc
            raise MalformedModelOutputError("Response violated GroundedModelOutput schema.") from exc

    async def stream_grounded_answer(
        self,
        prompt: str,
        is_disconnected: Callable[[], Awaitable[bool]],
    ) -> AsyncIterator[tuple[str, Any]]:
        """
        Yields `("token", text)` chunks and finally `("usage", (in, out, think, tot))`.
        Caller (`rag_service.py`) formats these into SSE events.
        """
        config = types.GenerateContentConfig(
            system_instruction=STREAM_QA_SYSTEM_INSTRUCTION,
            temperature=0.1,
            max_output_tokens=1536,
        )
        async with self._semaphore:
            try:
                stream = await self._open_stream_with_retry(prompt, config)
            except Exception as exc:
                raise self._map_error(exc) from exc

            last_usage: Any = None
            async for chunk in stream:
                if await is_disconnected():
                    logger.info("Client disconnected during RAG SSE stream")
                    return
                if getattr(chunk, "usage_metadata", None) is not None:
                    last_usage = chunk.usage_metadata
                text = _safe_text(chunk)
                if text:
                    yield ("token", text)

            yield ("usage", _extract_usage(last_usage))

    async def _open_stream_with_retry(
        self, prompt: str, config: types.GenerateContentConfig
    ) -> Any:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_exponential_jitter(initial=1.0, max=6.0),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                return await asyncio.wait_for(
                    self._client.aio.models.generate_content_stream(
                        model=self._settings.gemini_model,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=self._settings.gemini_timeout_seconds,
                )
        raise UpstreamUnavailableError("Could not open Gemini stream.")