"""
Hybrid RAG Orchestrator (Fusion, Gating, Budgeting & Citation Auditing)
=======================================================================
This module is the brain of an intermediate AI Engineering architecture:

  1. Reciprocal Rank Fusion (RRF):
     Vector cosine scores (0..1) and BM25 scores (0..infinity) live on
     incompatible scales—you CANNOT simply average them!
     RRF solves this by fusing RANKS instead of raw scores:
         RRF(doc) = w_vec / (k + rank_vec) + w_bm25 / (k + rank_bm25)
     Chunks ranked highly by BOTH semantic + keyword search jump straight to #1.

  2. Retrieval Confidence Gate (Pre-LLM Abstention):
     If the namespace is empty OR no chunk passes semantic similarity AND no
     chunk matched lexically via BM25, we abstain immediately—saving LLM tokens
     and eliminating out-of-domain hallucinations.

  3. Context Token/Char Budgeting:
     Greedily packs top-K fused chunks up to `max_context_chars` while guaranteeing
     at least the #1 chunk fits.

  4. Post-Generation Citation Auditor:
     Never trust LLM self-reported citations blindly! We verify every cited ID
     against the exact chunks sent to the model, drop any fabricated IDs, and
     flip `grounded=False` if the model produced zero valid citations.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
import json
import logging
import time
from typing import Any

from app.chunking import (
    chunk_markdown_document,
    compute_content_hash,
    format_chunk_for_embedding,
)
from app.config import Settings
from app.exceptions import AIServiceError, DocumentProcessingError
from app.logging_config import request_id_ctx
from app.prompts import PROMPT_VERSION, build_grounded_prompt
from app.schemas import (
    AskRequest,
    AskResponse,
    CitationSource,
    DocumentIngestRequest,
    DocumentIngestResponse,
    RetrievalTelemetry,
)
from app.store import ChunkWriteRecord, KnowledgeStoreProtocol, SearchHit

logger = logging.getLogger(__name__)

_ABSTAIN_MESSAGE = (
    "I could not find enough relevant information in the indexed documents "
    "to answer this question reliably."
)


@dataclass(slots=True)
class FusedCandidate:
    chunk_id: str
    doc_id: str
    namespace: str
    chunk_index: int
    title: str
    section_path: str
    content: str
    rrf_score: float
    vector_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None


def reciprocal_rank_fusion(
    vector_hits: list[SearchHit],
    bm25_hits: list[SearchHit],
    *,
    rrf_k: int = 60,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> list[FusedCandidate]:
    """Scale-invariant fusion of dense vector rankings and sparse BM25 rankings."""
    merged: dict[str, FusedCandidate] = {}

    for hit in vector_hits:
        merged[hit.chunk_id] = FusedCandidate(
            chunk_id=hit.chunk_id,
            doc_id=hit.doc_id,
            namespace=hit.namespace,
            chunk_index=hit.chunk_index,
            title=hit.title,
            section_path=hit.section_path,
            content=hit.content,
            rrf_score=vector_weight / (rrf_k + hit.rank),
            vector_score=hit.score,
            vector_rank=hit.rank,
        )

    for hit in bm25_hits:
        bm25_contribution = bm25_weight / (rrf_k + hit.rank)
        existing = merged.get(hit.chunk_id)
        if existing is not None:
            existing.rrf_score += bm25_contribution
            existing.bm25_rank = hit.rank
        else:
            merged[hit.chunk_id] = FusedCandidate(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                namespace=hit.namespace,
                chunk_index=hit.chunk_index,
                title=hit.title,
                section_path=hit.section_path,
                content=hit.content,
                rrf_score=bm25_contribution,
                bm25_rank=hit.rank,
            )

    return sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)


def _make_excerpt(text: str, max_len: int = 240) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= max_len else f"{compact[: max_len - 1].rstrip()}…"


class HybridRAGService:
    """Coordinates ingestion, hybrid retrieval, grounded generation, and streaming."""

    def __init__(
        self,
        settings: Settings,
        store: KnowledgeStoreProtocol,
        llm_client: Any,
    ) -> None:
        self._settings = settings
        self._store = store
        self._llm = llm_client

    async def ingest_document(self, payload: DocumentIngestRequest) -> DocumentIngestResponse:
        """Chunks, embeds, and atomically indexes a document (skips if hash unchanged)."""
        started_at = time.perf_counter()

        if len(payload.content) > self._settings.max_document_chars:
            raise DocumentProcessingError(
                f"Document exceeds maximum length of {self._settings.max_document_chars} chars."
            )

        content_hash = compute_content_hash(payload.title, payload.content)
        existing = await self._store.get_document(payload.namespace, payload.doc_id)

        # Idempotency check: skip re-embedding if content + embedding config are identical
        if (
            existing is not None
            and existing.content_hash == content_hash
            and existing.embedding_model == self._settings.gemini_embedding_model
            and existing.embedding_dim == self._settings.embedding_dim
        ):
            elapsed = round((time.perf_counter() - started_at) * 1000, 2)
            logger.info(
                "Skipped unchanged document ingestion",
                extra={"doc_id": payload.doc_id, "namespace": payload.namespace},
            )
            return DocumentIngestResponse(
                request_id=request_id_ctx.get(),
                doc_id=payload.doc_id,
                namespace=payload.namespace,
                status="skipped_unchanged",
                chunk_count=existing.chunk_count,
                content_hash=content_hash,
                embedding_model=existing.embedding_model,
                embedding_dim=existing.embedding_dim,
                latency_ms=elapsed,
            )

        try:
            chunks = chunk_markdown_document(
                content=payload.content,
                title=payload.title,
                chunk_size=self._settings.chunk_size_chars,
                chunk_overlap=self._settings.chunk_overlap_chars,
            )
        except ValueError as exc:
            raise DocumentProcessingError(str(exc)) from exc

        # Contextual Retrieval enrichment: include title + section breadcrumb in embedding text
        embedding_inputs = [
            format_chunk_for_embedding(payload.title, c.section_path, c.content)
            for c in chunks
        ]
        vectors = await self._llm.embed_documents(embedding_inputs, title=payload.title)

        records = [
            ChunkWriteRecord(
                chunk_id=f"{payload.namespace}:{payload.doc_id}:{chunk.chunk_index}",
                doc_id=payload.doc_id,
                namespace=payload.namespace,
                chunk_index=chunk.chunk_index,
                title=payload.title,
                section_path=chunk.section_path,
                content=chunk.content,
                embedding=vec,
            )
            for chunk, vec in zip(chunks, vectors, strict=True)
        ]

        await self._store.upsert_document(
            doc_id=payload.doc_id,
            namespace=payload.namespace,
            title=payload.title,
            content_hash=content_hash,
            source_uri=payload.source_uri,
            metadata=payload.metadata,
            embedding_model=self._settings.gemini_embedding_model,
            embedding_dim=self._settings.embedding_dim,
            chunks=records,
        )

        elapsed = round((time.perf_counter() - started_at) * 1000, 2)
        logger.info(
            "Indexed document",
            extra={
                "doc_id": payload.doc_id,
                "namespace": payload.namespace,
                "chunk_count": len(records),
                "latency_ms": elapsed,
            },
        )
        return DocumentIngestResponse(
            request_id=request_id_ctx.get(),
            doc_id=payload.doc_id,
            namespace=payload.namespace,
            status="indexed",
            chunk_count=len(records),
            content_hash=content_hash,
            embedding_model=self._settings.gemini_embedding_model,
            embedding_dim=self._settings.embedding_dim,
            latency_ms=elapsed,
        )

    async def _retrieve(
        self, namespace: str, question: str, top_k: int
    ) -> tuple[list[CitationSource], list[tuple[str, str, str, str]], dict[str, Any]]:
        """
        Runs Hybrid Retrieval (Vector + BM25 -> RRF -> Confidence Gate -> Context Budget).
        Returns `(sources, prompt_context_items, diagnostics)`.
        """
        t_emb = time.perf_counter()
        query_vec = await self._llm.embed_query(question)
        embedding_ms = round((time.perf_counter() - t_emb) * 1000, 2)

        t_ret = time.perf_counter()
        k_chan = max(top_k * 3, self._settings.retrieval_candidates_per_channel)
        vector_hits = await self._store.vector_search(namespace, query_vec, top_k=k_chan)
        bm25_hits = await self._store.bm25_search(namespace, question, top_k=k_chan)

        fused = reciprocal_rank_fusion(
            vector_hits,
            bm25_hits,
            rrf_k=self._settings.rrf_k,
        )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000, 2)

        # Confidence Gate: require either a vector similarity above floor OR a lexical BM25 hit
        has_evidence = any(
            (c.vector_score is not None and c.vector_score >= self._settings.min_vector_similarity)
            or (c.bm25_rank is not None)
            for c in fused[:top_k]
        )

        sources: list[CitationSource] = []
        prompt_items: list[tuple[str, str, str, str]] = []
        used_chars = 0
        budget = self._settings.max_context_chars

        if has_evidence:
            for idx, cand in enumerate(fused[:top_k], start=1):
                chunk_text = cand.content
                if used_chars + len(chunk_text) > budget:
                    if idx == 1:
                        # Always fit at least the #1 chunk cleanly within budget
                        chunk_text = chunk_text[:budget]
                    else:
                        break

                cid = f"C{idx}"
                used_chars += len(chunk_text)
                prompt_items.append((cid, cand.title, cand.section_path, chunk_text))
                sources.append(
                    CitationSource(
                        citation_id=cid,
                        chunk_id=cand.chunk_id,
                        doc_id=cand.doc_id,
                        title=cand.title,
                        section_path=cand.section_path,
                        excerpt=_make_excerpt(cand.content),
                        rrf_score=round(cand.rrf_score, 6),
                        vector_score=(
                            round(cand.vector_score, 4) if cand.vector_score is not None else None
                        ),
                        bm25_rank=cand.bm25_rank,
                        vector_rank=cand.vector_rank,
                    )
                )

        diagnostics = {
            "embedding_ms": embedding_ms,
            "retrieval_ms": retrieval_ms,
            "candidates_vector": len(vector_hits),
            "candidates_bm25": len(bm25_hits),
            "has_evidence": has_evidence and bool(sources),
        }
        return sources, prompt_items, diagnostics

    async def ask(self, payload: AskRequest) -> AskResponse:
        """Full grounded Hybrid RAG pipeline returning verified citations & telemetry."""
        started_at = time.perf_counter()
        sources, prompt_items, diag = await self._retrieve(
            payload.namespace, payload.question, payload.top_k
        )

        # Short-circuit abstention when retrieval finds no relevant evidence
        if not diag["has_evidence"]:
            total_ms = round((time.perf_counter() - started_at) * 1000, 2)
            return AskResponse(
                request_id=request_id_ctx.get(),
                prompt_version=PROMPT_VERSION,
                model=self._settings.gemini_model,
                namespace=payload.namespace,
                grounded=False,
                answer=_ABSTAIN_MESSAGE,
                confidence=0.0,
                citations=[],
                retrieved_sources=[],
                telemetry=RetrievalTelemetry(
                    embedding_ms=diag["embedding_ms"],
                    retrieval_ms=diag["retrieval_ms"],
                    generation_ms=0.0,
                    total_ms=total_ms,
                    candidates_vector=diag["candidates_vector"],
                    candidates_bm25=diag["candidates_bm25"],
                    chunks_sent_to_llm=0,
                    abstained_before_llm=True,
                ),
            )

        prompt = build_grounded_prompt(payload.question, prompt_items)

        t_gen = time.perf_counter()
        model_output, (in_tok, out_tok, think_tok, tot_tok) = (
            await self._llm.generate_grounded_answer(prompt)
        )
        generation_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        # --- Post-Generation Citation Auditor ---
        source_by_id = {s.citation_id: s for s in sources}
        valid_citations: list[CitationSource] = []
        dropped_invalid: list[str] = []
        seen_ids: set[str] = set()

        for raw_cid in model_output.cited_chunk_ids:
            normalized_cid = raw_cid.strip().strip("[]").upper()
            if normalized_cid in seen_ids:
                continue
            seen_ids.add(normalized_cid)

            if normalized_cid in source_by_id:
                valid_citations.append(source_by_id[normalized_cid])
            else:
                dropped_invalid.append(raw_cid)

        if dropped_invalid:
            logger.warning(
                "Citation auditor stripped hallucinated citation IDs",
                extra={"dropped_ids": dropped_invalid, "namespace": payload.namespace},
            )

        # Enforce strict grounding invariant: a grounded answer MUST have >= 1 verified citation
        grounded = model_output.grounded and len(valid_citations) > 0
        answer = model_output.answer if grounded else _ABSTAIN_MESSAGE
        confidence = model_output.confidence if grounded else 0.0

        total_ms = round((time.perf_counter() - started_at) * 1000, 2)
        telemetry = RetrievalTelemetry(
            embedding_ms=diag["embedding_ms"],
            retrieval_ms=diag["retrieval_ms"],
            generation_ms=generation_ms,
            total_ms=total_ms,
            candidates_vector=diag["candidates_vector"],
            candidates_bm25=diag["candidates_bm25"],
            chunks_sent_to_llm=len(sources),
            abstained_before_llm=False,
            dropped_invalid_citations=dropped_invalid,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            total_tokens=tot_tok,
        )

        logger.info(
            "Completed grounded RAG query",
            extra={
                "namespace": payload.namespace,
                "grounded": grounded,
                "citations_count": len(valid_citations),
                "total_ms": total_ms,
                "total_tokens": tot_tok,
            },
        )
        return AskResponse(
            request_id=request_id_ctx.get(),
            prompt_version=PROMPT_VERSION,
            model=self._settings.gemini_model,
            namespace=payload.namespace,
            grounded=grounded,
            answer=answer,
            confidence=confidence,
            citations=valid_citations,
            retrieved_sources=sources,
            telemetry=telemetry,
        )

    async def ask_stream(
        self,
        payload: AskRequest,
        is_disconnected: Callable[[], Awaitable[bool]],
    ) -> AsyncIterator[str]:
        """
        SSE Streaming RAG pipeline:
          1. `event: sources` -> sends retrieved citations immediately before first token!
          2. `event: token`   -> streams grounded prose chunks token-by-token.
          3. `event: done`    -> emits TTFT, retrieval timing, and token telemetry.
          4. `event: error`   -> emits clean JSON errors on upstream failure.
        """
        started_at = time.perf_counter()
        try:
            sources, prompt_items, diag = await self._retrieve(
                payload.namespace, payload.question, payload.top_k
            )
        except AIServiceError as exc:
            err = json.dumps({"error_code": exc.error_code, "message": exc.message})
            yield f"event: error\ndata: {err}\n\n"
            return

        # Emit retrieved sources immediately so frontend can render citation cards while LLM thinks
        sources_json = json.dumps([s.model_dump() for s in sources])
        yield f"event: sources\ndata: {sources_json}\n\n"

        if not diag["has_evidence"]:
            yield f"event: token\ndata: {json.dumps({'text': _ABSTAIN_MESSAGE})}\n\n"
            done_data = {
                "grounded": False,
                "abstained_before_llm": True,
                "ttft_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "total_ms": round((time.perf_counter() - started_at) * 1000, 2),
            }
            yield f"event: done\ndata: {json.dumps(done_data)}\n\n"
            return

        prompt = build_grounded_prompt(payload.question, prompt_items)
        ttft_ms: float | None = None
        usage = (0, 0, 0, 0)

        try:
            async for kind, value in self._llm.stream_grounded_answer(prompt, is_disconnected):
                if kind == "token":
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - started_at) * 1000, 2)
                    yield f"event: token\ndata: {json.dumps({'text': value})}\n\n"
                elif kind == "usage":
                    usage = value

            done_data = {
                "model": self._settings.gemini_model,
                "prompt_version": PROMPT_VERSION,
                "ttft_ms": ttft_ms,
                "embedding_ms": diag["embedding_ms"],
                "retrieval_ms": diag["retrieval_ms"],
                "total_ms": round((time.perf_counter() - started_at) * 1000, 2),
                "input_tokens": usage[0],
                "output_tokens": usage[1],
                "thinking_tokens": usage[2],
                "total_tokens": usage[3],
            }
            yield f"event: done\ndata: {json.dumps(done_data)}\n\n"
        except AIServiceError as exc:
            err = json.dumps({"error_code": exc.error_code, "message": exc.message})
            yield f"event: error\ndata: {err}\n\n"