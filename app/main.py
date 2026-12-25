"""
FastAPI Application Factory & Endpoints
=======================================
Endpoints:
  - GET    /health                 -> Liveness probe (unauthenticated)
  - GET    /ready                  -> Readiness probe (DB + services initialized)
  - POST   /v1/documents           -> Ingest/update document via JSON (idempotent)
  - POST   /v1/documents/upload    -> Safely upload .md/.txt file with streaming size cap
  - GET    /v1/documents           -> List indexed documents in a namespace
  - DELETE /v1/documents/{doc_id}  -> Delete document, vectors, and FTS5 index
  - POST   /v1/ask                 -> Grounded Hybrid RAG Q&A with audited citations
  - POST   /v1/ask/stream          -> Real-time SSE RAG (sources -> tokens -> done)
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
import logging
from pathlib import Path
import re

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from app.config import Settings, get_settings
from app.exceptions import AIServiceError, DocumentProcessingError
from app.llm_service import GeminiRAGClient
from app.logging_config import configure_logging, request_id_ctx
from app.rag_service import HybridRAGService
from app.schemas import (
    DOC_ID_PATTERN,
    NAMESPACE_PATTERN,
    AskRequest,
    AskResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentListResponse,
    DocumentSummary,
    ErrorResponse,
)
from app.security import (
    InMemoryRateLimiter,
    RequestSizeLimitMiddleware,
    SecurityAndRequestIDMiddleware,
    enforce_rate_limit,
    verify_api_key,
)
from app.store import KnowledgeStoreProtocol, SQLiteHybridStore

logger = logging.getLogger(__name__)

_ALLOWED_EXTENSIONS = frozenset({".txt", ".md", ".markdown"})
_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_DOC_ID_RE = re.compile(DOC_ID_PATTERN)
_NAMESPACE_RE = re.compile(NAMESPACE_PATTERN)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initializes SQLite WAL store, Gemini client, and RAG orchestrator cleanly."""
    settings = get_settings()
    configure_logging(settings.log_level)

    store = SQLiteHybridStore(settings.db_path)
    await store.init()
    llm_client = GeminiRAGClient(settings)

    app.state.settings = settings
    app.state.store = store
    app.state.llm_client = llm_client
    app.state.rag_service = HybridRAGService(settings, store, llm_client)
    app.state.rate_limiter = InMemoryRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )

    logger.info(
        "DocuPulse RAG started",
        extra={
            "env": settings.app_env,
            "model": settings.gemini_model,
            "embedding_model": settings.gemini_embedding_model,
            "embedding_dim": settings.embedding_dim,
        },
    )
    try:
        yield
    finally:
        await llm_client.close()
        await store.close()
        logger.info("DocuPulse RAG shut down cleanly")


def get_rag_service(request: Request) -> HybridRAGService:
    return request.app.state.rag_service


def get_store(request: Request) -> KnowledgeStoreProtocol:
    return request.app.state.store


def create_app() -> FastAPI:
    settings = get_settings()
    docs_url = None if settings.app_env == "production" else "/docs"
    redoc_url = None if settings.app_env == "production" else "/redoc"

    app = FastAPI(
        title="DocuPulse RAG",
        version="1.0.0",
        description="Production Hybrid RAG & Grounded Knowledge API powered by Gemini.",
        lifespan=lifespan,
        docs_url=docs_url,
        redoc_url=redoc_url,
    )

    # Middleware execution order: last added runs first on incoming requests
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=settings.max_request_body_bytes)
    app.add_middleware(SecurityAndRequestIDMiddleware)

    # --- Global Exception Handlers ---
    @app.exception_handler(AIServiceError)
    async def handle_ai_error(_: Request, exc: AIServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error_code=exc.error_code,
                message=exc.message,
                request_id=request_id_ctx.get(),
            ).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first_err = exc.errors()[0] if exc.errors() else {"msg": "Invalid request payload."}
        loc = ".".join(str(p) for p in first_err.get("loc", []))
        detail = f"{loc}: {first_err.get('msg')}" if loc else str(first_err.get("msg"))
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(
                error_code="validation_error",
                message=detail,
                request_id=request_id_ctx.get(),
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error", exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error_code="internal_server_error",
                message="An unexpected internal error occurred.",
                request_id=request_id_ctx.get(),
            ).model_dump(),
        )

    # --- Lightweight Web UI ---
    @app.get("/", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        return FileResponse(_STATIC_INDEX, media_type="text/html")

    # --- Health Probes ---
    @app.get("/health", tags=["System"])
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["System"])
    async def readiness(request: Request) -> JSONResponse:
        ready = hasattr(request.app.state, "rag_service") and hasattr(request.app.state, "store")
        code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content={"status": "ready" if ready else "starting"})

    # --- Document Management Endpoints ---
    @app.post(
        "/v1/documents",
        response_model=DocumentIngestResponse,
        tags=["Knowledge Base"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def ingest_document(
        payload: DocumentIngestRequest,
        rag: HybridRAGService = Depends(get_rag_service),
    ) -> DocumentIngestResponse:
        return await rag.ingest_document(payload)

    @app.post(
        "/v1/documents/upload",
        response_model=DocumentIngestResponse,
        tags=["Knowledge Base"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def upload_markdown_or_text(
        file: UploadFile = File(...),
        doc_id: str = Form(...),
        namespace: str = Form(default="default"),
        title: str | None = Form(default=None),
        rag: HybridRAGService = Depends(get_rag_service),
        cfg: Settings = Depends(get_settings),
    ) -> DocumentIngestResponse:
        """
        Safely ingests a `.md` or `.txt` file:
          - Validates filename extension allowlist (prevents binary/executable uploads)
          - Reads in bounded chunks so large files cannot exhaust worker RAM
          - Decodes strictly as UTF-8
        """
        if not _DOC_ID_RE.match(doc_id):
            raise DocumentProcessingError("Invalid doc_id format.")
        if not _NAMESPACE_RE.match(namespace):
            raise DocumentProcessingError("Invalid namespace format.")

        filename = Path(file.filename or "untitled.txt").name
        suffix = Path(filename).suffix.lower()
        if suffix not in _ALLOWED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(_ALLOWED_EXTENSIONS))}."
            )

        max_bytes = min(cfg.max_request_body_bytes, cfg.max_document_chars * 4)
        collected = bytearray()
        while True:
            block = await file.read(65_536)
            if not block:
                break
            collected.extend(block)
            if len(collected) > max_bytes:
                raise DocumentProcessingError(f"Uploaded file exceeds limit of {max_bytes} bytes.")

        try:
            text_content = collected.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError("Uploaded file must be valid UTF-8 text.") from exc

        resolved_title = (title or Path(filename).stem.replace("-", " ").replace("_", " ")).strip()
        payload = DocumentIngestRequest(
            doc_id=doc_id,
            namespace=namespace,
            title=resolved_title or doc_id,
            content=text_content,
            source_uri=f"upload://{filename}",
        )
        return await rag.ingest_document(payload)

    @app.get(
        "/v1/documents",
        response_model=DocumentListResponse,
        tags=["Knowledge Base"],
        dependencies=[Depends(verify_api_key)],
    )
    async def list_documents(
        namespace: str = Query(default="default", pattern=NAMESPACE_PATTERN),
        store: KnowledgeStoreProtocol = Depends(get_store),
    ) -> DocumentListResponse:
        docs = await store.list_documents(namespace)
        return DocumentListResponse(
            namespace=namespace,
            total=len(docs),
            documents=[DocumentSummary(**asdict(doc)) for doc in docs],
        )

    @app.delete(
        "/v1/documents/{doc_id}",
        tags=["Knowledge Base"],
        dependencies=[Depends(verify_api_key)],
    )
    async def delete_document(
        doc_id: str,
        namespace: str = Query(default="default", pattern=NAMESPACE_PATTERN),
        store: KnowledgeStoreProtocol = Depends(get_store),
    ) -> dict[str, str]:
        if not _DOC_ID_RE.match(doc_id):
            raise DocumentProcessingError("Invalid doc_id format.")
        deleted = await store.delete_document(namespace, doc_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found in namespace '{namespace}'.",
            )
        return {"status": "deleted", "doc_id": doc_id, "namespace": namespace}

    # --- Grounded RAG Q&A Endpoints ---
    @app.post(
        "/v1/ask",
        response_model=AskResponse,
        tags=["Grounded Q&A"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def ask_knowledge_base(
        payload: AskRequest,
        rag: HybridRAGService = Depends(get_rag_service),
    ) -> AskResponse:
        return await rag.ask(payload)

    @app.post(
        "/v1/ask/stream",
        tags=["Grounded Q&A"],
        dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
    )
    async def ask_knowledge_base_stream(
        payload: AskRequest,
        request: Request,
        rag: HybridRAGService = Depends(get_rag_service),
    ) -> StreamingResponse:
        return StreamingResponse(
            rag.ask_stream(payload, is_disconnected=request.is_disconnected),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()