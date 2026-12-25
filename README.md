# DocuPulse RAG

A lightweight, production-oriented **Hybrid RAG** (Retrieval-Augmented Generation) API and built-in web UI powered by **FastAPI**, **SQLite (WAL + FTS5)**, and **Google Gemini**.

It combines **dense vector search** (`gemini-embedding-001`) with **sparse BM25 keyword search** (SQLite FTS5) using **Reciprocal Rank Fusion (RRF)**, enforces grounded citations, defends against indirect prompt injection, and streams responses over Server-Sent Events (SSE).

---

## Features

- **Hybrid Retrieval + RRF Fusion**: Combines semantic vector similarity and BM25 lexical search (`reciprocal_rank_fusion`) with configurable `RRF_K` and `MIN_VECTOR_SIMILARITY` abstention gating.
- **Grounded Answers & Citation Auditor**: Enforces structured JSON output (`GroundedModelOutput`) on `/v1/ask` and strips hallucinated citation IDs in Python before returning responses.
- **Real-Time SSE Streaming**: Streams `sources` → `token` → `done` (with TTFT and token telemetry) on `/v1/ask/stream`.
- **Idempotent Ingestion & Multi-Tenant Namespaces**: Content-hash deduplication skips re-embedding unchanged documents; `namespace` isolates documents and queries per tenant/collection.
- **Prompt-Injection Defense**: Escapes and fences both retrieved context (`<untrusted_context>`) and user questions (`<user_question>`).
- **Zero-Dependency Web UI**: Single-file HTML/CSS/JS frontend served at `/` for uploading `.md`/`.txt` files, pasting text, managing documents, and asking questions in Stream or Audited mode.
- **Hardened API**: `X-API-Key` constant-time auth, sliding-window rate limiting, pure-ASGI request body size limits, structured JSON logs, and `/health` + `/ready` probes.

---

## Project Structure

```text
docupulse-rag/
├── app/
│   ├── main.py             # FastAPI app factory, routes, global error handlers
│   ├── config.py           # Pydantic-settings config & validation
│   ├── rag_service.py      # Hybrid retrieval, RRF fusion, abstention, citation auditor
│   ├── llm_service.py      # Google GenAI SDK client (embeddings, generation, streaming)
│   ├── store.py            # Async SQLite WAL store (vectors + FTS5 BM25 index)
│   ├── chunking.py         # Markdown/text chunking with overlap
│   ├── prompts.py          # Grounded prompts & XML fence escaping
│   ├── schemas.py          # Request/response & Gemini structured output schemas
│   ├── security.py         # X-API-Key auth, rate limiter, size-limit & security headers
│   ├── exceptions.py       # Domain exceptions mapped to HTTP status codes
│   ├── logging_config.py   # Structured JSON logging with request_id context
│   └── static/
│       └── index.html      # Lightweight single-file Web UI served at /
├── tests/
│   └── test_rag_api.py     # Offline ($0 API cost) pytest suite
├── evals/
│   └── run_evals.py        # Golden-dataset RAG evaluation harness (uses Gemini API)
├── .env.example            # Environment variable template with descriptions
├── requirements.txt        # Python dependencies
└── Dockerfile              # Multi-stage non-root Docker build
```

---

## Prerequisites

- **Python 3.12+** (tested on Python 3.13)
- A **Google AI Studio API key** (`GEMINI_API_KEY`) from [Google AI Studio](https://aistudio.google.com/apikey)

---

## Quick Start (Local)

### 1. Clone & create a virtual environment

```bash
git clone <your-repo-url>
cd docupulse-rag

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Generate a strong `APP_API_KEY` (used in the `X-API-Key` header and Web UI):

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(32))"
```

Update `.env`:
- `GEMINI_API_KEY` — your Google AI Studio API key
- `APP_API_KEY` — the secret you just generated

> **Note:** Never commit `.env` or `data/` to git (both are already in `.gitignore`).

### 3. Run the server

```bash
uvicorn app.main:app --reload --port 8000
```

- **Web UI:** [http://127.0.0.1:8000/](http://127.0.0.1:8000/) (enter your `APP_API_KEY` in the top-right **API Key** field)
- **Swagger Docs (non-production):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health / Readiness:** `GET /health` and `GET /ready`

---

## API Endpoints

All `/v1/*` endpoints require the `X-API-Key: <APP_API_KEY>` header.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Built-in Web UI |
| `GET` | `/health` | Liveness probe (unauthenticated) |
| `GET` | `/ready` | Readiness probe (unauthenticated) |
| `POST` | `/v1/documents` | Ingest or update a document via JSON (idempotent by `namespace` + `doc_id`) |
| `POST` | `/v1/documents/upload` | Upload a UTF-8 `.txt`, `.md`, or `.markdown` file |
| `GET` | `/v1/documents?namespace=default` | List indexed documents in a namespace |
| `DELETE` | `/v1/documents/{doc_id}?namespace=default` | Delete a document and its chunks/vectors/FTS5 entries |
| `POST` | `/v1/ask` | Grounded Hybrid RAG Q&A with audited citations & telemetry |
| `POST` | `/v1/ask/stream` | Real-time SSE streaming Q&A (`sources` → `token` → `done`) |

### Example `curl` workflow

```bash
export APP_API_KEY="your-app-api-key"

# 1. Ingest a document
curl -X POST http://127.0.0.1:8000/v1/documents \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $APP_API_KEY" \
  -d '{
    "doc_id": "refund-policy",
    "namespace": "default",
    "title": "Billing Policy",
    "content": "# Refunds\n\nEnterprise accounts receive a 30-day refund window on annual plans."
  }'

# 2. Ask a grounded question
curl -X POST http://127.0.0.1:8000/v1/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $APP_API_KEY" \
  -d '{
    "question": "What is the enterprise refund window?",
    "namespace": "default",
    "top_k": 5
  }'
```

---

## Configuration

All settings are documented with valid ranges in [.env.example](.env.example) and validated at startup in [app/config.py](app/config.py):

- **Models & Embeddings**: `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`, `EMBEDDING_DIM` (`128`–`3072`, default `768`), `EMBEDDING_BATCH_SIZE` (`1`–`100`, default `50`)
- **Chunking & Retrieval**: `CHUNK_SIZE_CHARS`, `CHUNK_OVERLAP_CHARS`, `RETRIEVAL_TOP_K`, `RETRIEVAL_CANDIDATES_PER_CHANNEL`, `RRF_K`, `MIN_VECTOR_SIMILARITY`, `MAX_CONTEXT_CHARS`, `MAX_DOCUMENT_CHARS`
- **Runtime & Security**: `APP_ENV` (`development` | `staging` | `production`), `LOG_LEVEL`, `GEMINI_TIMEOUT_SECONDS`, `MAX_CONCURRENT_LLM_CALLS`, `MAX_REQUEST_BODY_BYTES`, `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`, `ALLOWED_ORIGINS`

> **Important:** Do not change `EMBEDDING_DIM` after indexing documents without re-ingesting them, as stored vector dimensions must match the runtime configuration.

---

## Testing & Evals

### Offline Unit & API Tests ($0 API cost)

Uses a deterministic local stub in [tests/test_rag_api.py](tests/test_rag_api.py) — no Gemini API calls are made:

```bash
pytest -v
```

### Live RAG Evaluation Suite (uses Gemini API)

Measures Retrieval Recall@K, MRR, citation validity, abstention accuracy, and prompt-injection resistance against your configured `.env` models:

```bash
python3 -m evals.run_evals
```

---

## Docker

Build and run with a persistent volume for the SQLite database:

```bash
docker build -t docupulse-rag .
docker run --rm -p 8000:8000 \
  --env-file .env \
  -v "$(pwd)/data:/app/data" \
  docupulse-rag
```
