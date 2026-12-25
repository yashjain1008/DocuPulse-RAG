"""
Hybrid Knowledge Store (Repository Pattern: SQLite WAL + FTS5 BM25 + NumPy Vectors)
===================================================================================
Libraries: `aiosqlite` + `numpy`

Key AI Engineering Concepts:
  1. Repository Pattern (`KnowledgeStoreProtocol`):
     All RAG code talks to this abstract interface—never directly to SQLite.
     Locally on Mac you get zero-Docker persistence; in production at millions of
     chunks, you write one `PgVectorHybridStore` class implementing this exact
     Protocol without changing a single line of RAG or API logic.
  2. Dense Vector Search (Semantic):
     Embeddings are stored as compact `float32` BLOBs (768 dims = only 3 KB/chunk!).
     Because all vectors are L2-normalized, cosine similarity reduces to a single
     SIMD-accelerated NumPy matrix multiply (`matrix @ query_vec`).
  3. Sparse Lexical Search (SQLite FTS5 + BM25):
     Uses SQLite's built-in `porter unicode61 remove_diacritics 2` tokenizer for
     English stemming ("refunded" matches "refund") and accent folding.
     - CRITICAL BUG PREVENTED: Raw user text passed to `FTS5 MATCH` crashes on
       punctuation (`-`, `"`, `NEAR(`) AND uses implicit `AND` (so a natural
       question like "What is the refund window?" fails if "what" isn't in the doc!).
       `build_safe_fts5_query()` strips stopwords, quotes each token safely, and
       joins with `OR`, letting BM25 rank multi-term hits highest.
     - Remember: SQLite `bm25()` scores are NEGATIVE—more negative = better match!
"""

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any, Protocol

import aiosqlite
import numpy as np

from app.exceptions import NamespaceDimensionMismatchError

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
        "does", "for", "from", "how", "i", "if", "in", "is", "it", "me", "my",
        "of", "on", "or", "our", "please", "tell", "that", "the", "their",
        "them", "there", "these", "this", "to", "us", "was", "we", "were",
        "what", "when", "where", "which", "who", "why", "will", "with", "you",
        "your",
    }
)


@dataclass(frozen=True, slots=True)
class StoredDocument:
    doc_id: str
    namespace: str
    title: str
    content_hash: str
    source_uri: str | None
    chunk_count: int
    embedding_model: str
    embedding_dim: int
    updated_at: str


@dataclass(frozen=True, slots=True)
class ChunkWriteRecord:
    chunk_id: str
    doc_id: str
    namespace: str
    chunk_index: int
    title: str
    section_path: str
    content: str
    embedding: np.ndarray  # 1D float32 L2-normalized vector


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: str
    doc_id: str
    namespace: str
    chunk_index: int
    title: str
    section_path: str
    content: str
    score: float  # Cosine similarity for vector hits; positive BM25 magnitude for lexical hits
    rank: int  # 1-based rank within its retrieval channel


def build_safe_fts5_query(query_text: str, max_terms: int = 20) -> str:
    """
    Safely converts untrusted natural language into an FTS5 `OR` query.
    - Prevents SQLite FTS5 syntax crashes (`NEAR(`, unmatched quotes, hyphens).
    - Keeps hyphenated IDs searchable (`ERR-5042` -> `"ERR" OR "5042"`).
    - Removes noisy stopwords while preserving them if the entire query is stopwords.
    """
    raw_tokens = _TOKEN_RE.findall(query_text)
    if not raw_tokens:
        return ""

    filtered = [t for t in raw_tokens if t.lower() not in _STOPWORDS]
    tokens = filtered if filtered else raw_tokens

    # Deduplicate case-insensitively while preserving order, cap term count
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            unique_tokens.append(tok)
        if len(unique_tokens) >= max_terms:
            break

    # Double-quote every token (escaping internal quotes) so reserved words
    # like AND/OR/NOT/NEAR are treated strictly as literal search terms.
    quoted = [f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in unique_tokens]
    return " OR ".join(quoted)


class KnowledgeStoreProtocol(Protocol):
    """Abstract storage contract so SQLite can be swapped for pgvector/Qdrant."""

    async def init(self) -> None: ...
    async def close(self) -> None: ...
    async def get_document(self, namespace: str, doc_id: str) -> StoredDocument | None: ...
    async def list_documents(self, namespace: str) -> list[StoredDocument]: ...
    async def upsert_document(
        self,
        *,
        doc_id: str,
        namespace: str,
        title: str,
        content_hash: str,
        source_uri: str | None,
        metadata: dict[str, Any],
        embedding_model: str,
        embedding_dim: int,
        chunks: list[ChunkWriteRecord],
    ) -> None: ...
    async def delete_document(self, namespace: str, doc_id: str) -> bool: ...
    async def vector_search(
        self, namespace: str, query_vector: np.ndarray, top_k: int
    ) -> list[SearchHit]: ...
    async def bm25_search(
        self, namespace: str, query_text: str, top_k: int
    ) -> list[SearchHit]: ...


class SQLiteHybridStore:
    """Zero-dependency persistent Hybrid Store (SQLite WAL + FTS5 + NumPy)."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteHybridStore is not initialized. Call `await init()` first.")
        return self._conn

    async def init(self) -> None:
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(self._db_path)
        conn.row_factory = aiosqlite.Row

        # Production SQLite pragmas: WAL allows concurrent reads while writing
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA synchronous = NORMAL;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.execute("PRAGMA busy_timeout = 5000;")

        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                namespace TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                source_uri TEXT,
                metadata_json TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                embedding_model TEXT NOT NULL,
                embedding_dim INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, doc_id)
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                title TEXT NOT NULL,
                section_path TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                FOREIGN KEY (namespace, doc_id)
                    REFERENCES documents (namespace, doc_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_namespace
                ON chunks (namespace);
            CREATE INDEX IF NOT EXISTS idx_chunks_ns_doc
                ON chunks (namespace, doc_id);

            -- FTS5 virtual table for BM25 lexical search (Porter stemming + accent folding)
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                doc_id UNINDEXED,
                namespace UNINDEXED,
                title,
                content,
                tokenize='porter unicode61 remove_diacritics 2'
            );
            """
        )
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def get_document(self, namespace: str, doc_id: str) -> StoredDocument | None:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT doc_id, namespace, title, content_hash, source_uri,
                   chunk_count, embedding_model, embedding_dim, updated_at
            FROM documents
            WHERE namespace = ? AND doc_id = ?
            """,
            (namespace, doc_id),
        ) as cursor:
            row = await cursor.fetchone()
            if row is None:
                return None
            return StoredDocument(**dict(row))

    async def list_documents(self, namespace: str) -> list[StoredDocument]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT doc_id, namespace, title, content_hash, source_uri,
                   chunk_count, embedding_model, embedding_dim, updated_at
            FROM documents
            WHERE namespace = ?
            ORDER BY updated_at DESC
            """,
            (namespace,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [StoredDocument(**dict(r)) for r in rows]

    async def upsert_document(
        self,
        *,
        doc_id: str,
        namespace: str,
        title: str,
        content_hash: str,
        source_uri: str | None,
        metadata: dict[str, Any],
        embedding_model: str,
        embedding_dim: int,
        chunks: list[ChunkWriteRecord],
    ) -> None:
        """
        Atomically replaces document metadata, vector chunks, and FTS5 index rows
        in a single ACID transaction so dense and sparse indexes NEVER drift out of sync.
        """
        conn = self._require_conn()
        now_iso = datetime.now(timezone.utc).isoformat()

        async with self._write_lock:
            try:
                # 1. Remove previous FTS + chunk rows for this (namespace, doc_id)
                await conn.execute(
                    "DELETE FROM chunks_fts WHERE namespace = ? AND doc_id = ?",
                    (namespace, doc_id),
                )
                await conn.execute(
                    "DELETE FROM chunks WHERE namespace = ? AND doc_id = ?",
                    (namespace, doc_id),
                )

                # 2. Upsert parent document record (preserving original created_at on update)
                await conn.execute(
                    """
                    INSERT INTO documents (
                        namespace, doc_id, title, content_hash, source_uri,
                        metadata_json, chunk_count, embedding_model, embedding_dim,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(namespace, doc_id) DO UPDATE SET
                        title = excluded.title,
                        content_hash = excluded.content_hash,
                        source_uri = excluded.source_uri,
                        metadata_json = excluded.metadata_json,
                        chunk_count = excluded.chunk_count,
                        embedding_model = excluded.embedding_model,
                        embedding_dim = excluded.embedding_dim,
                        updated_at = excluded.updated_at
                    """,
                    (
                        namespace,
                        doc_id,
                        title,
                        content_hash,
                        source_uri,
                        json.dumps(metadata),
                        len(chunks),
                        embedding_model,
                        embedding_dim,
                        now_iso,
                        now_iso,
                    ),
                )

                # 3. Bulk insert dense vector rows + sparse FTS5 rows
                chunk_rows = [
                    (
                        c.chunk_id,
                        c.namespace,
                        c.doc_id,
                        c.chunk_index,
                        c.title,
                        c.section_path,
                        c.content,
                        np.asarray(c.embedding, dtype=np.float32).tobytes(),
                        int(c.embedding.shape[0]),
                    )
                    for c in chunks
                ]
                await conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, namespace, doc_id, chunk_index, title,
                        section_path, content, embedding, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk_rows,
                )

                fts_rows = [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.namespace,
                        f"{c.title} {c.section_path}",
                        c.content,
                    )
                    for c in chunks
                ]
                await conn.executemany(
                    """
                    INSERT INTO chunks_fts (chunk_id, doc_id, namespace, title, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    fts_rows,
                )

                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def delete_document(self, namespace: str, doc_id: str) -> bool:
        """Atomically removes a document, its chunks (via FK cascade), and FTS5 entries."""
        conn = self._require_conn()
        async with self._write_lock:
            try:
                await conn.execute(
                    "DELETE FROM chunks_fts WHERE namespace = ? AND doc_id = ?",
                    (namespace, doc_id),
                )
                cursor = await conn.execute(
                    "DELETE FROM documents WHERE namespace = ? AND doc_id = ?",
                    (namespace, doc_id),
                )
                await conn.commit()
                return cursor.rowcount > 0
            except Exception:
                await conn.rollback()
                raise

    async def vector_search(
        self, namespace: str, query_vector: np.ndarray, top_k: int
    ) -> list[SearchHit]:
        """Exact cosine similarity search over normalized float32 vectors in a namespace."""
        conn = self._require_conn()
        q_vec = np.asarray(query_vector, dtype=np.float32)
        expected_dim = int(q_vec.shape[0])

        async with conn.execute(
            """
            SELECT chunk_id, doc_id, namespace, chunk_index, title,
                   section_path, content, embedding, embedding_dim
            FROM chunks
            WHERE namespace = ?
            """,
            (namespace,),
        ) as cursor:
            rows = await cursor.fetchall()

        if not rows:
            return []

        compatible_rows = []
        vectors: list[np.ndarray] = []
        mismatched_count = 0

        for row in rows:
            if row["embedding_dim"] != expected_dim:
                mismatched_count += 1
                continue
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] != expected_dim:
                mismatched_count += 1
                continue
            compatible_rows.append(row)
            vectors.append(vec)

        if mismatched_count > 0 and not compatible_rows:
            raise NamespaceDimensionMismatchError(
                f"Stored chunks in namespace '{namespace}' do not match configured "
                f"EMBEDDING_DIM={expected_dim}. Re-ingest documents after changing embedding dimensions."
            )
        if mismatched_count > 0:
            logger.warning(
                "Skipped chunks with mismatched embedding_dim",
                extra={"namespace": namespace, "skipped": mismatched_count},
            )
        if not compatible_rows:
            return []

        # Vectorized dot product of (N, D) matrix with (D,) unit vector -> (N,) cosines
        matrix = np.vstack(vectors)
        scores = matrix @ q_vec

        k = min(top_k, len(compatible_rows))
        top_indices = np.argsort(scores)[::-1][:k]

        hits: list[SearchHit] = []
        for rank_idx, row_idx in enumerate(top_indices, start=1):
            row = compatible_rows[int(row_idx)]
            hits.append(
                SearchHit(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    namespace=row["namespace"],
                    chunk_index=row["chunk_index"],
                    title=row["title"],
                    section_path=row["section_path"],
                    content=row["content"],
                    score=float(scores[int(row_idx)]),
                    rank=rank_idx,
                )
            )
        return hits

    async def bm25_search(
        self, namespace: str, query_text: str, top_k: int
    ) -> list[SearchHit]:
        """Full-text lexical search ranked by weighted SQLite FTS5 BM25."""
        fts_query = build_safe_fts5_query(query_text)
        if not fts_query:
            return []

        conn = self._require_conn()
        # Column weights align 1:1 with chunks_fts columns:
        # (chunk_id=0, doc_id=0, namespace=0, title/section=2.0, content=1.0)
        # Note: Do NOT alias `chunks_fts` here; SQLite FTS5 requires the table name in MATCH/bm25().
        async with conn.execute(
            """
            SELECT chunk_id, bm25(chunks_fts, 0.0, 0.0, 0.0, 2.0, 1.0) AS bm25_score
            FROM chunks_fts
            WHERE chunks_fts MATCH ? AND namespace = ?
            ORDER BY bm25_score ASC
            LIMIT ?
            """,
            (fts_query, namespace, top_k),
        ) as cursor:
            fts_rows = await cursor.fetchall()

        if not fts_rows:
            return []

        ordered_ids = [r["chunk_id"] for r in fts_rows]
        score_by_id = {r["chunk_id"]: abs(float(r["bm25_score"])) for r in fts_rows}

        # Hydrate full chunk metadata in one query
        placeholders = ",".join("?" for _ in ordered_ids)
        async with conn.execute(
            f"""
            SELECT chunk_id, doc_id, namespace, chunk_index, title, section_path, content
            FROM chunks
            WHERE chunk_id IN ({placeholders})
            """,
            ordered_ids,
        ) as cursor:
            meta_rows = {r["chunk_id"]: r for r in await cursor.fetchall()}

        hits: list[SearchHit] = []
        for rank_idx, cid in enumerate(ordered_ids, start=1):
            row = meta_rows.get(cid)
            if row is None:
                continue
            hits.append(
                SearchHit(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    namespace=row["namespace"],
                    chunk_index=row["chunk_index"],
                    title=row["title"],
                    section_path=row["section_path"],
                    content=row["content"],
                    score=score_by_id[cid],
                    rank=rank_idx,
                )
            )
        return hits