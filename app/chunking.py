"""
Structure-Aware Recursive Chunking & Contextual Enrichment
==========================================================
Key AI Engineering Concepts:
  1. Why Naive Fixed-Size Splitting Fails:
     Cutting text every 500 characters slices sentences, tables, and headings in
     half—destroying semantic meaning before the embedding model even sees it.
  2. Heading-Aware Section Tracking:
     Markdown headings (`#`, `##`, `###`) build a breadcrumb `section_path`
     (e.g., "Billing Policy > Enterprise Refunds"). Even if a chunk only says
     "They receive 30 days", prepending the document title and section path
     during embedding makes the chunk self-contained ("Contextual Retrieval").
  3. Idempotent Content Hashing (`SHA-256`):
     Hashing normalized `(title, content)` lets us skip re-chunking and
     re-embedding unchanged documents—saving API latency and money.
"""

from dataclasses import dataclass
import hashlib
import re

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class TextChunk:
    chunk_index: int
    section_path: str
    content: str
    char_count: int


def compute_content_hash(title: str, content: str) -> str:
    """Deterministic SHA-256 fingerprint for idempotent document ingestion."""
    normalized = f"{title.strip()}\n\n{content.replace('\r\n', '\n').strip()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def format_chunk_for_embedding(title: str, section_path: str, content: str) -> str:
    """
    Enriches each chunk with its document title and section breadcrumb before
    embedding so pronouns and section-specific rules remain searchable.
    """
    return f"Document: {title}\nSection: {section_path}\n\n{content}"


def _split_into_sections(content: str, fallback_title: str) -> list[tuple[str, str]]:
    """Splits Markdown/plain text into `(section_path, body_text)` pairs."""
    lines = content.replace("\r\n", "\n").split("\n")
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            path = " > ".join(h for _, h in heading_stack) if heading_stack else fallback_title
            sections.append((path, text))
        buffer.clear()

    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            heading_text = match.group(2).strip()
            # Pop deeper or sibling headings so the breadcrumb reflects hierarchy
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
        else:
            buffer.append(line)

    flush()
    return sections


def _split_oversized_unit(text: str, max_chars: int) -> list[str]:
    """
    Recursively splits a block larger than `max_chars`:
    paragraphs -> sentences -> words -> hard character slice (for long URLs/IDs).
    """
    if len(text) <= max_chars:
        return [text]

    # 1. Try sentence boundaries
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        pieces: list[str] = []
        for s in sentences:
            if len(s) <= max_chars:
                pieces.append(s)
            else:
                pieces.extend(_split_by_words_or_chars(s, max_chars))
        return pieces

    # 2. Fallback to words / hard character slices
    return _split_by_words_or_chars(text, max_chars)


def _split_by_words_or_chars(text: str, max_chars: int) -> list[str]:
    words = text.split()
    pieces: list[str] = []
    current = ""

    for word in words:
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            # Hard-slice unbroken strings (like base64 or long URLs)
            for start in range(0, len(word), max_chars):
                pieces.append(word[start : start + max_chars])
            continue

        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = word

    if current:
        pieces.append(current)
    return pieces


def _pack_units_with_overlap(
    units: list[str], chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Greedily packs atomic text units into chunks while preserving tail overlap."""
    chunks: list[str] = []
    current = ""

    for unit in units:
        separator = "\n\n" if current else ""
        if len(current) + len(separator) + len(unit) <= chunk_size:
            current = f"{current}{separator}{unit}"
        else:
            if current:
                chunks.append(current.strip())
                # Carry over trailing overlap characters at a clean word boundary
                if chunk_overlap > 0:
                    tail = current[-chunk_overlap:].lstrip()
                    # Trim partial leading word if cut mid-word
                    if len(current) > chunk_overlap and " " in tail:
                        tail = tail.split(" ", 1)[1].strip()
                    if tail and len(tail) + 2 + len(unit) <= chunk_size:
                        current = f"{tail}\n\n{unit}"
                        continue
            current = unit

    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_markdown_document(
    content: str,
    title: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[TextChunk]:
    """
    Main chunking entrypoint. Guarantees:
      - Every chunk respects `chunk_size` (safe for Gemini's 2,048-token embedding limit).
      - No empty chunks and no infinite loops.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size.")

    sections = _split_into_sections(content, fallback_title=title)
    result: list[TextChunk] = []
    idx = 0

    for section_path, body in sections:
        raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
        atomic_units: list[str] = []
        for para in raw_paragraphs:
            atomic_units.extend(_split_oversized_unit(para, chunk_size))

        packed = _pack_units_with_overlap(atomic_units, chunk_size, chunk_overlap)
        for chunk_text in packed:
            result.append(
                TextChunk(
                    chunk_index=idx,
                    section_path=section_path,
                    content=chunk_text,
                    char_count=len(chunk_text),
                )
            )
            idx += 1

    if not result:
        raise ValueError("Document produced zero indexable text chunks.")
    return result