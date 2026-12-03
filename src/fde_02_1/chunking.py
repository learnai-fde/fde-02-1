"""Deterministic word-window chunking with configurable overlap."""

from __future__ import annotations

from fde_02_1.schemas import DocumentChunk


def chunk_text_words(
    doc_id: str,
    text: str,
    chunk_size: int = 80,
    overlap: int = 20,
) -> list[DocumentChunk]:
    """Split text into overlapping word-bounded chunks."""
    if not doc_id.strip():
        raise ValueError("doc_id must not be empty")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[DocumentChunk] = []
    idx = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunk_body = " ".join(window)
        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc_id}::chunk-{idx}",
                doc_id=doc_id,
                chunk_index=idx,
                text=chunk_body,
            )
        )
        idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks
