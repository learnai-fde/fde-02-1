"""Simplified lexical baseline, vector search, RRF fusion, and reranking."""

from __future__ import annotations

import math
import re
from typing import Callable

from fde_02_1.schemas import DocumentChunk, RankedChunk

PairwiseScorer = Callable[[str, str], float]


def _tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric/underscore tokens."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def lexical_search(
    query: str,
    chunks: list[DocumentChunk],
    top_k: int = 5,
) -> list[RankedChunk]:
    """Score chunks using a simplified length-normalized token-overlap baseline."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    q_tokens = set(_tokenize(query))
    if not q_tokens or not chunks:
        return []

    scored: list[RankedChunk] = []
    for chunk in chunks:
        c_tokens = _tokenize(chunk.text)
        if not c_tokens:
            continue
        overlap_hits = sum(1 for tok in c_tokens if tok in q_tokens)
        if overlap_hits == 0:
            continue
        score = overlap_hits / math.sqrt(len(c_tokens))
        scored.append(
            RankedChunk(chunk_id=chunk.chunk_id, score=score, text=chunk.text)
        )

    scored.sort(key=lambda item: (-item.score, item.chunk_id))
    return scored[:top_k]


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length non-empty vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError("Vectors must be non-empty and have matching dimensions")
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def vector_search(
    query_embedding: list[float],
    chunks: list[DocumentChunk],
    top_k: int = 5,
) -> list[RankedChunk]:
    """Rank chunks by cosine similarity against a query embedding."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not query_embedding:
        raise ValueError("query_embedding must not be empty")
    for val in query_embedding:
        if not math.isfinite(val):
            raise ValueError("query_embedding element must be finite")
    if not chunks:
        return []

    expected_dim = len(query_embedding)
    for chunk in chunks:
        if not chunk.embedding:
            raise ValueError(f"Chunk {chunk.chunk_id} is missing an embedding")
        if len(chunk.embedding) != expected_dim:
            raise ValueError(
                f"Chunk {chunk.chunk_id} embedding dimension {len(chunk.embedding)} "
                f"does not match query dimension {expected_dim}"
            )

    scored: list[RankedChunk] = []
    for chunk in chunks:
        sim = _cosine_similarity(query_embedding, chunk.embedding)
        scored.append(
            RankedChunk(chunk_id=chunk.chunk_id, score=sim, text=chunk.text)
        )

    scored.sort(key=lambda item: (-item.score, item.chunk_id))
    return scored[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: list[list[RankedChunk]],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[RankedChunk]:
    """Merge duplicate-free ranked result lists using Reciprocal Rank Fusion (RRF)."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")

    for ranked in ranked_lists:
        seen_ids: set[str] = set()
        for item in ranked:
            if item.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id in ranked list: {item.chunk_id}")
            seen_ids.add(item.chunk_id)

    fused_scores: dict[str, float] = {}
    chunk_texts: dict[str, str] = {}

    for ranked in ranked_lists:
        for rank_idx, item in enumerate(ranked, start=1):
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank_idx)
            )
            chunk_texts[item.chunk_id] = item.text

    merged = [
        RankedChunk(chunk_id=cid, score=score, text=chunk_texts[cid])
        for cid, score in fused_scores.items()
    ]
    merged.sort(key=lambda item: (-item.score, item.chunk_id))
    return merged[:top_k]


def rerank_candidates(
    query: str,
    candidates: list[RankedChunk],
    scorer: PairwiseScorer,
    top_k: int = 5,
) -> list[RankedChunk]:
    """Re-score candidate chunks with a second-stage pairwise relevance scorer."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not candidates:
        return []

    rescored: list[RankedChunk] = []
    for item in candidates:
        rel_score = scorer(query, item.text)
        if not math.isfinite(rel_score):
            raise ValueError("Reranker returned a non-finite score")
        rescored.append(
            RankedChunk(chunk_id=item.chunk_id, score=rel_score, text=item.text)
        )

    rescored.sort(key=lambda item: (-item.score, item.chunk_id))
    return rescored[:top_k]
