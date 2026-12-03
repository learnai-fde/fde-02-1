"""Pydantic schemas for document chunks, ranked retrieval results, and benchmarks."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _require_finite(value: float, field_name: str) -> float:
    """Reject NaN and infinite floating-point values."""
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    return value


class DocumentChunk(BaseModel):
    """Chunked document segment with optional dense vector embedding."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    embedding: list[float] = Field(default_factory=list)

    @field_validator("embedding")
    @classmethod
    def _validate_finite_embedding(cls, values: list[float]) -> list[float]:
        for val in values:
            _require_finite(val, "embedding element")
        return values


class RankedChunk(BaseModel):
    """Retrieved or reranked chunk with score."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: str = Field(min_length=1)
    score: float
    text: str = Field(min_length=1)

    @field_validator("score")
    @classmethod
    def _validate_finite_score(cls, value: float) -> float:
        return _require_finite(value, "score")


class EvalQuery(BaseModel):
    """Benchmark query with unique, non-empty expected relevant chunk IDs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query_id: str = Field(min_length=1)
    query_text: str = Field(min_length=1)
    expected_chunk_ids: list[str] = Field(min_length=1)

    @field_validator("expected_chunk_ids")
    @classmethod
    def _validate_unique_non_empty_ids(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        for cid in values:
            if not cid.strip():
                raise ValueError("expected_chunk_ids must contain non-empty IDs")
            if cid in seen:
                raise ValueError(f"Duplicate expected chunk_id: {cid}")
            seen.add(cid)
        return values


class BenchmarkSummary(BaseModel):
    """Aggregated Recall@k and MRR@k metrics for a retrieval pipeline."""

    model_config = ConfigDict(extra="forbid", strict=True)

    pipeline_name: str = Field(min_length=1)
    query_count: int = Field(ge=0)
    k: int = Field(ge=1)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr_at_k: float = Field(ge=0.0, le=1.0)
