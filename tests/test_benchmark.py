"""Tests for Recall@k and MRR@k metric math and controlled pipeline fixtures."""

import pytest

from fde_02_1.benchmark import benchmark_retrieval_pipelines
from fde_02_1.schemas import EvalQuery, RankedChunk


def test_metric_calculations_independently() -> None:
    queries = [
        EvalQuery(
            query_id="q1",
            query_text="four relevant chunks test",
            expected_chunk_ids=["r-1", "r-2", "r-3", "r-4"],
        )
    ]

    def partial_top_3(_q: str, _top_k: int) -> list[RankedChunk]:
        return [
            RankedChunk(chunk_id="noise-1", score=0.9, text="Noise"),
            RankedChunk(chunk_id="r-2", score=0.8, text="Relevant 2"),
            RankedChunk(chunk_id="r-4", score=0.7, text="Relevant 4"),
            RankedChunk(chunk_id="r-1", score=0.6, text="Relevant 1"),
            RankedChunk(chunk_id="r-3", score=0.5, text="Relevant 3"),
        ]

    # Top k=3 evaluates ["noise-1", "r-2", "r-4"]:
    # 2 of 4 expected chunks appear in top 3 -> recall_at_3 = 0.5
    # First relevant chunk in top 3 is "r-2" at 1-based rank 2 -> mrr_at_3 = 0.5
    res = benchmark_retrieval_pipelines(
        queries=queries,
        pipelines={"top3_fixture": partial_top_3},
        k=3,
    )
    assert res["top3_fixture"].recall_at_k == pytest.approx(0.5)
    assert res["top3_fixture"].mrr_at_k == pytest.approx(0.5)


def test_controlled_pipeline_fixture_comparison() -> None:
    queries = [
        EvalQuery(
            query_id="q1",
            query_text="token revocation timeout",
            expected_chunk_ids=["c-1", "c-2"],
        )
    ]

    def lexical_fixture(_q: str, top_k: int) -> list[RankedChunk]:
        items = [
            RankedChunk(chunk_id="c-1", score=0.9, text="Exact token error"),
            RankedChunk(chunk_id="c-other", score=0.5, text="Other doc"),
        ]
        return items[:top_k]

    def vector_fixture(_q: str, top_k: int) -> list[RankedChunk]:
        items = [
            RankedChunk(chunk_id="c-other", score=0.95, text="Semantic neighbor"),
            RankedChunk(chunk_id="c-2", score=0.8, text="Semantic timeout"),
        ]
        return items[:top_k]

    def hybrid_fixture(_q: str, top_k: int) -> list[RankedChunk]:
        items = [
            RankedChunk(chunk_id="c-other", score=0.032, text="Shared top-1"),
            RankedChunk(chunk_id="c-1", score=0.016, text="Exact token error"),
            RankedChunk(chunk_id="c-2", score=0.016, text="Semantic timeout"),
        ]
        return items[:top_k]

    def reranked_fixture(_q: str, top_k: int) -> list[RankedChunk]:
        items = [
            RankedChunk(chunk_id="c-1", score=9.5, text="Best match"),
            RankedChunk(chunk_id="c-2", score=8.0, text="Second match"),
            RankedChunk(chunk_id="c-other", score=1.0, text="Lower match"),
        ]
        return items[:top_k]

    results = benchmark_retrieval_pipelines(
        queries=queries,
        pipelines={
            "lexical": lexical_fixture,
            "vector": vector_fixture,
            "hybrid": hybrid_fixture,
            "reranked": reranked_fixture,
        },
        k=2,
    )

    assert results["lexical"].recall_at_k == pytest.approx(0.5)
    assert results["lexical"].mrr_at_k == pytest.approx(1.0)
    assert results["vector"].recall_at_k == pytest.approx(0.5)
    assert results["vector"].mrr_at_k == pytest.approx(0.5)
    assert results["hybrid"].recall_at_k == pytest.approx(0.5)
    assert results["reranked"].recall_at_k == pytest.approx(1.0)
    assert results["reranked"].mrr_at_k == pytest.approx(1.0)


def test_benchmark_empty_queries_and_validation() -> None:
    empty_res = benchmark_retrieval_pipelines(
        queries=[],
        pipelines={"empty": lambda _q, _k: []},
        k=3,
    )
    assert empty_res["empty"].query_count == 0
    assert empty_res["empty"].recall_at_k == 0.0
    assert empty_res["empty"].mrr_at_k == 0.0

    with pytest.raises(ValueError):
        benchmark_retrieval_pipelines([], {}, k=3)
    with pytest.raises(ValueError):
        benchmark_retrieval_pipelines([], {"p": lambda _q, _k: []}, k=0)
