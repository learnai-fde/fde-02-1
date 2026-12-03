"""Tests for retrieval pipeline benchmarking with Recall@k and MRR@k."""

import pytest

from fde_02_1.benchmark import benchmark_retrieval_pipelines
from fde_02_1.retrieval import (
    lexical_search,
    reciprocal_rank_fusion,
    rerank_candidates,
    vector_search,
)
from fde_02_1.schemas import DocumentChunk, EvalQuery


def test_benchmark_retrieval_pipelines_progresses_recall_and_mrr() -> None:
    corpus = [
        DocumentChunk(
            chunk_id="c-auth-code",
            doc_id="d1",
            chunk_index=0,
            text="OAuth refresh fails with ERR_TOKEN_REVOKED after password rotation.",
            embedding=[0.3, 0.9],
        ),
        DocumentChunk(
            chunk_id="c-auth-concept",
            doc_id="d2",
            chunk_index=0,
            text="Session sign-in breaks when credentials are updated by the user.",
            embedding=[0.98, 0.02],
        ),
        DocumentChunk(
            chunk_id="c-billing",
            doc_id="d3",
            chunk_index=0,
            text="Invoice PDF download link expires after 24 hours.",
            embedding=[0.0, 1.0],
        ),
    ]

    queries = [
        EvalQuery(
            query_id="q1",
            query_text="ERR_TOKEN_REVOKED password rotation",
            expected_chunk_ids=["c-auth-code", "c-auth-concept"],
        )
    ]
    query_vec = [1.0, 0.0]

    def lex_pipe(q: str, top_k: int):
        return lexical_search(q, corpus, top_k=top_k)

    def vec_pipe(_q: str, top_k: int):
        return vector_search(query_vec, corpus, top_k=top_k)

    def hybrid_pipe(q: str, top_k: int):
        return reciprocal_rank_fusion([lex_pipe(q, 3), vec_pipe(q, 3)], top_k=top_k)

    def reranked_pipe(q: str, top_k: int):
        candidates = hybrid_pipe(q, 3)
        return rerank_candidates(
            q,
            candidates,
            lambda query, text: 5.0 if "ERR_TOKEN_REVOKED" in text else 1.0,
            top_k=top_k,
        )

    results = benchmark_retrieval_pipelines(
        queries=queries,
        pipelines={
            "lexical": lex_pipe,
            "vector": vec_pipe,
            "hybrid": hybrid_pipe,
            "reranked": reranked_pipe,
        },
        k=2,
    )

    assert results["lexical"].recall_at_k == pytest.approx(0.5)
    assert results["vector"].recall_at_k == pytest.approx(0.5)
    assert results["hybrid"].recall_at_k == pytest.approx(1.0)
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
