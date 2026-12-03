"""Retrieval benchmarking helpers for Recall@k and MRR@k."""

from __future__ import annotations

from typing import Callable

from fde_02_1.schemas import BenchmarkSummary, EvalQuery, RankedChunk

RetrievalPipeline = Callable[[str, int], list[RankedChunk]]


def benchmark_retrieval_pipelines(
    queries: list[EvalQuery],
    pipelines: dict[str, RetrievalPipeline],
    k: int = 3,
) -> dict[str, BenchmarkSummary]:
    """Evaluate named retrieval pipelines across queries and report Recall@k and MRR@k."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not pipelines:
        raise ValueError("pipelines must not be empty")

    summaries: dict[str, BenchmarkSummary] = {}
    for name, pipeline_fn in pipelines.items():
        if not queries:
            summaries[name] = BenchmarkSummary(
                pipeline_name=name,
                query_count=0,
                k=k,
                recall_at_k=0.0,
                mrr_at_k=0.0,
            )
            continue

        total_recall = 0.0
        total_rr = 0.0
        for query in queries:
            expected_set = set(query.expected_chunk_ids)
            top_results = pipeline_fn(query.query_text, k)[:k]
            retrieved_ids = [item.chunk_id for item in top_results]

            hits = len(expected_set.intersection(retrieved_ids))
            total_recall += hits / len(expected_set)

            rr = 0.0
            for rank_idx, cid in enumerate(retrieved_ids, start=1):
                if cid in expected_set:
                    rr = 1.0 / rank_idx
                    break
            total_rr += rr

        count = len(queries)
        summaries[name] = BenchmarkSummary(
            pipeline_name=name,
            query_count=count,
            k=k,
            recall_at_k=total_recall / count,
            mrr_at_k=total_rr / count,
        )

    return summaries
