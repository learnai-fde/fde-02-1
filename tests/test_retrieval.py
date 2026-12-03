"""Tests for chunking, lexical baseline, vector search, RRF fusion, and reranking."""

import pytest
from pydantic import ValidationError

from fde_02_1.chunking import chunk_text_words
from fde_02_1.retrieval import (
    lexical_search,
    reciprocal_rank_fusion,
    rerank_candidates,
    vector_search,
)
from fde_02_1.schemas import DocumentChunk, EvalQuery, RankedChunk


def test_chunk_text_words_overlap_and_validation() -> None:
    text = " ".join(f"word{i}" for i in range(10))
    chunks = chunk_text_words("doc-1", text, chunk_size=4, overlap=2)
    assert [c.chunk_id for c in chunks] == [
        "doc-1::chunk-0",
        "doc-1::chunk-1",
        "doc-1::chunk-2",
        "doc-1::chunk-3",
    ]
    assert chunks[0].text == "word0 word1 word2 word3"
    assert chunks[1].text == "word2 word3 word4 word5"
    assert chunks[3].text == "word6 word7 word8 word9"

    with pytest.raises(ValueError):
        chunk_text_words("doc-1", text, chunk_size=4, overlap=4)


def test_eval_query_rejects_duplicate_or_blank_expected_ids() -> None:
    with pytest.raises(ValidationError):
        EvalQuery(
            query_id="q1",
            query_text="sample query",
            expected_chunk_ids=["c-1", "c-1"],
        )
    with pytest.raises(ValidationError):
        EvalQuery(
            query_id="q1",
            query_text="sample query",
            expected_chunk_ids=["   "],
        )


def test_rrf_rejects_duplicate_chunk_ids_within_single_list() -> None:
    dup_list = [
        RankedChunk(chunk_id="c-1", score=0.9, text="First chunk"),
        RankedChunk(chunk_id="c-1", score=0.5, text="First chunk"),
    ]
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([dup_list], top_k=2)


def test_hybrid_rrf_and_second_stage_reranking() -> None:
    chunks = [
        DocumentChunk(
            chunk_id="c-exact-code",
            doc_id="d1",
            chunk_index=0,
            text="Gateway returned ERR_504_TIMEOUT during upstream pool drain.",
            embedding=[0.0, 1.0],
        ),
        DocumentChunk(
            chunk_id="c-semantic-match",
            doc_id="d2",
            chunk_index=0,
            text="Upstream service stalled and stopped answering requests.",
            embedding=[0.95, 0.05],
        ),
        DocumentChunk(
            chunk_id="c-unrelated",
            doc_id="d3",
            chunk_index=0,
            text="Reset user password via self-service email link.",
            embedding=[0.0, 1.0],
        ),
    ]

    lex = lexical_search("ERR_504_TIMEOUT", chunks, top_k=3)
    vec = vector_search([1.0, 0.0], chunks, top_k=3)
    assert lex[0].chunk_id == "c-exact-code"
    assert vec[0].chunk_id == "c-semantic-match"

    hybrid = reciprocal_rank_fusion([lex, vec], top_k=3, rrf_k=60)
    assert {item.chunk_id for item in hybrid[:2]} == {"c-exact-code", "c-semantic-match"}

    def pairwise_scorer(query: str, text: str) -> float:
        return 10.0 if ("ERR_504_TIMEOUT" in query and "ERR_504_TIMEOUT" in text) else 1.0

    reranked = rerank_candidates("Fix ERR_504_TIMEOUT", hybrid, pairwise_scorer, top_k=2)
    assert reranked[0].chunk_id == "c-exact-code"
