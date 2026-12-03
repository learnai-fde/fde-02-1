# fde-02-1: Chunking, Hybrid Search & Reranking

Companion repository for LearnAI.dev: FDE Roadmap, Module 02.1.

## What This Project Demonstrates

- Overlap-aware chunking: Splits text into bounded word windows with configurable overlap and traceable chunk IDs.
- Hybrid retrieval: Combines lexical overlap scoring and dense cosine vector similarity via Reciprocal Rank Fusion (RRF).
- Second-stage reranking and benchmarks: Re-scores top hybrid candidates and measures Recall@k and MRR@k across pipelines.

## Project Structure

```text
fde-02-1/
├── .github/
│   └── workflows/
│       └── pytest.yml
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── src/
│   └── fde_02_1/
│       ├── __init__.py
│       ├── benchmark.py
│       ├── chunking.py
│       ├── retrieval.py
│       └── schemas.py
└── tests/
    ├── test_benchmark.py
    └── test_retrieval.py
