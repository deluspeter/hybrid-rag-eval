"""Hybrid retrieval evaluation: BM25, dense cosine, RRF, MRR, Recall@k, nDCG@k."""

from .core import (
    BM25Okapi,
    cosine_similarity,
    mrr,
    ndcg_at_k,
    rank_ids,
    recall_at_k,
    reciprocal_rank_fusion,
    tokenize,
)

__all__ = [
    "BM25Okapi",
    "cosine_similarity",
    "mrr",
    "ndcg_at_k",
    "rank_ids",
    "recall_at_k",
    "reciprocal_rank_fusion",
    "tokenize",
]

__version__ = "0.1.0"
