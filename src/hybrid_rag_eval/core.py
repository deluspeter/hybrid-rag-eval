"""BM25, dense cosine ranking, reciprocal rank fusion, and retrieval metrics."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Mapping, Sequence

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric characters."""
    return _TOKEN.findall(text.lower())


class BM25Okapi:
    """Okapi BM25 with the non-negative IDF variant log(1 + (N - n + 0.5) / (n + 0.5))."""

    def __init__(self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        self.k1 = float(k1)
        self.b = float(b)
        self.corpus = [list(doc) for doc in corpus]
        self.n_docs = len(self.corpus)
        self.doc_len = [len(doc) for doc in self.corpus]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.tf = [Counter(doc) for doc in self.corpus]
        df: Counter[str] = Counter()
        for doc in self.corpus:
            df.update(set(doc))
        self.df = df

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))

    def score(self, query: Sequence[str], index: int) -> float:
        if index < 0 or index >= self.n_docs:
            raise IndexError("document index out of range")
        score = 0.0
        dl = self.doc_len[index]
        freqs = self.tf[index]
        length_norm = (dl / self.avgdl) if self.avgdl else 0.0
        for term in query:
            freq = freqs.get(term, 0)
            if freq == 0:
                continue
            denom = freq + self.k1 * (1.0 - self.b + self.b * length_norm)
            score += self.idf(term) * (freq * (self.k1 + 1.0)) / denom
        return score

    def scores(self, query: Sequence[str]) -> list[float]:
        return [self.score(query, i) for i in range(self.n_docs)]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("embedding dimensions differ")
    if not a:
        raise ValueError("embedding is empty")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def rank_ids(ids: Sequence[str], scores: Sequence[float]) -> list[str]:
    """Sort ids by score descending, breaking ties by id ascending."""
    if len(ids) != len(scores):
        raise ValueError("ids and scores length differ")
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    return [ids[i] for i in order]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: float = 60.0,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists. Rank is 1-based. Returns (id, score) sorted best first."""
    if k < 0:
        raise ValueError("rrf k must be >= 0")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
    return [(doc_id, scores[doc_id]) for doc_id in ordered]


def _relevant_set(relevant: Iterable[str] | Mapping[str, float]) -> set[str]:
    if isinstance(relevant, Mapping):
        return {doc_id for doc_id, gain in relevant.items() if float(gain) > 0}
    return set(relevant)


def mrr(ranked: Sequence[str], relevant: Iterable[str] | Mapping[str, float]) -> float:
    rel = _relevant_set(relevant)
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def recall_at_k(
    ranked: Sequence[str],
    relevant: Iterable[str] | Mapping[str, float],
    k: int,
) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    rel = _relevant_set(relevant)
    if not rel:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in rel)
    return hits / len(rel)


def _dcg(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(i + 1) for i, gain in enumerate(gains, start=1))


def ndcg_at_k(
    ranked: Sequence[str],
    relevant: Iterable[str] | Mapping[str, float],
    k: int,
) -> float:
    """Binary nDCG, or graded nDCG when relevant is a mapping of id to gain."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if isinstance(relevant, Mapping):
        gains_map = {doc_id: float(gain) for doc_id, gain in relevant.items()}
        gains = [gains_map.get(doc_id, 0.0) for doc_id in ranked[:k]]
        ideal = sorted((g for g in gains_map.values() if g > 0), reverse=True)[:k]
    else:
        rel = set(relevant)
        gains = [1.0 if doc_id in rel else 0.0 for doc_id in ranked[:k]]
        ideal = [1.0] * min(k, len(rel))
    idcg = _dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return _dcg(gains) / idcg


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
