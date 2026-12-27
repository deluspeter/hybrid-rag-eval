# hybrid-rag-eval

Zero-dependency pure-Python library and CLI for BM25, dense cosine, Reciprocal Rank Fusion (RRF), and MRR / Recall@k / nDCG@k retrieval evaluation.

BM25 uses the Okapi term-frequency formula with the non-negative IDF `log(1 + (N - n + 0.5) / (n + 0.5))`. Dense ranking is cosine similarity over caller-supplied embeddings. RRF adds `1 / (k + rank)` across ranked lists, with 1-based ranks and a default `k` of 60. Ties break by document id.

## Install

```bash
python -m pip install -e .
```

Or run from a checkout without installing:

```bash
PYTHONPATH=src python -m hybrid_rag_eval --help
```

## Input

A JSON object with `documents` and `queries`. Each document has an `id` and `text`. Add an `embedding` on every document and every query to also rank by dense cosine and to fuse the two lists with RRF. `relevant` is a list of document ids, or a mapping of id to graded gain for nDCG.

See `examples/tiny-retrieval.json`.

## CLI

```bash
hybrid-rag-eval examples/tiny-retrieval.json
hybrid-rag-eval examples/tiny-retrieval.json --format markdown
hybrid-rag-eval examples/tiny-retrieval.json --format json --k 3
```

## Example output

The numbers below come from running this repository on `examples/tiny-retrieval.json`, a tiny self-contained example with hand-written passages and embeddings. They are not model benchmark scores.

```text
$ PYTHONPATH=src python -m hybrid_rag_eval examples/tiny-retrieval.json
hybrid-rag-eval
documents=6 queries=3 k=3 rrf_k=60

summary (mean over queries)
bm25: MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
dense: MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
rrf: MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000

query q1: retrieval passages hybrid search
  bm25: d2 > d5 > d1 > d3 > d4 > d6
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
  dense: d2 > d5 > d3 > d6 > d1 > d4
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
  rrf: d2 > d5 > d3 > d1 > d6 > d4
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000

query q2: agent memory notes
  bm25: d3 > d1 > d2 > d4 > d5 > d6
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
  dense: d3 > d5 > d2 > d6 > d1 > d4
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
  rrf: d3 > d2 > d1 > d5 > d4 > d6
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000

query q3: long context attention window
  bm25: d1 > d6 > d2 > d3 > d4 > d5
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
  dense: d1 > d6 > d3 > d5 > d2 > d4
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
  rrf: d1 > d6 > d3 > d2 > d5 > d4
    MRR=1.0000 Recall@3=1.0000 nDCG@3=1.0000
```

## Library

```python
from hybrid_rag_eval import BM25Okapi, reciprocal_rank_fusion, mrr, recall_at_k, ndcg_at_k, tokenize

docs = [tokenize("retrieval memory"), tokenize("byte pair merges")]
model = BM25Okapi(docs)
print(model.scores(tokenize("retrieval")))

fused = reciprocal_rank_fusion([["d2", "d5", "d1"], ["d2", "d1", "d5"]])
ranked = [doc_id for doc_id, _score in fused]
print(mrr(ranked, ["d2"]), recall_at_k(ranked, ["d2", "d5"], 2), ndcg_at_k(ranked, ["d2", "d5"], 2))
```

## Metrics

- MRR: reciprocal rank of the first relevant document, or 0 if none is retrieved.
- Recall@k: relevant documents in the top k, divided by the number of relevant documents.
- nDCG@k: binary gains by default. A relevance mapping uses those gains, with discount `1 / log2(rank + 1)`.

## Tests

```bash
python -m pytest
```

## License

MIT
