import json
import math
from pathlib import Path

import pytest

from hybrid_rag_eval.cli import evaluate, main
from hybrid_rag_eval.core import (
    BM25Okapi,
    cosine_similarity,
    mrr,
    ndcg_at_k,
    rank_ids,
    recall_at_k,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_lowercases_and_splits():
    assert tokenize("RAG, Retrieval! 42") == ["rag", "retrieval", "42"]


def test_bm25_prefers_matching_document():
    docs = [tokenize("attention memory retrieval"), tokenize("byte pair tokenizer")]
    model = BM25Okapi(docs)
    scores = model.scores(tokenize("retrieval memory"))
    assert scores[0] > scores[1]
    assert scores[1] == 0.0


def test_bm25_idf_is_non_negative():
    docs = [tokenize("alpha beta"), tokenize("alpha gamma"), tokenize("delta")]
    model = BM25Okapi(docs)
    assert model.idf("alpha") >= 0
    assert model.idf("missing") >= model.idf("alpha")


def test_bm25_rejects_bad_parameters():
    with pytest.raises(ValueError):
        BM25Okapi([["a"]], k1=-1)
    with pytest.raises(ValueError):
        BM25Okapi([["a"]], b=1.5)


def test_cosine_identical_orthogonal_and_zero():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_dimension_mismatch():
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


def test_rank_ids_tie_breaks_by_id():
    assert rank_ids(["b", "a", "c"], [1.0, 1.0, 0.5]) == ["a", "b", "c"]


def test_rrf_combines_ranks():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "c"]], k=60)
    ids = [doc_id for doc_id, _ in fused]
    assert ids[0] in {"a", "b"}
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(2 / 63)
    assert ids[-1] == "c"


def test_rrf_ignores_duplicate_ids_in_one_list():
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=0))
    assert fused["a"] == pytest.approx(1.0)
    assert fused["b"] == pytest.approx(1 / 3)


def test_mrr_first_relevant_rank():
    assert mrr(["x", "y", "z"], ["y"]) == pytest.approx(0.5)
    assert mrr(["x", "y"], ["q"]) == 0.0
    assert mrr(["y", "x"], ["y", "x"]) == pytest.approx(1.0)


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 2) == pytest.approx(0.5)
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 3) == pytest.approx(1.0)
    assert recall_at_k(["a"], [], 1) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], ["a"], 0)


def test_ndcg_perfect_and_imperfect():
    assert ndcg_at_k(["a", "b"], ["a"], 2) == pytest.approx(1.0)
    # relevant doc at rank 2: DCG = 1/log2(3), IDCG = 1
    expected = (1 / math.log2(3)) / 1
    assert ndcg_at_k(["b", "a"], ["a"], 2) == pytest.approx(expected)


def test_ndcg_graded():
    gains = {"a": 3.0, "b": 1.0}
    perfect = ndcg_at_k(["a", "b"], gains, 2)
    swapped = ndcg_at_k(["b", "a"], gains, 2)
    assert perfect == pytest.approx(1.0)
    assert 0 < swapped < 1


def _sample():
    return {
        "k": 2,
        "documents": [
            {"id": "d1", "text": "attention memory retrieval", "embedding": [1.0, 0.0, 0.2]},
            {"id": "d2", "text": "sliding window kv cache", "embedding": [0.1, 1.0, 0.0]},
            {"id": "d3", "text": "retrieval augmented generation memory", "embedding": [0.8, 0.1, 0.1]},
            {"id": "d4", "text": "tokenizer byte pair merges", "embedding": [0.0, 0.2, 1.0]},
        ],
        "queries": [
            {
                "id": "q1",
                "text": "retrieval memory",
                "embedding": [0.9, 0.05, 0.1],
                "relevant": ["d1", "d3"],
            }
        ],
    }


def test_evaluate_reports_three_methods():
    report = evaluate(_sample())
    assert report["methods"] == ["bm25", "dense", "rrf"]
    assert report["k"] == 2
    ranking = [item["id"] for item in report["results"][0]["methods"]["bm25"]["ranking"]]
    assert set(ranking[:2]) == {"d1", "d3"}
    for method in report["methods"]:
        stats = report["summary"][method]
        assert 0 <= stats["mrr"] <= 1
        assert 0 <= stats["recall_at_k"] <= 1
        assert 0 <= stats["ndcg_at_k"] <= 1


def test_cli_formats(tmp_path: Path, capsys):
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(_sample()), encoding="utf-8")
    assert main([str(path), "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert "MRR=" in text and "rrf:" in text

    assert main([str(path), "--format", "markdown"]) == 0
    md = capsys.readouterr().out
    assert "| Method |" in md

    assert main([str(path), "--format", "json", "--k", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["k"] == 3
    assert payload["queries"] == 1


def test_cli_missing_file(capsys):
    assert main(["/no/such/hybrid-rag-eval.json"]) == 2
    assert "error:" in capsys.readouterr().err
