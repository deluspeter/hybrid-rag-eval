"""Command-line evaluation of BM25, dense cosine, and RRF rankings."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .core import (
    BM25Okapi,
    cosine_similarity,
    mean,
    mrr,
    ndcg_at_k,
    rank_ids,
    recall_at_k,
    reciprocal_rank_fusion,
    tokenize,
)


def _load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("input JSON must be an object")
    return data


def evaluate(data: dict[str, Any], k: int | None = None, rrf_k: float | None = None) -> dict[str, Any]:
    documents = data.get("documents")
    queries = data.get("queries")
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a non-empty list")
    if not isinstance(queries, list) or not queries:
        raise ValueError("queries must be a non-empty list")

    cutoff = int(k if k is not None else data.get("k", 3))
    fusion_k = float(rrf_k if rrf_k is not None else data.get("rrf_k", 60))
    bm25_k1 = float(data.get("bm25_k1", 1.5))
    bm25_b = float(data.get("bm25_b", 0.75))
    if cutoff < 1:
        raise ValueError("k must be >= 1")

    ids: list[str] = []
    texts: list[str] = []
    embeddings: list[list[float]] = []
    for doc in documents:
        if "id" not in doc or "text" not in doc:
            raise ValueError("each document needs id and text")
        doc_id = str(doc["id"])
        if doc_id in ids:
            raise ValueError(f"duplicate document id: {doc_id}")
        ids.append(doc_id)
        texts.append(str(doc["text"]))
        emb = doc.get("embedding")
        if emb is None:
            embeddings.append([])
        else:
            embeddings.append([float(x) for x in emb])

    has_dense = all(len(emb) > 0 for emb in embeddings)
    if any(len(emb) > 0 for emb in embeddings) and not has_dense:
        raise ValueError("either every document has an embedding, or none do")

    bm25 = BM25Okapi([tokenize(text) for text in texts], k1=bm25_k1, b=bm25_b)
    methods = ["bm25"] + (["dense", "rrf"] if has_dense else [])

    query_rows: list[dict[str, Any]] = []
    metric_acc: dict[str, dict[str, list[float]]] = {
        method: {"mrr": [], "recall_at_k": [], "ndcg_at_k": []} for method in methods
    }

    for query in queries:
        if "text" not in query:
            raise ValueError("each query needs text")
        qid = str(query.get("id", f"q{len(query_rows) + 1}"))
        relevant = query.get("relevant", [])
        if isinstance(relevant, dict):
            relevant_view: Any = {str(key): float(val) for key, val in relevant.items()}
        else:
            relevant_view = [str(item) for item in relevant]

        bm25_scores = bm25.scores(tokenize(str(query["text"])))
        bm25_rank = rank_ids(ids, bm25_scores)
        rankings: dict[str, list[str]] = {"bm25": bm25_rank}
        score_maps: dict[str, dict[str, float]] = {
            "bm25": {doc_id: score for doc_id, score in zip(ids, bm25_scores)}
        }

        if has_dense:
            qemb = query.get("embedding")
            if not qemb:
                raise ValueError(f"query {qid} is missing an embedding")
            qvec = [float(x) for x in qemb]
            dense_scores = [cosine_similarity(qvec, emb) for emb in embeddings]
            dense_rank = rank_ids(ids, dense_scores)
            fused = reciprocal_rank_fusion([bm25_rank, dense_rank], k=fusion_k)
            rankings["dense"] = dense_rank
            rankings["rrf"] = [doc_id for doc_id, _ in fused]
            score_maps["dense"] = {doc_id: score for doc_id, score in zip(ids, dense_scores)}
            score_maps["rrf"] = {doc_id: score for doc_id, score in fused}

        row: dict[str, Any] = {"id": qid, "text": str(query["text"]), "methods": {}}
        for method in methods:
            ranked = rankings[method]
            metrics = {
                "mrr": mrr(ranked, relevant_view),
                "recall_at_k": recall_at_k(ranked, relevant_view, cutoff),
                "ndcg_at_k": ndcg_at_k(ranked, relevant_view, cutoff),
            }
            for name, value in metrics.items():
                metric_acc[method][name].append(value)
            row["methods"][method] = {
                "ranking": [
                    {"id": doc_id, "score": score_maps[method][doc_id], "rank": i}
                    for i, doc_id in enumerate(ranked, start=1)
                ],
                "metrics": metrics,
            }
        query_rows.append(row)

    summary = {
        method: {name: mean(values) for name, values in metric_acc[method].items()}
        for method in methods
    }
    return {
        "k": cutoff,
        "rrf_k": fusion_k,
        "bm25_k1": bm25_k1,
        "bm25_b": bm25_b,
        "documents": len(ids),
        "queries": len(query_rows),
        "methods": methods,
        "summary": summary,
        "results": query_rows,
    }


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def render_text(report: dict[str, Any]) -> str:
    lines = [
        "hybrid-rag-eval",
        f"documents={report['documents']} queries={report['queries']} k={report['k']} rrf_k={report['rrf_k']:g}",
        "",
        "summary (mean over queries)",
    ]
    for method in report["methods"]:
        stats = report["summary"][method]
        lines.append(
            f"{method}: MRR={_fmt(stats['mrr'])} Recall@{report['k']}={_fmt(stats['recall_at_k'])} nDCG@{report['k']}={_fmt(stats['ndcg_at_k'])}"
        )
    for row in report["results"]:
        lines.append("")
        lines.append(f"query {row['id']}: {row['text']}")
        for method in report["methods"]:
            block = row["methods"][method]
            order = " > ".join(item["id"] for item in block["ranking"])
            metrics = block["metrics"]
            lines.append(f"  {method}: {order}")
            lines.append(
                f"    MRR={_fmt(metrics['mrr'])} Recall@{report['k']}={_fmt(metrics['recall_at_k'])} nDCG@{report['k']}={_fmt(metrics['ndcg_at_k'])}"
            )
    return "\n".join(lines) + "\n"


def render_markdown(report: dict[str, Any]) -> str:
    k = report["k"]
    lines = [
        "# hybrid-rag-eval",
        "",
        f"Documents: {report['documents']}  ",
        f"Queries: {report['queries']}  ",
        f"k: {k}  ",
        f"RRF k: {report['rrf_k']:g}",
        "",
        "## Summary",
        "",
        f"| Method | MRR | Recall@{k} | nDCG@{k} |",
        "| --- | ---: | ---: | ---: |",
    ]
    for method in report["methods"]:
        stats = report["summary"][method]
        lines.append(
            f"| {method} | {_fmt(stats['mrr'])} | {_fmt(stats['recall_at_k'])} | {_fmt(stats['ndcg_at_k'])} |"
        )
    for row in report["results"]:
        lines.extend(["", f"## Query {row['id']}", "", f"{row['text']}", ""])
        lines.append("| Method | Ranking | MRR | Recall@k | nDCG@k |")
        lines.append("| --- | --- | ---: | ---: | ---: |")
        for method in report["methods"]:
            block = row["methods"][method]
            order = " > ".join(item["id"] for item in block["ranking"])
            metrics = block["metrics"]
            lines.append(
                f"| {method} | {order} | {_fmt(metrics['mrr'])} | {_fmt(metrics['recall_at_k'])} | {_fmt(metrics['ndcg_at_k'])} |"
            )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag-eval",
        description="Evaluate BM25, dense cosine, and reciprocal rank fusion with MRR, Recall@k, and nDCG@k.",
    )
    parser.add_argument("input", help="JSON file with documents and queries")
    parser.add_argument("--k", type=int, default=None, help="cutoff for Recall@k and nDCG@k")
    parser.add_argument("--rrf-k", type=float, default=None, help="RRF constant, default 60")
    parser.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        help="output format",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = evaluate(_load(args.input), k=args.k, rrf_k=args.rrf_k)
    except (OSError, ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    elif args.format == "markdown":
        sys.stdout.write(render_markdown(report))
    else:
        sys.stdout.write(render_text(report))
    return 0
