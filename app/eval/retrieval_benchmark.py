"""Frozen policy retrieval benchmark. Run with python -m app.eval.retrieval_benchmark."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from app.agent.nodes.retrieve_node import RetrieveNode
from app.rag.embedder import LocalSentenceTransformerEmbedder
from app.rag.hybrid_retriever import HybridPolicyRetriever, parse_policy_markdown
from app.rag.reranker import LocalCrossEncoderReranker
from app.settings import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recall-depth", type=int, default=10, choices=range(3, 19),
                        help="Number of fused candidates passed to the reranker (3–18).")
    args = parser.parse_args()
    retriever = HybridPolicyRetriever(
        embedder=LocalSentenceTransformerEmbedder("BAAI/bge-small-zh-v1.5"),
        top_k_recall=args.recall_depth,
        reranker=LocalCrossEncoderReranker("BAAI/bge-reranker-base"),
    )
    retriever.index_docs(parse_policy_markdown(PROJECT_ROOT / "data/policies"))
    cases = json.loads((PROJECT_ROOT / "data/eval/retrieval_holdout.json").read_text("utf8"))
    report = {"embedding": retriever.embedder.model_name, "reranker": retriever.reranker.model_name,
              "threshold": retriever.min_score, "recall_depth": args.recall_depth, "variants": {}}
    variants = ["bm25", "dense", "hybrid", "rerank", "rewrite_rerank"]
    for variant in variants:
        rows = []
        for case in cases:
            start = perf_counter()
            query = case["query"]
            if variant == "rewrite_rerank":
                query = RetrieveNode.rewrite_query(query, "policy_qa", "", None)
            if variant in {"rerank", "rewrite_rerank"}:
                docs = retriever.search(query)
            else:
                docs = retriever.recall(query, variant)[:3]
            rows.append({"id": case["id"], "required": case["required"],
                         "found": [d.clause_id for d in docs],
                         "ms": round((perf_counter() - start) * 1000, 2)})
        positive = [r for r in rows if r["required"]]
        multi = [r for r in rows if len(r["required"]) > 1]
        negative = [r for r in rows if not r["required"]]
        report["variants"][variant] = {
            "hit": sum(bool(set(r["required"]) & set(r["found"])) for r in positive),
            "positive": len(positive),
            "multi_complete": sum(set(r["required"]) <= set(r["found"]) for r in multi),
            "multi_total": len(multi),
            "out_of_scope_with_results": sum(bool(r["found"]) for r in negative),
            "out_of_scope_total": len(negative),
            "p95_ms": round(float(np.percentile([r["ms"] for r in rows], 95)), 2),
            "cases": rows,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
