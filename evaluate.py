"""Step 2: measure how good retrieval is, with and without reranking.

    python evaluate.py              # all test queries
    python evaluate.py --limit 50   # quick check on the first 50 queries

Compares five systems on the same queries and writes a table to results/.
"""

import argparse
import json
import time
from pathlib import Path

from rag.metrics import evaluate_run
from rag.pipeline import load_retrievers
from rag.rerank import CrossEncoderScorer, rerank
from rag.retrievers import chunks_to_docs

CANDIDATES = 50  # how many chunks each retriever hands to the reranker


def run_system(queries, chunks, retriever, scorer=None):
    """Run every query through one system. Returns (run, average ms per query)."""
    run = {}
    start = time.time()
    for query_id, query in queries.items():
        results = retriever.search(query, CANDIDATES)
        if scorer is not None:
            results = rerank(query, results, chunks, scorer)
        run[query_id] = chunks_to_docs(results, chunks)
    milliseconds = (time.time() - start) * 1000 / max(len(queries), 1)
    return run, milliseconds


def format_table(rows):
    lines = [
        "| System | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | ms/query |",
        "|---|---|---|---|---|---|",
    ]
    for name, scores, milliseconds in rows:
        lines.append(
            f"| {name} | {scores['recall@5']:.3f} | {scores['recall@10']:.3f} | "
            f"{scores['mrr@10']:.3f} | {scores['ndcg@10']:.3f} | {milliseconds:.0f} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only use the first N queries")
    parser.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    args = parser.parse_args()

    chunks, retrievers, config = load_retrievers()
    queries = json.loads(Path("data/queries.json").read_text())
    qrels = json.loads(Path("data/qrels.json").read_text())
    if args.limit:
        queries = dict(list(queries.items())[: args.limit])

    scorer = CrossEncoderScorer(args.reranker)
    systems = [
        ("BM25 (keywords)", retrievers["bm25"], None),
        ("Dense (embeddings)", retrievers["dense"], None),
        ("Hybrid (BM25 + dense)", retrievers["hybrid"], None),
        ("Dense + rerank", retrievers["dense"], scorer),
        ("Hybrid + rerank", retrievers["hybrid"], scorer),
    ]

    rows = []
    for name, retriever, system_scorer in systems:
        print(f"Running {name} on {len(queries)} queries...")
        run, milliseconds = run_system(queries, chunks, retriever, system_scorer)
        rows.append((name, evaluate_run(run, qrels), milliseconds))

    table = format_table(rows)
    print("\n" + table)

    Path("results").mkdir(exist_ok=True)
    header = (
        f"Dataset: {config['dataset']} ({len(queries)} queries, {len(chunks)} chunks)  \n"
        f"Embedding model: {config['embedding_model']}  \n"
        f"Reranker: {args.reranker} over the top {CANDIDATES} candidates\n\n"
    )
    Path("results/results.md").write_text(header + table + "\n")
    Path("results/results.json").write_text(
        json.dumps([{"system": n, "ms_per_query": ms, **s} for n, s, ms in rows], indent=2)
    )
    print("\nSaved to results/results.md")


if __name__ == "__main__":
    main()
