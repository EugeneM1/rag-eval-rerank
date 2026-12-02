"""Step 2: measure how good retrieval is, with and without reranking.

    python evaluate.py              # all test queries
    python evaluate.py --limit 50   # quick check on the first 50 queries

Compares five systems on the same queries and writes three reports to results/:
  results.md       the main table (quality and speed for each system)
  significance.md  are the differences real, or luck? (bootstrap confidence intervals)
  failures.md      the queries the best system still gets wrong
"""

import argparse
import json
import time
from pathlib import Path

from rag.metrics import bootstrap_difference, evaluate_run, per_query_scores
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


def format_significance(runs, qrels, comparisons):
    """For each (baseline, challenger) pair: how much better, and is it real?"""
    lines = [
        "Change in nDCG@10 with a 95% confidence interval (paired bootstrap, 10,000 resamples).",
        "If the interval does not include 0, the difference is statistically significant.",
        "",
        "| Comparison | Change in nDCG@10 | 95% interval | Significant? |",
        "|---|---|---|---|",
    ]
    for baseline, challenger in comparisons:
        difference, low, high = bootstrap_difference(
            per_query_scores(runs[baseline], qrels), per_query_scores(runs[challenger], qrels)
        )
        significant = "yes" if low > 0 or high < 0 else "no"
        lines.append(
            f"| {challenger} vs {baseline} | {difference:+.3f} | {low:+.3f} to {high:+.3f} | {significant} |"
        )
    return "\n".join(lines)


def format_failures(run, before_run, queries, qrels, system_name, limit=15):
    """List queries where the system found nothing relevant in its top 10.

    Also counts how often reranking helped or hurt, query by query, because an
    average gain can hide a group of queries that got worse.
    """
    after = per_query_scores(run, qrels)
    before = per_query_scores(before_run, qrels)
    helped = sum(1 for q in after if after[q] > before[q])
    hurt = sum(1 for q in after if after[q] < before[q])
    misses = [q for q, score in after.items() if score == 0]

    lines = [
        f"System: {system_name}",
        "",
        f"Reranking improved {helped} queries, made {hurt} worse, "
        f"and left {len(after) - helped - hurt} unchanged.",
        "",
        f"{len(misses)} of {len(after)} queries had no relevant document in the top 10. "
        f"First {min(limit, len(misses))}:",
        "",
    ]
    for query_id in misses[:limit]:
        lines.append(f"- **{queries[query_id]}**")
        lines.append(f"  - wanted: {', '.join(qrels[query_id])}")
        lines.append(f"  - got: {', '.join(run[query_id][:5])}")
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
        ("BM25", retrievers["bm25"], None),
        ("Dense", retrievers["dense"], None),
        ("Hybrid", retrievers["hybrid"], None),
        ("Dense + rerank", retrievers["dense"], scorer),
        ("Hybrid + rerank", retrievers["hybrid"], scorer),
    ]

    rows, runs = [], {}
    for name, retriever, system_scorer in systems:
        print(f"Running {name} on {len(queries)} queries...")
        runs[name], milliseconds = run_system(queries, chunks, retriever, system_scorer)
        rows.append((name, evaluate_run(runs[name], qrels), milliseconds))

    table = format_table(rows)
    significance = format_significance(
        runs,
        qrels,
        [
            ("BM25", "Dense"),
            ("Dense", "Hybrid"),
            ("Dense", "Dense + rerank"),
            ("Hybrid", "Hybrid + rerank"),
        ],
    )
    failures = format_failures(
        runs["Hybrid + rerank"], runs["Hybrid"], queries, qrels, "Hybrid + rerank"
    )
    print("\n" + table + "\n\n" + significance)

    Path("results").mkdir(exist_ok=True)
    header = (
        f"Dataset: {config['dataset']} ({len(queries)} queries, {len(chunks)} chunks)  \n"
        f"Embedding model: {config['embedding_model']}  \n"
        f"Reranker: {args.reranker} over the top {CANDIDATES} candidates\n\n"
    )
    Path("results/results.md").write_text(header + table + "\n")
    Path("results/significance.md").write_text(significance + "\n")
    Path("results/failures.md").write_text(failures + "\n")
    Path("results/results.json").write_text(
        json.dumps([{"system": n, "ms_per_query": ms, **s} for n, s, ms in rows], indent=2)
    )
    print("\nSaved results.md, significance.md and failures.md to results/")


if __name__ == "__main__":
    main()
