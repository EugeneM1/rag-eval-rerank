"""Experiment: how many candidates should the reranker look at?

    python sweep.py
    python sweep.py --limit 50

Reranking more candidates costs more time. Does it keep paying off? This
script answers that with a chart: quality (nDCG@10) and cost (ms per query)
at several rerank depths. The result is a real engineering decision: pick the
depth where the quality curve flattens.

Writes results/rerank_depth.md and results/rerank_depth.png.
"""

import argparse
import json
import time
from pathlib import Path

from rag.metrics import evaluate_run
from rag.pipeline import load_retrievers
from rag.rerank import CrossEncoderScorer
from rag.retrievers import chunks_to_docs

DEPTHS = [0, 5, 10, 20, 50, 100]  # 0 means "no reranking"


def rerank_at_depth(results, scores, depth):
    """Rerank only the first `depth` results; leave the rest in their old order.

    results - retrieved (chunk_id, score) pairs, best first
    scores  - {chunk_id: reranker score}, computed once for all candidates
    """
    head = sorted(results[:depth], key=lambda pair: scores[pair[0]], reverse=True)
    return head + results[depth:]


def sweep(queries, qrels, chunks, retriever, scorer, depths=DEPTHS):
    """Returns a list of (depth, nDCG@10, extra ms per query spent reranking)."""
    deepest = max(depths)

    # Score every candidate once, then reuse those scores for each depth.
    # That is much faster than rerunning the reranker for every depth.
    retrieved, cached_scores, scoring_seconds, pairs_scored = {}, {}, 0.0, 0
    for query_id, query in queries.items():
        results = retriever.search(query, deepest)
        chunk_ids = [chunk_id for chunk_id, _score in results]
        start = time.time()
        scores = scorer.score(query, [chunks[chunk_id].text for chunk_id in chunk_ids])
        scoring_seconds += time.time() - start
        pairs_scored += len(chunk_ids)
        retrieved[query_id] = results
        cached_scores[query_id] = dict(zip(chunk_ids, scores))

    ms_per_pair = scoring_seconds * 1000 / max(pairs_scored, 1)

    rows = []
    for depth in depths:
        run = {
            query_id: chunks_to_docs(rerank_at_depth(results, cached_scores[query_id], depth), chunks)
            for query_id, results in retrieved.items()
        }
        rows.append((depth, evaluate_run(run, qrels)["ndcg@10"], depth * ms_per_pair))
    return rows


def save_chart(rows, path):
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window needed
    import matplotlib.pyplot as plt

    depths = [depth for depth, _quality, _cost in rows]
    figure, quality_axis = plt.subplots(figsize=(7, 4))
    quality_axis.plot(depths, [quality for _d, quality, _c in rows], marker="o", color="tab:blue")
    quality_axis.set_xlabel("Candidates reranked per query")
    quality_axis.set_ylabel("nDCG@10 (quality)", color="tab:blue")
    # Start the quality axis at 0. A zoomed-in axis would make a change of
    # 0.01 look like a cliff and mislead the reader.
    quality_axis.set_ylim(0, 1)

    cost_axis = quality_axis.twinx()  # second y-axis sharing the same x-axis
    cost_axis.plot(depths, [cost for _d, _q, cost in rows], marker="s", linestyle="--", color="tab:red")
    cost_axis.set_ylabel("Reranking time, ms per query (cost)", color="tab:red")

    quality_axis.set_title("Rerank depth: quality vs cost")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only use the first N queries")
    args = parser.parse_args()

    chunks, retrievers, _config = load_retrievers()
    queries = json.loads(Path("data/queries.json").read_text())
    qrels = json.loads(Path("data/qrels.json").read_text())
    if args.limit:
        queries = dict(list(queries.items())[: args.limit])

    print(f"Scoring up to {max(DEPTHS)} candidates for {len(queries)} queries...")
    rows = sweep(queries, qrels, chunks, retrievers["hybrid"], CrossEncoderScorer())

    lines = ["| Candidates reranked | nDCG@10 | Rerank ms/query |", "|---|---|---|"]
    lines += [f"| {depth} | {quality:.3f} | {cost:.0f} |" for depth, quality, cost in rows]
    table = "\n".join(lines)
    print("\n" + table)

    Path("results").mkdir(exist_ok=True)
    Path("results/rerank_depth.md").write_text(
        "Hybrid retrieval, then reranking the top N candidates. "
        "Time is the measured cost per scored pair times N.\n\n" + table + "\n"
    )
    save_chart(rows, "results/rerank_depth.png")
    print("\nSaved results/rerank_depth.md and results/rerank_depth.png")


if __name__ == "__main__":
    main()
