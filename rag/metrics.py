"""Retrieval metrics, written by hand so every number is explainable.

Each function takes:
  ranked   - doc ids in the order our system returned them (best first)
  relevant - {doc_id: relevance_score} from the answer key for this query
and returns a score between 0 and 1, where higher is better.
"""

import math


def recall_at_k(ranked, relevant, k):
    """Of all the correct documents, what fraction did we find in the top k?

    Example: 2 correct docs exist, 1 of them is in our top 10 -> 0.5
    This is the ceiling for RAG: the LLM cannot use a document we never found.
    """
    if not relevant:
        return 0.0
    found = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return found / len(relevant)


def mrr_at_k(ranked, relevant, k):
    """Mean Reciprocal Rank: how high up is the FIRST correct document?

    First correct doc at rank 1 -> 1.0, rank 2 -> 0.5, rank 4 -> 0.25,
    not in the top k -> 0. (The "mean" happens when we average over queries.)
    """
    for position, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    """Normalized Discounted Cumulative Gain: the standard "overall" ranking score.

    Every correct doc earns points, but points shrink the further down the
    list it sits (divided by log2(rank + 1)). We then divide by the best
    possible score (all correct docs at the very top), so a perfect ranking
    scores exactly 1.0.
    """
    dcg = 0.0
    for position, doc_id in enumerate(ranked[:k], start=1):
        dcg += relevant.get(doc_id, 0) / math.log2(position + 1)

    best_order = sorted(relevant.values(), reverse=True)[:k]
    ideal = sum(score / math.log2(position + 1) for position, score in enumerate(best_order, start=1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate_run(run, qrels):
    """Average every metric over all queries.

    run   - {query_id: [doc ids in ranked order]}
    qrels - {query_id: {doc_id: relevance_score}}
    """
    totals = {"recall@5": 0.0, "recall@10": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}
    for query_id, ranked in run.items():
        relevant = qrels[query_id]
        totals["recall@5"] += recall_at_k(ranked, relevant, 5)
        totals["recall@10"] += recall_at_k(ranked, relevant, 10)
        totals["mrr@10"] += mrr_at_k(ranked, relevant, 10)
        totals["ndcg@10"] += ndcg_at_k(ranked, relevant, 10)
    count = max(len(run), 1)
    return {name: value / count for name, value in totals.items()}


METRICS = {
    "recall@5": lambda ranked, relevant: recall_at_k(ranked, relevant, 5),
    "recall@10": lambda ranked, relevant: recall_at_k(ranked, relevant, 10),
    "mrr@10": lambda ranked, relevant: mrr_at_k(ranked, relevant, 10),
    "ndcg@10": lambda ranked, relevant: ndcg_at_k(ranked, relevant, 10),
}


def per_query_scores(run, qrels, metric="ndcg@10"):
    """One score per query, instead of the average. Returns {query_id: score}.

    Averages hide a lot. Per-query scores let us find the queries a system
    fails on, and test whether a difference between two systems is real.
    """
    return {query_id: METRICS[metric](ranked, qrels[query_id]) for query_id, ranked in run.items()}


def bootstrap_difference(scores_a, scores_b, samples=10_000, seed=0):
    """Is system B really better than system A, or did it get lucky on these queries?

    Paired bootstrap, the standard significance test in retrieval research:
      1. For every query, take the difference (B's score minus A's score).
      2. Pretend the queries are a random sample of all possible queries:
         redraw the same number of queries WITH replacement, average the
         differences, and repeat thousands of times.
      3. The middle 95% of those averages is a 95% confidence interval.

    If the whole interval is above zero, B beats A by more than chance explains.
    "Paired" matters: both systems answer the SAME queries, so comparing them
    query by query cancels out how easy or hard each query is.

    Returns (mean_difference, low, high).
    """
    import numpy as np

    query_ids = sorted(scores_a)
    differences = np.array([scores_b[q] - scores_a[q] for q in query_ids])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), size=(samples, len(differences)))
    resampled_means = differences[picks].mean(axis=1)
    low, high = np.percentile(resampled_means, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)
