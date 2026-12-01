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
