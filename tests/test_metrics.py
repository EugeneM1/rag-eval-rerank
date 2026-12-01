"""Metrics checked against answers worked out by hand."""

import math

import pytest

from rag.metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k

RANKED = ["a", "b", "c", "d"]


def test_recall_counts_fraction_of_relevant_found():
    relevant = {"b": 1, "z": 1}  # "z" was never retrieved
    assert recall_at_k(RANKED, relevant, 1) == 0.0
    assert recall_at_k(RANKED, relevant, 2) == 0.5
    assert recall_at_k(RANKED, {"a": 1, "d": 1}, 4) == 1.0


def test_mrr_uses_first_relevant_rank():
    assert mrr_at_k(RANKED, {"a": 1}, 10) == 1.0
    assert mrr_at_k(RANKED, {"c": 1, "d": 1}, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(RANKED, {"d": 1}, 3) == 0.0  # rank 4 is outside the top 3


def test_ndcg_perfect_and_imperfect_rankings():
    assert ndcg_at_k(RANKED, {"a": 1, "b": 1}, 10) == pytest.approx(1.0)
    # One relevant doc at rank 2: DCG = 1/log2(3), ideal = 1/log2(2) = 1
    assert ndcg_at_k(RANKED, {"b": 1}, 10) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"z": 1}, 10) == 0.0


def test_evaluate_run_averages_over_queries():
    run = {"q1": ["a", "b"], "q2": ["x", "y"]}
    qrels = {"q1": {"a": 1}, "q2": {"y": 1}}
    scores = evaluate_run(run, qrels)
    assert scores["recall@5"] == 1.0
    assert scores["mrr@10"] == pytest.approx((1.0 + 0.5) / 2)
