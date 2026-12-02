"""Tests for the significance test, failure report, depth sweep and answer grading."""

import evaluate
import evaluate_answers
import sweep
from rag.data import chunk_corpus
from rag.generate import cited_numbers, judge_faithfulness
from rag.metrics import bootstrap_difference, per_query_scores
from rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever
from tests.test_pipeline import CORPUS, FakeEmbedder, FakeScorer

QUERIES = {"q1": "vitamin D deficiency and bones", "q2": "exercise and heart disease risk"}
QRELS = {"q1": {"d1": 1}, "q2": {"d4": 1}}


def make_fake_client(replies):
    """A stand-in for the Anthropic client that returns canned replies in order."""
    remaining = list(replies)

    class Client:
        class messages:
            @staticmethod
            def create(**_kwargs):
                class Block:
                    type = "text"
                    text = remaining.pop(0)

                class Response:
                    content = [Block()]

                return Response()

    return Client


def build_hybrid():
    chunks = chunk_corpus(CORPUS)
    bm25, dense = BM25Retriever(), DenseRetriever(FakeEmbedder())
    bm25.build(chunks)
    dense.build(chunks)
    return chunks, HybridRetriever([bm25, dense])


def test_per_query_scores_gives_one_score_per_query():
    run = {"q1": ["d1"], "q2": ["d2", "d4"]}
    scores = per_query_scores(run, QRELS, "mrr@10")
    assert scores == {"q1": 1.0, "q2": 0.5}


def test_bootstrap_identical_systems_show_no_difference():
    scores = {f"q{i}": i / 10 for i in range(10)}
    assert bootstrap_difference(scores, scores) == (0.0, 0.0, 0.0)


def test_bootstrap_detects_a_consistent_improvement():
    baseline = {f"q{i}": 0.3 + (i % 5) / 50 for i in range(60)}
    better = {query: score + 0.2 + (i % 3) / 100 for i, (query, score) in enumerate(baseline.items())}
    difference, low, high = bootstrap_difference(baseline, better)
    assert 0.2 <= difference <= 0.22
    assert low > 0  # whole interval above zero -> significant
    assert low <= difference <= high


def test_bootstrap_interval_includes_zero_for_noise():
    # B is better on half the queries and worse by the same amount on the rest.
    baseline = {f"q{i}": 0.5 for i in range(40)}
    noisy = {f"q{i}": 0.5 + (0.1 if i % 2 else -0.1) for i in range(40)}
    difference, low, high = bootstrap_difference(baseline, noisy)
    assert abs(difference) < 1e-9
    assert low < 0 < high


def test_cited_numbers_ignores_citations_that_do_not_exist():
    assert cited_numbers("Yes [1][3], also [3] and [9].", passage_count=5) == [1, 3]
    assert cited_numbers("No citations here.", passage_count=5) == []


def test_judge_reads_the_verdict():
    assert judge_faithfulness("q", ["p"], "a", client=make_fake_client(["SUPPORTED"])) is True
    assert judge_faithfulness("q", ["p"], "a", client=make_fake_client(["Unsupported."])) is False
    assert judge_faithfulness("q", ["p"], "a", client=make_fake_client(["Verdict: SUPPORTED"])) is True
    assert judge_faithfulness("q", ["p"], "a", client=make_fake_client([""])) is False


def test_rerank_at_depth_only_touches_the_head():
    results = [(10, 0.9), (11, 0.8), (12, 0.7), (13, 0.6)]
    scores = {10: 1.0, 11: 5.0, 12: 9.0, 13: 99.0}
    assert sweep.rerank_at_depth(results, scores, 0) == results
    assert [c for c, _ in sweep.rerank_at_depth(results, scores, 2)] == [11, 10, 12, 13]
    assert [c for c, _ in sweep.rerank_at_depth(results, scores, 4)] == [13, 12, 11, 10]


def test_sweep_returns_one_row_per_depth_and_draws_chart(tmp_path):
    chunks, hybrid = build_hybrid()
    rows = sweep.sweep(QUERIES, QRELS, chunks, hybrid, FakeScorer(), depths=[0, 2, 4])
    assert [depth for depth, _q, _c in rows] == [0, 2, 4]
    assert all(0.0 <= quality <= 1.0 for _d, quality, _c in rows)
    assert rows[0][2] == 0.0  # no reranking costs no reranking time
    sweep.save_chart(rows, tmp_path / "chart.png")
    assert (tmp_path / "chart.png").stat().st_size > 1000


def test_evaluate_reports_render():
    chunks, hybrid = build_hybrid()
    plain, _ms = evaluate.run_system(QUERIES, chunks, hybrid)
    reranked, _ms = evaluate.run_system(QUERIES, chunks, hybrid, FakeScorer())
    runs = {"Hybrid": plain, "Hybrid + rerank": reranked}

    significance = evaluate.format_significance(runs, QRELS, [("Hybrid", "Hybrid + rerank")])
    assert "Hybrid + rerank vs Hybrid" in significance

    missed = {"q1": ["d2", "d3"], "q2": reranked["q2"]}  # force one failure
    failures = evaluate.format_failures(missed, plain, QUERIES, QRELS, "test system")
    assert "1 of 2 queries" in failures
    assert QUERIES["q1"] in failures
    assert "wanted: d1" in failures


def test_grade_query_checks_citations_against_answer_key():
    chunks, hybrid = build_hybrid()
    # First reply is the answer, second is the judge's verdict.
    client = make_fake_client(["Vitamin D deficiency weakens bones [1].", "SUPPORTED"])
    graded = evaluate_answers.grade_query(QUERIES["q1"], QRELS["q1"], chunks, hybrid, FakeScorer(), client)
    assert graded["cited"] and graded["citation_hit"] and graded["faithful"]

    client = make_fake_client(["Bones are fine.", "UNSUPPORTED"])
    graded = evaluate_answers.grade_query(QUERIES["q1"], QRELS["q1"], chunks, hybrid, FakeScorer(), client)
    assert not graded["cited"] and not graded["citation_hit"] and not graded["faithful"]


def test_summarize_turns_results_into_rates():
    graded = [
        {"cited": True, "citation_hit": True, "faithful": True},
        {"cited": True, "citation_hit": False, "faithful": False},
    ]
    assert evaluate_answers.summarize(graded) == {"cited": 1.0, "citation_hit": 0.5, "faithful": 0.5}
