"""Tests for the model and dataset comparison experiment."""

import compare
from rag.data import chunk_corpus
from rag.retrievers import DenseRetriever
from tests.test_experiments import QRELS, QUERIES
from tests.test_pipeline import CORPUS, FakeEmbedder, FakeScorer


class CountingScorer(FakeScorer):
    """A fake reranker that counts how many passages it was asked to score."""

    def __init__(self):
        self.scored = 0

    def score(self, query, texts):
        self.scored += len(texts)
        return super().score(query, texts)


def build_dense(chunks):
    dense = DenseRetriever(FakeEmbedder())
    dense.build(chunks)
    return dense


def test_cached_scorer_never_scores_a_pair_twice():
    inner = CountingScorer()
    scorer = compare.TimedCachedScorer(inner)
    first = scorer.score("vitamin d", ["vitamin d and bones", "markets"])
    again = scorer.score("vitamin d", ["markets", "vitamin d and bones", "sleep"])
    assert inner.scored == 3  # only "sleep" was new the second time
    assert again == [first[1], first[0], 0]
    assert scorer.ms_per_query() is not None
    assert compare.TimedCachedScorer(inner).ms_per_query() is None  # nothing timed yet


def test_cached_retriever_searches_once_per_query():
    calls = []

    class Spy:
        def search(self, query, k):
            calls.append(query)
            return [(0, 1.0)]

    cached = compare.CachedRetriever(Spy())
    assert cached.search("q", 5) == cached.search("q", 5)
    assert calls == ["q"]


def test_compare_runs_every_system_and_saves_progress():
    chunks = chunk_corpus(CORPUS)
    dense = {"A": build_dense(chunks), "B": build_dense(chunks)}
    scorers = {"R1": FakeScorer(), "R2": FakeScorer()}
    saves = []
    runs, cost = compare.compare_on_dataset(
        QUERIES, QRELS, chunks, dense, scorers, on_run=lambda current: saves.append(len(current))
    )
    assert list(runs) == [
        "BM25",
        "Dense (A)", "Hybrid (A)", "Hybrid (A) + R1", "Hybrid (A) + R2",
        "Dense (B)", "Hybrid (B)", "Hybrid (B) + R1", "Hybrid (B) + R2",
    ]  # fmt: skip
    assert saves == list(range(1, 10))  # saved after every finished system
    assert set(cost) == {"R1", "R2"}
    assert runs["Hybrid (A) + R1"]["q1"][0] == "d1"

    report = compare.format_report("toy", runs, QRELS, ["A", "B"], ["R1", "R2"], cost)
    assert "## toy (2 queries)" in report
    assert "| A | R1 |" in report and "| B | R2 |" in report
    assert "B vs A" in report


def test_compare_resumes_from_saved_runs():
    chunks = chunk_corpus(CORPUS)
    counting = CountingScorer()
    saved = {"BM25": {"q1": ["saved"], "q2": ["saved"]}, "Hybrid (A) + R1": {"q1": ["d1"], "q2": ["d4"]}}
    runs, cost = compare.compare_on_dataset(
        QUERIES, QRELS, chunks, {"A": build_dense(chunks)}, {"R1": counting}, saved_runs=saved
    )
    assert runs["BM25"]["q1"] == ["saved"]  # reused, not recomputed
    assert counting.scored == 0  # the saved rerank run was not redone
    assert cost == {"R1": None}
    assert "Dense (A)" in runs
