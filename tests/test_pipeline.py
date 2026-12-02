"""Checks the plumbing end to end on a tiny made-up corpus.

Real embedding models are big downloads, so these tests swap in tiny fakes
with the same methods. The real models plug into the exact same code paths.
"""

import numpy as np

from rag.data import chunk_corpus, chunk_document
from rag.generate import answer, build_prompt
from rag.metrics import evaluate_run
from rag.rerank import rerank
from rag.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    chunks_to_docs,
    load_chunks,
    reciprocal_rank_fusion,
    save_chunks,
    tokenize,
)

CORPUS = {
    "d1": {"title": "Bones", "text": "Vitamin D deficiency weakens bones and raises fracture risk."},
    "d2": {"title": "Markets", "text": "Prediction markets aggregate information into prices."},
    "d3": {"title": "Sleep", "text": "Short sleep duration impairs memory consolidation."},
    "d4": {"title": "Hearts", "text": "Regular exercise lowers the risk of heart disease."},
}


class FakeEmbedder:
    """Bag-of-words vectors: each word lights up one of 64 slots."""

    def encode(self, texts):
        vectors = np.zeros((len(texts), 64), dtype="float32")
        for row, text in enumerate(texts):
            for word in tokenize(text):
                vectors[row, sum(map(ord, word)) % 64] += 1.0
            vectors[row] /= np.linalg.norm(vectors[row]) or 1.0
        return vectors

    def encode_query(self, query):
        return self.encode([query])


class FakeScorer:
    """Pretends to be a cross-encoder: counts words the query and text share."""

    def score(self, query, texts):
        query_words = set(tokenize(query))
        return [len(query_words & set(tokenize(text))) for text in texts]


def test_chunking_overlaps_and_covers_whole_document():
    text = " ".join(f"w{i}" for i in range(450))
    pieces = chunk_document("d", "", text, max_words=200, overlap=40)
    assert len(pieces) == 3
    assert pieces[0].split()[-40:] == pieces[1].split()[:40]  # the overlap
    assert pieces[-1].split()[-1] == "w449"  # nothing lost at the end


def test_short_document_stays_one_chunk_with_title():
    assert chunk_document("d", "Title", "short text") == ["Title. short text"]


def test_bm25_finds_keyword_match():
    chunks = chunk_corpus(CORPUS)
    bm25 = BM25Retriever()
    bm25.build(chunks)
    top_chunk, _score = bm25.search("prediction markets prices", 3)[0]
    assert chunks[top_chunk].doc_id == "d2"


def test_dense_retriever_build_search_save_load(tmp_path):
    chunks = chunk_corpus(CORPUS)
    dense = DenseRetriever(FakeEmbedder())
    dense.build(chunks)
    assert chunks[dense.search("vitamin D bones fracture", 2)[0][0]].doc_id == "d1"

    dense.save(tmp_path / "index.faiss")
    save_chunks(chunks, tmp_path / "chunks.jsonl")
    reloaded = DenseRetriever(FakeEmbedder())
    reloaded.load(tmp_path / "index.faiss")
    reloaded_chunks = load_chunks(tmp_path / "chunks.jsonl")
    assert reloaded.search("vitamin D bones fracture", 2) == dense.search("vitamin D bones fracture", 2)
    assert [c.text for c in reloaded_chunks] == [c.text for c in chunks]


def test_search_handles_k_larger_than_corpus():
    chunks = chunk_corpus(CORPUS)
    dense = DenseRetriever(FakeEmbedder())
    dense.build(chunks)
    assert len(dense.search("sleep", 50)) == len(chunks)


def test_rrf_rewards_agreement_between_lists():
    list_a = [(1, 9.0), (2, 8.0), (3, 7.0)]
    list_b = [(2, 0.9), (4, 0.8), (5, 0.7)]
    fused = [chunk_id for chunk_id, _ in reciprocal_rank_fusion([list_a, list_b], k=3)]
    # Chunk 2 is in both lists (1/62 + 1/61), so it beats chunk 1,
    # which is first in one list but missing from the other (1/61).
    assert fused[0] == 2
    assert fused[1] == 1
    assert len(fused) == 3  # k caps the output


def test_rerank_reorders_and_truncates():
    chunks = chunk_corpus(CORPUS)
    retrieved = [(3, 0.9), (2, 0.8), (0, 0.1)]  # the right chunk (0) is last
    reranked = rerank("vitamin D deficiency bones", retrieved, chunks, FakeScorer(), top_n=2)
    assert reranked[0][0] == 0
    assert len(reranked) == 2
    assert rerank("anything", [], chunks, FakeScorer()) == []


def test_chunks_to_docs_dedupes_in_order():
    corpus = {"long": {"title": "", "text": " ".join(["word"] * 500)}, **CORPUS}
    chunks = chunk_corpus(corpus)
    results = [(0, 1.0), (1, 0.9), (3, 0.8)]  # chunks 0 and 1 are both from "long"
    assert chunks_to_docs(results, chunks) == ["long", chunks[3].doc_id]


def test_full_pipeline_scores_perfectly_on_easy_corpus():
    chunks = chunk_corpus(CORPUS)
    bm25, dense = BM25Retriever(), DenseRetriever(FakeEmbedder())
    bm25.build(chunks)
    dense.build(chunks)
    hybrid = HybridRetriever([bm25, dense])

    queries = {"q1": "vitamin D deficiency and bones", "q2": "exercise and heart disease risk"}
    qrels = {"q1": {"d1": 1}, "q2": {"d4": 1}}
    run = {}
    for query_id, query in queries.items():
        results = rerank(query, hybrid.search(query, 4), chunks, FakeScorer())
        run[query_id] = chunks_to_docs(results, chunks)
    assert evaluate_run(run, qrels)["mrr@10"] == 1.0


def test_generation_sends_numbered_passages_to_the_model():
    class FakeClient:
        class messages:
            @staticmethod
            def create(**kwargs):
                FakeClient.sent = kwargs

                class Thinking:
                    type = "thinking"  # no .text, like the real thing

                class Block:
                    type = "text"
                    text = "Yes [1]."

                class Response:
                    content = [Thinking(), Block()]

                return Response()

    assert "[2] second" in build_prompt("q?", ["first", "second"])
    assert answer("q?", ["first"], client=FakeClient) == "Yes [1]."
    assert "[1] first" in FakeClient.sent["messages"][0]["content"]
