"""Experiment: do the conclusions hold with stronger models and a second dataset?

    python compare.py                      # both datasets, all models (long run)
    python compare.py --datasets scifact   # one dataset
    python compare.py --limit 50           # quick check on 50 queries per dataset

The first evaluation found that reranking did not help hybrid search. Two
explanations are possible:
  1. Reranking really is not worth it here.
  2. The small reranker we used is just too weak, or SciFact is a special case.

This script tests that by changing one thing at a time:
  - a stronger embedding model (BGE small) next to the original (MiniLM)
  - a stronger reranker (BGE reranker base) next to the original (MiniLM cross-encoder)
  - a second dataset from a different domain (FiQA: financial questions)

Finished pieces are saved in data/compare/, so if the run is interrupted,
running it again continues where it stopped.

Writes results/comparison.md.
"""

import argparse
import json
import time
from pathlib import Path

from rag.data import chunk_corpus, load_beir_dataset
from rag.metrics import bootstrap_difference, evaluate_run, per_query_scores
from rag.rerank import rerank
from rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, chunks_to_docs

CANDIDATES = 50
CACHE_DIR = Path("data/compare")

# name shown in the report -> (model id, instruction placed before each query)
EMBEDDERS = {
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "BGE-small": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: "),
}
RERANKERS = {
    "MiniLM reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BGE reranker": "BAAI/bge-reranker-base",
}


class CachedRetriever:
    """Remembers results per query, so BM25 runs once even when reused by several systems."""

    def __init__(self, retriever):
        self.retriever = retriever
        self.memory = {}

    def search(self, query, k):
        if (query, k) not in self.memory:
            self.memory[(query, k)] = self.retriever.search(query, k)
        return self.memory[(query, k)]


class TimedCachedScorer:
    """Wraps a reranker: never scores the same (query, passage) pair twice, and times the work.

    Two systems often hand the reranker many of the same passages. Caching
    skips the repeats. We also record the average time per scored pair, so we
    can report what reranking 50 candidates costs.
    """

    def __init__(self, scorer):
        self.scorer = scorer
        self.memory = {}
        self.seconds = 0.0
        self.pairs_scored = 0

    def score(self, query, texts):
        new_texts = [text for text in texts if (query, text) not in self.memory]
        if new_texts:
            start = time.time()
            new_scores = self.scorer.score(query, new_texts)
            self.seconds += time.time() - start
            self.pairs_scored += len(new_texts)
            for text, score in zip(new_texts, new_scores):
                self.memory[(query, text)] = score
        return [self.memory[(query, text)] for text in texts]

    def ms_per_query(self, candidates=CANDIDATES):
        if self.pairs_scored == 0:
            return None
        return self.seconds * 1000 / self.pairs_scored * candidates


def run_queries(queries, chunks, retriever, scorer=None):
    run = {}
    for number, (query_id, query) in enumerate(queries.items(), start=1):
        if number % 100 == 0:
            print(f"    {number}/{len(queries)} queries")
        results = retriever.search(query, CANDIDATES)
        if scorer is not None:
            results = rerank(query, results, chunks, scorer)
        run[query_id] = chunks_to_docs(results, chunks)[:10]  # every metric here looks at the top 10
    return run


def compare_on_dataset(queries, qrels, chunks, dense_retrievers, scorers, saved_runs=None, on_run=None):
    """Run every system on one dataset.

    dense_retrievers - {embedder name: a built DenseRetriever}
    scorers          - {reranker name: scorer}
    saved_runs       - runs finished in an earlier attempt, reused instead of redone
    on_run           - called after each system finishes, so progress can be saved

    Returns (runs, rerank_cost): runs is {system name: {query_id: [doc ids]}},
    rerank_cost is {reranker name: ms per query for 50 candidates}.
    """
    runs = dict(saved_runs or {})
    timed = {name: TimedCachedScorer(scorer) for name, scorer in scorers.items()}

    def do(name, retriever, scorer=None):
        if name not in runs:
            print(f"  running {name}...")
            runs[name] = run_queries(queries, chunks, retriever, scorer)
            if on_run:
                on_run(runs)

    bm25 = BM25Retriever()
    bm25.build(chunks)
    bm25 = CachedRetriever(bm25)
    do("BM25", bm25)

    for embedder_name, dense in dense_retrievers.items():
        dense = CachedRetriever(dense)
        hybrid = CachedRetriever(HybridRetriever([bm25, dense]))
        do(f"Dense ({embedder_name})", dense)
        do(f"Hybrid ({embedder_name})", hybrid)
        for reranker_name, scorer in timed.items():
            do(f"Hybrid ({embedder_name}) + {reranker_name}", hybrid, scorer)

    rerank_cost = {name: scorer.ms_per_query() for name, scorer in timed.items()}
    return runs, rerank_cost


def format_report(dataset, runs, qrels, embedder_names, reranker_names, rerank_cost):
    """One dataset's section of the report: a score table, then the significance tests."""
    lines = [f"## {dataset} ({len(next(iter(runs.values())))} queries)", ""]
    lines += ["| System | Recall@10 | MRR@10 | nDCG@10 |", "|---|---|---|---|"]
    for name, run in runs.items():
        scores = evaluate_run(run, qrels)
        lines.append(f"| {name} | {scores['recall@10']:.3f} | {scores['mrr@10']:.3f} | {scores['ndcg@10']:.3f} |")

    lines += ["", "Does reranking help hybrid search? Change in nDCG@10, 95% bootstrap interval:", ""]
    lines += ["| Embeddings | Reranker | Change | 95% interval | Significant? |", "|---|---|---|---|---|"]
    for embedder_name in embedder_names:
        base = per_query_scores(runs[f"Hybrid ({embedder_name})"], qrels)
        for reranker_name in reranker_names:
            after = per_query_scores(runs[f"Hybrid ({embedder_name}) + {reranker_name}"], qrels)
            difference, low, high = bootstrap_difference(base, after)
            significant = "yes" if low > 0 or high < 0 else "no"
            lines.append(
                f"| {embedder_name} | {reranker_name} | {difference:+.3f} | "
                f"{low:+.3f} to {high:+.3f} | {significant} |"
            )

    if len(embedder_names) > 1:
        first, second = embedder_names[0], embedder_names[1]
        difference, low, high = bootstrap_difference(
            per_query_scores(runs[f"Dense ({first})"], qrels),
            per_query_scores(runs[f"Dense ({second})"], qrels),
        )
        significant = "yes" if low > 0 or high < 0 else "no"
        lines += [
            "",
            f"Embedding models alone, {second} vs {first}: {difference:+.3f} nDCG@10 "
            f"({low:+.3f} to {high:+.3f}), significant: {significant}.",
        ]

    costs = [f"{name}: {ms:.0f} ms" for name, ms in rerank_cost.items() if ms is not None]
    if costs:
        lines += ["", f"Reranking cost per query ({CANDIDATES} candidates): " + ", ".join(costs) + "."]
    return "\n".join(lines)


def build_dense(dataset, embedder_name, chunks):
    """Embed the chunks with one model, or load the saved index from an earlier run."""
    from rag.retrievers import SentenceTransformerEmbedder

    model_id, query_prefix = EMBEDDERS[embedder_name]
    retriever = DenseRetriever(SentenceTransformerEmbedder(model_id, query_prefix))
    index_path = CACHE_DIR / f"{dataset}-{embedder_name}-{len(chunks)}.faiss"
    if index_path.exists():
        retriever.load(index_path)
    else:
        print(f"  embedding {len(chunks)} chunks with {embedder_name}...")
        retriever.build(chunks)
        retriever.save(index_path)
    return retriever


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["scifact", "fiqa"])
    parser.add_argument("--limit", type=int, default=None, help="only use the first N queries")
    args = parser.parse_args()

    from rag.rerank import CrossEncoderScorer

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sections = []
    for dataset in args.datasets:
        print(f"\n=== {dataset} ===")
        corpus, queries, qrels = load_beir_dataset(dataset)
        if args.limit:
            queries = dict(list(queries.items())[: args.limit])
        chunks = chunk_corpus(corpus)
        print(f"  {len(corpus)} documents, {len(chunks)} chunks, {len(queries)} queries")

        runs_path = CACHE_DIR / f"{dataset}-runs-{len(queries)}.json"
        saved_runs = json.loads(runs_path.read_text()) if runs_path.exists() else {}

        dense_retrievers = {name: build_dense(dataset, name, chunks) for name in EMBEDDERS}
        scorers = {name: CrossEncoderScorer(model_id) for name, model_id in RERANKERS.items()}

        runs, rerank_cost = compare_on_dataset(
            queries,
            qrels,
            chunks,
            dense_retrievers,
            scorers,
            saved_runs,
            on_run=lambda current: runs_path.write_text(json.dumps(current)),
        )

        # Rerank timings only exist for work done in this run, so keep the
        # last measured ones on disk for reruns that reuse saved results.
        cost_path = CACHE_DIR / f"{dataset}-rerank-cost.json"
        saved_cost = json.loads(cost_path.read_text()) if cost_path.exists() else {}
        rerank_cost = {name: ms if ms is not None else saved_cost.get(name) for name, ms in rerank_cost.items()}
        cost_path.write_text(json.dumps(rerank_cost))

        section = format_report(dataset, runs, qrels, list(EMBEDDERS), list(RERANKERS), rerank_cost)
        print("\n" + section)
        sections.append(section)

        # Write after every dataset so a finished one is never lost.
        Path("results").mkdir(exist_ok=True)
        header = (
            "# Model and dataset comparison\n\n"
            f"Embedding models: {', '.join(f'{n} ({m})' for n, (m, _p) in EMBEDDERS.items())}  \n"
            f"Rerankers: {', '.join(f'{n} ({m})' for n, m in RERANKERS.items())}  \n"
            f"Each reranker re-sorts the top {CANDIDATES} hybrid candidates.\n\n"
        )
        Path("results/comparison.md").write_text(header + "\n\n".join(sections) + "\n")

    print("\nSaved results/comparison.md")


if __name__ == "__main__":
    main()
