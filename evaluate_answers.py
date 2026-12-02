"""Step 4: grade the ANSWERS, not just the search results.

    python evaluate_answers.py             # 25 queries
    python evaluate_answers.py --limit 50

evaluate.py tells you whether the right passages were found. This script
tells you whether the model used them well. For each query it generates an
answer and checks three things:

  cited          did the answer cite at least one passage?
  citation hit   did it cite a passage from a document the answer key marks relevant?
                 (uses the human labels, so no model is grading itself here)
  faithful       does a second Claude call judge every claim to be supported?

Needs ANTHROPIC_API_KEY. Each query costs two small API calls.
Writes results/answers.md.
"""

import argparse
import json
import os
from pathlib import Path

from rag.generate import answer, cited_numbers, judge_faithfulness
from rag.pipeline import load_retrievers
from rag.rerank import CrossEncoderScorer, rerank

TOP_PASSAGES = 5


def grade_query(query, relevant_docs, chunks, retriever, scorer, client=None):
    """Answer one query and grade the answer. Returns a dict of results."""
    candidates = retriever.search(query, 30)
    best = rerank(query, candidates, chunks, scorer, top_n=TOP_PASSAGES)
    passages = [chunks[chunk_id].text for chunk_id, _score in best]
    passage_docs = [chunks[chunk_id].doc_id for chunk_id, _score in best]

    answer_text = answer(query, passages, client=client)
    cited = cited_numbers(answer_text, len(passages))
    cited_docs = {passage_docs[number - 1] for number in cited}

    return {
        "query": query,
        "answer": answer_text,
        "cited": len(cited) > 0,
        "citation_hit": any(doc_id in relevant_docs for doc_id in cited_docs),
        "faithful": judge_faithfulness(query, passages, answer_text, client=client),
    }


def summarize(graded):
    """Turn per-query results into overall rates."""
    count = max(len(graded), 1)
    return {
        "cited": sum(g["cited"] for g in graded) / count,
        "citation_hit": sum(g["citation_hit"] for g in graded) / count,
        "faithful": sum(g["faithful"] for g in graded) / count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=25, help="how many queries to grade")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY first. This script calls Claude.")

    chunks, retrievers, _config = load_retrievers()
    queries = json.loads(Path("data/queries.json").read_text())
    qrels = json.loads(Path("data/qrels.json").read_text())
    scorer = CrossEncoderScorer()

    graded = []
    for query_id, query in list(queries.items())[: args.limit]:
        print(f"Grading: {query[:70]}")
        graded.append(grade_query(query, qrels[query_id], chunks, retrievers["hybrid"], scorer))

    rates = summarize(graded)
    lines = [
        f"Answer quality on {len(graded)} queries (hybrid retrieval, rerank, top {TOP_PASSAGES} passages).",
        "",
        "| Check | Rate |",
        "|---|---|",
        f"| Answer cites at least one passage | {rates['cited']:.0%} |",
        f"| Cites a passage the answer key marks relevant | {rates['citation_hit']:.0%} |",
        f"| Judged faithful to its passages | {rates['faithful']:.0%} |",
        "",
        "Answers judged unfaithful:",
        "",
    ]
    lines += [f"- **{g['query']}**: {g['answer'][:300]}" for g in graded if not g["faithful"]]
    report = "\n".join(lines)
    print("\n" + report)

    Path("results").mkdir(exist_ok=True)
    Path("results/answers.md").write_text(report + "\n")
    print("\nSaved results/answers.md")


if __name__ == "__main__":
    main()
