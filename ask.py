"""Step 3: ask a question and get an answer with citations.

    python ask.py "Does vitamin D deficiency affect bone health?"

Pipeline: hybrid retrieval (30 chunks) -> rerank -> top 5 -> Claude answers.
Needs ANTHROPIC_API_KEY set. Without it, you still see the retrieved passages.
"""

import argparse
import os

from rag.generate import answer
from rag.pipeline import load_retrievers
from rag.rerank import CrossEncoderScorer, rerank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--top", type=int, default=5, help="passages given to the model")
    args = parser.parse_args()

    chunks, retrievers, _config = load_retrievers()

    candidates = retrievers["hybrid"].search(args.question, 30)
    best = rerank(args.question, candidates, chunks, CrossEncoderScorer(), top_n=args.top)
    passages = [chunks[chunk_id].text for chunk_id, _score in best]

    if os.environ.get("ANTHROPIC_API_KEY"):
        print("\nANSWER\n" + answer(args.question, passages))
    else:
        print("\n(ANTHROPIC_API_KEY is not set, so showing retrieved passages only.)")

    print("\nSOURCES")
    for number, (chunk_id, score) in enumerate(best, start=1):
        chunk = chunks[chunk_id]
        print(f"[{number}] doc {chunk.doc_id} (rerank score {score:.2f}): {chunk.text[:160]}...")


if __name__ == "__main__":
    main()
