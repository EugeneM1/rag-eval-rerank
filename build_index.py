"""Step 1: download the dataset, chunk it, embed it, and save the vector index.

    python build_index.py                  # SciFact, about 5k documents
    python build_index.py --dataset fiqa   # financial Q&A, about 57k documents

Embedding is the slow part, so we do it once here and save the result.
The other scripts just load what this one saved into the data/ folder.
"""

import argparse
import json
import time
from pathlib import Path

from rag.data import chunk_corpus, load_beir_dataset
from rag.retrievers import DenseRetriever, SentenceTransformerEmbedder, save_chunks

DATA_DIR = Path("data")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max-words", type=int, default=200, help="chunk size in words")
    parser.add_argument("--overlap", type=int, default=40, help="words shared by neighboring chunks")
    args = parser.parse_args()

    print(f"Downloading {args.dataset}...")
    corpus, queries, qrels = load_beir_dataset(args.dataset)
    print(f"  {len(corpus)} documents, {len(queries)} test queries")

    chunks = chunk_corpus(corpus, args.max_words, args.overlap)
    print(f"  split into {len(chunks)} chunks")

    print(f"Embedding with {args.embedding_model} (the slow step)...")
    start = time.time()
    retriever = DenseRetriever(SentenceTransformerEmbedder(args.embedding_model))
    retriever.build(chunks)
    print(f"  done in {time.time() - start:.0f}s")

    DATA_DIR.mkdir(exist_ok=True)
    retriever.save(DATA_DIR / "index.faiss")
    save_chunks(chunks, DATA_DIR / "chunks.jsonl")
    (DATA_DIR / "queries.json").write_text(json.dumps(queries))
    (DATA_DIR / "qrels.json").write_text(json.dumps(qrels))
    (DATA_DIR / "config.json").write_text(
        json.dumps({"dataset": args.dataset, "embedding_model": args.embedding_model})
    )
    print(f"Saved everything to {DATA_DIR}/. Next: python evaluate.py")


if __name__ == "__main__":
    main()
