"""Loads everything build_index.py saved, so the scripts stay short."""

import json
from pathlib import Path

from rag.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    SentenceTransformerEmbedder,
    load_chunks,
)


def load_retrievers(data_dir="data"):
    """Returns (chunks, {"bm25": ..., "dense": ..., "hybrid": ...}, config)."""
    data_dir = Path(data_dir)
    if not (data_dir / "index.faiss").exists():
        raise SystemExit("No index found. Run this first:  python build_index.py")

    config = json.loads((data_dir / "config.json").read_text())
    chunks = load_chunks(data_dir / "chunks.jsonl")

    dense = DenseRetriever(SentenceTransformerEmbedder(config["embedding_model"]))
    dense.load(data_dir / "index.faiss")

    bm25 = BM25Retriever()
    bm25.build(chunks)  # BM25 is quick to build, so we don't bother saving it

    retrievers = {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}
    return chunks, retrievers, config
