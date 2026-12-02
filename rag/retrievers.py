"""Three ways to find relevant chunks: keyword (BM25), vector (dense), and both (hybrid).

Every retriever has the same method:
    search(query, k) -> list of (chunk_id, score), best first
so the rest of the code can swap them freely.
"""

import json
import re
from pathlib import Path

import numpy as np

from rag.data import Chunk

# ---------------------------------------------------------------- embeddings


class SentenceTransformerEmbedder:
    """Turns text into vectors using a pretrained embedding model.

    Texts with similar MEANING get vectors that point in similar directions,
    even if they share no words ("heart attack" vs "myocardial infarction").
    The model runs locally on your machine: no API key, no cost.
    """

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", query_prefix=""):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        # Some models (the BGE family) were trained with a short instruction
        # in front of every QUERY, but not in front of documents. Leaving it
        # off quietly costs accuracy, so we add it here when a model needs it.
        self.query_prefix = query_prefix

    def encode(self, texts):
        # normalize_embeddings=True makes every vector length 1, which means
        # the dot product of two vectors equals their cosine similarity.
        vectors = self.model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=len(texts) > 500
        )
        return np.asarray(vectors, dtype="float32")

    def encode_query(self, query):
        return self.encode([self.query_prefix + query])


# ------------------------------------------------------------ dense retriever


class DenseRetriever:
    """Vector search: embed the query, find the chunks with the closest vectors.

    FAISS is the vector index. IndexFlatIP compares the query against every
    stored vector using the inner product (IP). That is exact, and plenty fast
    for tens of thousands of chunks. Bigger systems switch to approximate
    indexes (HNSW, IVF) that trade a little accuracy for a lot of speed.
    """

    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None

    def build(self, chunks):
        import faiss

        vectors = self.embedder.encode([chunk.text for chunk in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # shape[1] = vector size
        self.index.add(vectors)

    def search(self, query, k):
        query_vector = self.embedder.encode_query(query)
        scores, ids = self.index.search(query_vector, k)
        # FAISS pads with -1 when it has fewer than k vectors.
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def save(self, path):
        import faiss

        faiss.write_index(self.index, str(path))

    def load(self, path):
        import faiss

        self.index = faiss.read_index(str(path))


# ------------------------------------------------------------- BM25 retriever


def tokenize(text):
    """Lowercase and split into words. Good enough for keyword search."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Classic keyword search (what search engines used before neural nets).

    Scores a chunk higher when it contains the query's words, with extra
    weight for RARE words. It needs no model and is a strong baseline:
    great at exact terms (gene names, tickers), blind to synonyms.
    """

    def __init__(self):
        self.bm25 = None

    def build(self, chunks):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([tokenize(chunk.text) for chunk in chunks])

    def search(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]  # indexes of the k highest scores
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


# ------------------------------------------------------------ hybrid retriever


def reciprocal_rank_fusion(result_lists, k, rrf_constant=60):
    """Merge several ranked lists into one.

    BM25 scores and cosine scores are on different scales, so we cannot just
    add them. RRF ignores the scores and uses only the RANKS: each list gives
    a chunk 1 / (60 + rank) points, and we add the points up. A chunk that
    both retrievers rank highly wins.
    """
    points = {}
    for results in result_lists:
        for rank, (chunk_id, _score) in enumerate(results, start=1):
            points[chunk_id] = points.get(chunk_id, 0.0) + 1.0 / (rrf_constant + rank)
    fused = sorted(points.items(), key=lambda item: item[1], reverse=True)
    return fused[:k]


class HybridRetriever:
    """Runs keyword search and vector search, then fuses the two rankings."""

    def __init__(self, retrievers):
        self.retrievers = retrievers

    def search(self, query, k):
        result_lists = [retriever.search(query, k) for retriever in self.retrievers]
        return reciprocal_rank_fusion(result_lists, k)


# --------------------------------------------------------------------- helpers


def chunks_to_docs(results, chunks):
    """Turn a ranked list of chunks into a ranked list of unique doc ids.

    The answer key is per DOCUMENT, but we search per CHUNK. A document is
    ranked by its best chunk, so we keep the first time each doc appears.
    """
    seen = []
    for chunk_id, _score in results:
        doc_id = chunks[chunk_id].doc_id
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def save_chunks(chunks, path):
    with open(path, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps({"doc_id": chunk.doc_id, "text": chunk.text}) + "\n")


def load_chunks(path):
    chunks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        chunks.append(Chunk(chunk_id=len(chunks), doc_id=row["doc_id"], text=row["text"]))
    return chunks
