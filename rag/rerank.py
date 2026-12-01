"""Reranking: a slower, smarter model re-sorts the retriever's shortlist.

Retrieval embeds the query and each chunk SEPARATELY, then compares vectors.
That is fast (the chunk vectors are computed once, ahead of time) but coarse.

A cross-encoder reads the query and one chunk TOGETHER and outputs a single
relevance score. It can notice things like negation or which entity a number
belongs to. It is far too slow to run on the whole corpus, so the standard
pattern is two stages:

    retrieve 50 candidates cheaply  ->  rerank those 50 carefully  ->  keep 5
"""


class CrossEncoderScorer:
    """Scores (query, passage) pairs with a pretrained cross-encoder. Runs locally."""

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, query, texts):
        pairs = [(query, text) for text in texts]
        return [float(score) for score in self.model.predict(pairs)]


def rerank(query, results, chunks, scorer, top_n=None):
    """Re-sort retrieved chunks by the scorer's relevance score.

    results - list of (chunk_id, retriever_score) from any retriever
    scorer  - anything with a score(query, texts) method
    Returns a list of (chunk_id, rerank_score), best first.
    """
    if not results:
        return []
    chunk_ids = [chunk_id for chunk_id, _score in results]
    scores = scorer.score(query, [chunks[chunk_id].text for chunk_id in chunk_ids])
    reranked = sorted(zip(chunk_ids, scores), key=lambda pair: pair[1], reverse=True)
    return reranked[:top_n] if top_n else reranked
