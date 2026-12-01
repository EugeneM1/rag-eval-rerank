"""Loading the dataset and cutting documents into chunks.

A retrieval benchmark has three parts:
  corpus  - the documents we search over        {doc_id: {"title": ..., "text": ...}}
  queries - the questions people ask            {query_id: "question text"}
  qrels   - the answer key ("query relevance")  {query_id: {doc_id: relevance_score}}

The answer key is what lets us *measure* retrieval instead of guessing.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    """One searchable piece of a document."""

    chunk_id: int  # position of this chunk in the full list of chunks
    doc_id: str  # which document the chunk came from
    text: str  # the words we embed and search


def chunk_document(doc_id, title, text, max_words=200, overlap=40):
    """Split one document into overlapping windows of words.

    Why chunk? Embedding models summarize a passage into ONE vector. If the
    passage is too long, details get blurred together and retrieval gets worse.
    Why overlap? So a sentence that straddles a boundary still appears whole
    in at least one chunk.

    Returns a list of strings. The title is put at the front of every chunk so
    each chunk still "knows" what document it belongs to.
    """
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")

    words = text.split()
    prefix = f"{title}. " if title else ""

    if len(words) <= max_words:
        return [prefix + text.strip()]

    pieces = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        pieces.append(prefix + " ".join(window))
        if start + max_words >= len(words):
            break  # this window already reached the end of the document
    return pieces


def chunk_corpus(corpus, max_words=200, overlap=40):
    """Chunk every document. Returns one flat list of Chunk objects."""
    chunks = []
    for doc_id, doc in corpus.items():
        for piece in chunk_document(doc_id, doc.get("title", ""), doc["text"], max_words, overlap):
            chunks.append(Chunk(chunk_id=len(chunks), doc_id=doc_id, text=piece))
    return chunks


def load_beir_dataset(name="scifact", split="test"):
    """Download a BEIR benchmark dataset from the Hugging Face Hub.

    BEIR is the standard set of retrieval benchmarks. Good choices here:
      "scifact" - 5k scientific abstracts, 300 test claims (small and fast)
      "fiqa"    - 57k financial posts, 648 test questions (bigger, slower)

    Returns (corpus, queries, qrels) in the shapes described at the top of
    this file. Only queries that appear in the answer key are kept.
    """
    from datasets import load_dataset  # imported here so tests don't need it

    repo = f"mteb/{name}"

    def first_split(config):
        # Each part lives in its own "config". Take whatever split it has.
        dataset_dict = load_dataset(repo, config)
        return dataset_dict[list(dataset_dict.keys())[0]]

    def get_id(row):
        return str(row["_id"] if "_id" in row else row["id"])

    corpus = {
        get_id(row): {"title": row.get("title") or "", "text": row["text"]}
        for row in first_split("corpus")
    }
    all_queries = {get_id(row): row["text"] for row in first_split("queries")}

    qrels = {}
    for row in load_dataset(repo, "default", split=split):
        if row["score"] > 0:  # 0 means "judged and NOT relevant"
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    return corpus, queries, qrels
