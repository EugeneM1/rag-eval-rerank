# Walkthrough: how this project works

Written for someone new to Python. Read it top to bottom once, then open each
file next to its section.

## The problem RAG solves

A language model only knows what it saw in training. Ask it about your
company's documents, or last week's research, and it will either say it does
not know or make something up.

RAG fixes this in two moves:

1. **Retrieve**: search a collection of documents for passages related to the question.
2. **Generate**: hand those passages to the model and tell it to answer using only them.

The model stops being a memory and becomes a reader. The quality of the answer
is capped by the quality of the search: if the right passage is never found,
the model cannot use it. That is why most of this project is about search, and
about *measuring* search.

## The dataset

We use SciFact, one of the standard BEIR retrieval benchmarks:

- about 5,000 scientific paper abstracts (the **corpus**)
- 300 test claims such as short scientific statements (the **queries**)
- a human-made answer key listing which abstracts are relevant to each claim (the **qrels**)

The answer key is the important part. It lets us compute a score for any
search method, so we can say "reranking improved nDCG by X" instead of
"the answers felt better."

## File by file

### rag/data.py: load and chunk

`load_beir_dataset` downloads the three parts above and reshapes them into
plain Python dictionaries.

`chunk_document` cuts a document into windows of 200 words, where each window
shares 40 words with the one before it.

- Why cut at all? An embedding model squeezes a passage into a single vector.
  Squeeze too much text and the details blur.
- Why overlap? So a sentence sitting on a boundary appears whole in at least one chunk.

SciFact abstracts are mostly short, so many stay as a single chunk. The code
still handles long documents correctly, which matters as soon as you point it
at real files.

### rag/retrievers.py: three ways to search

**Embeddings.** `SentenceTransformerEmbedder` turns text into a list of 384
numbers (a vector). The model was trained so that texts with similar meaning
get vectors pointing in similar directions. "Heart attack" and "myocardial
infarction" share no words but land close together.

**Dense retrieval.** `DenseRetriever` embeds every chunk once and stores the
vectors in a FAISS index. To search, it embeds the question and asks FAISS for
the closest vectors. Closeness is cosine similarity: because the vectors are
normalized to length 1, that is just a dot product.

**BM25.** `BM25Retriever` is old-school keyword search. A chunk scores higher
when it contains the query's words, with more credit for rare words. No model
needed. It is the baseline every neural method has to beat, and it often wins
on exact terms like gene names or ticker symbols.

**Hybrid.** `HybridRetriever` runs both and merges the rankings with
reciprocal rank fusion. BM25 scores and cosine scores are on different scales,
so adding them makes no sense. RRF ignores scores and uses rank positions:
each list gives a chunk 1 / (60 + rank) points. Chunks both methods like rise
to the top.

`chunks_to_docs` converts ranked chunks back to ranked documents, because the
answer key is per document.

### rag/rerank.py: the second opinion

Retrieval embeds the question and the chunks separately. That is what makes
it fast (chunk vectors are computed ahead of time) but it also means the model
never sees the question and the chunk side by side.

A **cross-encoder** reads the question and one chunk together and outputs one
relevance score. It is more accurate and much slower: far too slow to run on
5,000 chunks per question. So we use two stages:

1. Retrieve 50 candidates with the fast method.
2. Rerank only those 50 with the careful method.

This retrieve-then-rerank pattern is how most production search systems work.

### rag/metrics.py: keeping score

All three metrics are written by hand so you can explain each one.

- **Recall@10**: of the correct documents, what fraction appear in our top 10?
  This is the ceiling for the generator.
- **MRR@10**: how high is the first correct document? Rank 1 scores 1, rank 2
  scores 1/2, rank 4 scores 1/4.
- **nDCG@10**: an overall ranking score. Correct documents earn points, fewer
  the lower they sit, then we divide by the best possible score so a perfect
  ranking equals 1.

### evaluate.py: the experiment

Runs all test queries through five systems (BM25, dense, hybrid, dense +
rerank, hybrid + rerank), computes the metrics and the time per query, and
writes a table. The table is the headline of the project.

What the real run showed (see the README for the numbers): hybrid search was
the significant win, and reranking helped embeddings alone but added nothing
on top of hybrid while making each query about 4.6x slower. That is a more
interesting result than "everything helped". The honest conclusion is to ship
hybrid without the reranker on this dataset, and being able to say *why you
would not use a technique* is what interviewers look for.

One likely reason: the reranker was trained on web search questions (MS
MARCO), while SciFact queries are scientific claims. A reranker trained on
closer data might do better. That is a hypothesis you could test, not a fact.

### Is the improvement real? (bootstrap confidence intervals)

Say reranking raises nDCG from 0.65 to 0.69 on 300 queries. Is that a real
improvement, or would a different 300 queries have shown nothing?

`bootstrap_difference` in `rag/metrics.py` answers that. For every query it
takes the difference between the two systems' scores. Then it redraws 300
queries at random *with replacement* from those differences, averages them,
and repeats 10,000 times. The middle 95% of those averages is a confidence
interval for the true improvement. If the interval sits entirely above zero,
the gain is statistically significant.

It is a *paired* test: both systems answer the same queries, so comparing
query by query cancels out how hard each query is. `evaluate.py` writes the
result for each comparison to `results/significance.md`.

### Where does it still fail? (failure analysis)

`evaluate.py` also writes `results/failures.md`: the queries where the best
system found nothing relevant in its top 10, with what it wanted and what it
got. It also counts how many queries reranking improved, hurt, or left alone.
An average can go up while a chunk of queries gets worse, and reading the
failures is how you learn why.

### sweep.py: how deep should the reranker look?

Reranking 100 candidates costs twice as much as reranking 50. Does quality
keep rising? `sweep.py` scores the top 100 candidates once per query, then
replays "what if we had only reranked the top 5, 10, 20, 50?" from those saved
scores. It draws quality and cost on one chart. The depth where the quality
line flattens is the one you would ship.

### evaluate_answers.py: grading the final answers

Everything above measures search. This script measures the answer. For a
sample of queries it generates an answer and checks:

- **Cited**: did it cite any passage at all?
- **Citation hit**: did it cite a passage from a document the human answer
  key marks as relevant? This uses the labels, so no model grades itself.
- **Faithful**: a second Claude call reads the passages and the answer and
  says whether every claim is supported. This pattern is called LLM-as-judge.

The judge is itself a model and can be wrong, which is why the citation-hit
check exists alongside it.

### rag/generate.py and ask.py: the answer

`ask.py` takes a question, gets 30 candidates from hybrid search, reranks
them, keeps the best 5, and sends them to Claude as numbered passages. The
system prompt tells Claude to use only those passages, cite them like [1], and
admit when they do not contain the answer. That last instruction is what
reduces made-up answers.

### tests/

`test_metrics.py` checks each metric against a tiny example solved by hand.
`test_experiments.py` covers the bootstrap test, the reports, the depth sweep
and the answer grading. `test_pipeline.py` runs the whole flow on four fake
documents with stand-in models, so the logic can be tested in a fraction of a second without
downloading anything.

## Questions to be ready for

- **Why not just use embeddings?** They miss exact keyword matches. Hybrid
  search covers both failure modes. Point at your own table for evidence.
- **Why does reranking help?** The cross-encoder sees question and passage
  together; the embedding model never does.
- **Why not rerank everything?** Cost. It scales with the number of
  candidates, so you only rerank a shortlist.
- **How would this scale to millions of documents?** Swap the exact FAISS
  index for an approximate one (HNSW or IVF), and batch the embedding step.
- **How do you know the gain is not noise?** Paired bootstrap confidence
  intervals over queries. Quote the interval from your own run.
- **How did you pick 50 candidates for the reranker?** The depth sweep: show
  the chart and point at where quality flattens.
- **How do you evaluate the answers?** Citation checks against human labels,
  plus an LLM judge for faithfulness. Know the weakness: the judge can be wrong.

## Ideas to extend it

1. Compare chunk sizes (100, 200, 400 words) and chart the effect.
2. Try a stronger embedding model and see whether reranking still helps as much.
3. Point it at your own documents instead of a benchmark.
4. Check the LLM judge itself: hand-label 30 answers and measure how often the judge agrees with you.
