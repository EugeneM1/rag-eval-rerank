# RAG with retrieval evaluation and reranking

A retrieval-augmented generation (RAG) system built to answer one question with
numbers instead of vibes: **how much does each retrieval technique actually help?**

It compares five retrieval setups on a public benchmark with a human-labeled
answer key, then uses the best one to answer questions with Claude, citing sources.

```
question
   |
   v
[ BM25 keyword search ]  +  [ vector search over embeddings (FAISS) ]
            \                    /
             reciprocal rank fusion      -> 30-50 candidate chunks
                      |
                      v
           cross-encoder reranker        -> top 5 chunks
                      |
                      v
        Claude answers with [1][2] citations
```

## What it does

| Stage | What | How |
|---|---|---|
| Chunking | Split documents into overlapping word windows | `rag/data.py` |
| Embeddings | Local embedding model, vectors stored in a FAISS index | `rag/retrievers.py` |
| Retrieval | BM25, dense, and hybrid (reciprocal rank fusion) | `rag/retrievers.py` |
| Reranking | Cross-encoder re-scores the shortlist | `rag/rerank.py` |
| Evaluation | Recall@k, MRR@10, nDCG@10, latency, implemented from scratch | `rag/metrics.py`, `evaluate.py` |
| Significance | Paired bootstrap confidence intervals: is each gain real or luck? | `rag/metrics.py`, `evaluate.py` |
| Failure analysis | Lists the queries the best system still misses; counts where reranking helped vs hurt | `evaluate.py` |
| Rerank depth experiment | Quality vs cost as the reranker sees 5 to 100 candidates, with a chart | `sweep.py` |
| Answer evaluation | Citation checks against the answer key, plus an LLM judge for faithfulness | `evaluate_answers.py` |
| Generation | Claude answers from the retrieved passages only, with citations | `rag/generate.py`, `ask.py` |

## Results

Full run on a MacBook Pro (CPU). Dataset: scifact (300 queries, 7727 chunks)  
Embedding model: sentence-transformers/all-MiniLM-L6-v2  
Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 over the top 50 candidates

| System | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | ms/query |
|---|---|---|---|---|---|
| BM25 | 0.726 | 0.774 | 0.618 | 0.651 | 17 |
| Dense | 0.743 | 0.803 | 0.610 | 0.653 | 15 |
| Hybrid | 0.763 | 0.827 | 0.664 | 0.700 | 29 |
| Dense + rerank | 0.752 | 0.818 | 0.670 | 0.699 | 114 |
| Hybrid + rerank | 0.758 | 0.824 | 0.670 | 0.701 | 134 |

**Are the differences real?** Change in nDCG@10 with a 95% confidence interval
(paired bootstrap over the 300 queries, 10,000 resamples):

| Comparison | Change in nDCG@10 | 95% interval | Significant? |
|---|---|---|---|
| Dense vs BM25 | +0.002 | -0.037 to +0.040 | no |
| Hybrid vs Dense | +0.047 | +0.021 to +0.072 | yes |
| Dense + rerank vs Dense | +0.045 | +0.014 to +0.077 | yes |
| Hybrid + rerank vs Hybrid | +0.001 | -0.027 to +0.030 | no |

**What the numbers say**

- Keyword search and embeddings are tied on their own (0.651 vs 0.653, not significant).
- Combining them is the biggest win: hybrid adds +0.047 nDCG@10, and the interval excludes zero.
- Reranking helps dense retrieval (+0.045, significant) but adds nothing on top
  of hybrid (+0.001, not significant) while costing about 4.6x the latency
  (134 ms vs 29 ms per query). Query by query, it improved 51 and hurt 59.
- So on this dataset, with these models, the setup to ship is hybrid without the reranker.
- 48 of 300 queries still have no relevant document in the top 10. See
  [results/failures.md](results/failures.md).

**Rerank depth.** Quality stays flat (0.69 to 0.70) however many candidates the
reranker sees, while cost grows linearly:

![Rerank depth: quality vs cost](results/rerank_depth.png)

**Answer quality.** 25 queries answered by Claude from the top 5 passages, then graded:

| Check | Rate |
|---|---|
| Answer cites at least one passage | 96% (24 of 25) |
| Cites a passage the human answer key marks relevant | 68% (17 of 25) |
| Judged faithful to its passages by a second model call | 92% (23 of 25) |

Caveats: this is a small sample. Of the two answers marked unfaithful, one was
an empty response from the model, and the other was flagged by the judge and
has not been checked by hand. See [results/answers.md](results/answers.md).

## Run it

Needs Python 3.10 or newer.

One command does everything (environment, install, index, evaluation, experiments):

```bash
bash run.sh
```

Or step by step:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python build_index.py            # download SciFact, chunk, embed, save index
python evaluate.py               # compare the five systems
python evaluate.py --limit 50    # or a quick version first
python sweep.py                  # rerank depth experiment and chart
python compare.py                # stronger models and a second dataset (long run)

export ANTHROPIC_API_KEY=your-key-here
python ask.py "Does vitamin D deficiency affect bone health?"
python evaluate_answers.py       # grade 25 generated answers
```

The first run downloads the dataset and two small models (about 200 MB total).
Everything except the final answer step runs locally for free.

To try the financial Q&A benchmark instead: `python build_index.py --dataset fiqa`
(about 57k documents, so embedding takes much longer).

## Tests

```bash
python -m pytest
```

The tests check the metrics against hand-computed answers and run the whole
pipeline on a tiny corpus using stand-in models, so they finish in under a second.

## How it works

See [WALKTHROUGH.md](WALKTHROUGH.md) for a plain-English tour of every file.
