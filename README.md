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

Run `python evaluate.py` to produce the main table, the significance tests and
the failure report. They are written to the `results/` folder.

<!-- Paste results/results.md here after the first full run. -->
_Not yet run on the full benchmark._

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
