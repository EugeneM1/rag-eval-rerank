Dataset: scifact (300 queries, 7727 chunks)  
Embedding model: sentence-transformers/all-MiniLM-L6-v2  
Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2 over the top 50 candidates

| System | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | ms/query |
|---|---|---|---|---|---|
| BM25 | 0.726 | 0.774 | 0.618 | 0.651 | 17 |
| Dense | 0.743 | 0.803 | 0.610 | 0.653 | 15 |
| Hybrid | 0.763 | 0.827 | 0.664 | 0.700 | 29 |
| Dense + rerank | 0.752 | 0.818 | 0.670 | 0.699 | 114 |
| Hybrid + rerank | 0.758 | 0.824 | 0.670 | 0.701 | 134 |
