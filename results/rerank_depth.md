Hybrid retrieval, then reranking the top N candidates. Time is the measured cost per scored pair times N.

| Candidates reranked | nDCG@10 | Rerank ms/query |
|---|---|---|
| 0 | 0.693 | 0 |
| 5 | 0.690 | 10 |
| 10 | 0.690 | 20 |
| 20 | 0.701 | 41 |
| 50 | 0.698 | 102 |
| 100 | 0.697 | 204 |
