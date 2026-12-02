Change in nDCG@10 with a 95% confidence interval (paired bootstrap, 10,000 resamples).
If the interval does not include 0, the difference is statistically significant.

| Comparison | Change in nDCG@10 | 95% interval | Significant? |
|---|---|---|---|
| Dense vs BM25 | +0.002 | -0.037 to +0.040 | no |
| Hybrid vs Dense | +0.047 | +0.021 to +0.072 | yes |
| Dense + rerank vs Dense | +0.045 | +0.014 to +0.077 | yes |
| Hybrid + rerank vs Hybrid | +0.001 | -0.027 to +0.030 | no |
