# Results: val set (307 complaints)

|                              |   accuracy |   macro_f1 |   invalid_rate |   median_sec_per_complaint |   minutes_per_1k_complaints |
|:-----------------------------|-----------:|-----------:|---------------:|---------------------------:|----------------------------:|
| TF-IDF + logistic regression |     0.7166 |     0.6443 |              0 |                     0.0003 |                        0.01 |
| 5-neighbour vote (no LLM)    |     0.6124 |     0.5077 |              0 |                   nan      |                      nan    |
| Zero-shot qwen3:8b           |     0.6156 |     0.6064 |              0 |                     1.031  |                       18.8  |
| RAG qwen3:8b, k=5            |     0.7166 |     0.6456 |              0 |                     9.657  |                      161.17 |

Retrieval: precision@5 = 0.5166 (chance 0.1749), precision@1 = 0.5505
