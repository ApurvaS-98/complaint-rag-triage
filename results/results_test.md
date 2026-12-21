# Results: test set (1,014 complaints)

|                              |   accuracy |   macro_f1 |   invalid_rate |   median_sec_per_complaint |   minutes_per_1k_complaints |
|:-----------------------------|-----------:|-----------:|---------------:|---------------------------:|----------------------------:|
| TF-IDF + logistic regression |     0.6874 |     0.6179 |              0 |                     0.0003 |                        0    |
| 5-neighbour vote (no LLM)    |     0.5819 |     0.4776 |              0 |                   nan      |                      nan    |
| Zero-shot qwen3:8b           |     0.5966 |     0.5929 |              0 |                     1.131  |                       21.12 |
| RAG qwen3:8b, k=5            |     0.6765 |     0.6067 |              0 |                     9.558  |                      159.86 |

Retrieval: precision@5 = 0.4911 (chance 0.1721), precision@1 = 0.5316
