# Complaint RAG Triage

Routing real CFPB credit card complaints to the right issue category and drafting an acknowledgment,
using retrieval-augmented generation (RAG) with a local LLM. Compares RAG against a zero-shot LLM and a
TF-IDF + logistic regression baseline.

🚧 Work in progress. Results, error analysis and decisions will be added as each step is finished.

## Data
5,000 CFPB credit card complaints with narratives, received July 2025 – June 2026, taken from the CFPB's
narratives archive (the CFPB stopped publishing narratives in August 2026; see [data/README.md](data/README.md)).
Labels are the 8 most common consumer-selected issues. "Problem with a purchase shown on your statement" was
capped at 30% of the sample and the rest sampled in proportion to real frequency. Split by date: train 3,679 /
validation 307 / test 1,014 (newest).

- **Label balance:** the capped top issue is 30%, the smallest ("Advertising and marketing") 6%. Counts per issue
  and split are in [results/issue_counts.csv](results/issue_counts.csv).
- **Length:** median 194 words (~260 tokens), 90th percentile 451 words, longest 4,402.
- **Redaction:** 86% of narratives contain "XXXX" (names, dates, amounts removed), with a median of 6 per complaint.
- **Duplicates:** 1,539 copies of 514 repeated texts (template letters, one copied 339 times) were removed so
  the same text can't appear in both train and test.
- **Drift:** the test months contain more "Other features, terms, or problems" (17% vs 15% in train) and fewer
  "Incorrect information on your report" (5% vs 7%).

Example ("Fees or interest", closed with explanation):
> XXXX of XXXX I paid off my mauirces credit card issued by comenity bank and closed the account, XXXX XXXX I
> received a bill for {$54.00}, the description was listed as fee. I contacted comenity and could not get an
> answer to what the fee was, I was not allowed to dispute it. […]

## Decisions
| Decision | Why |
|---|---|
| Data window July 2025 – June 2026 | Newest 12 months with normal narrative coverage; July 2026 is only 23% published |
| Cap top issue at 30%, rest proportional (seed 42) | Plan's cap; keeps realistic class frequencies |
| Drop narratives < 20 words and exact duplicate texts | Too short to classify; duplicates would leak between train and test |
| Split by whole dates (test ≈ newest 20%, val ≈ newest 300 of the rest) | Mimics production (predicting future complaints); no single day is shared by two splits |