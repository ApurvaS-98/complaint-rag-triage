# Complaint RAG Triage

Routing real CFPB credit card complaints to the right issue category and drafting an acknowledgment,
using retrieval-augmented generation (RAG) with a local LLM. Compares RAG against a zero-shot LLM and a
TF-IDF + logistic regression baseline.

![Pipeline](docs/pipeline.jpg)

## Results (test set: 1,014 newest complaints, 13 Apr – 30 Jun 2026)
Every setting (prompts, k, model) was chosen on the 307-complaint validation set; the test set was run once.

| Approach | Accuracy | Macro-F1 | Invalid | Median sec / complaint | Minutes / 1K (GTX 1070) |
|---|---|---|---|---|---|
| **TF-IDF + logistic regression** | **68.7%** | **0.618** | 0% | 0.0003 | < 0.01 |
| 5-neighbour majority vote (no LLM) | 58.2% | 0.478 | 0% | ~0.09 | ~1.5 |
| Zero-shot `qwen3:8b` | 59.7% | 0.593 | 0% | 1.13 | 21 |
| RAG `qwen3:8b`, k=5 | 67.7% | 0.607 | 0% | 9.56 | 160 |

Retrieval: precision@5 = 0.491 (chance 0.172), precision@1 = 0.532.

**Findings**
- **TF-IDF is the best router**, by 1 point of accuracy over RAG, at ~1/30,000th of the compute. On validation the two
  were tied (71.7%); on newer test data both dropped and RAG dropped slightly more.
- **Retrieval adds 8 points over zero-shot** with the same model (59.7% → 67.7%). Zero-shot sent 114 of 338 purchase
  disputes to the catch-all "Other features"; RAG sent 10.
- **RAG is only as good as what it retrieves.** When 3+ of the 5 retrieved complaints share the true issue, RAG is
  87–100% accurate; when none do (19% of test complaints), it is 18% accurate, *worse* than zero-shot (42%):
  misleading examples hurt more than no examples.
- **The approaches fail differently.** At least one approach is right for 83% of complaints, all three for 44%.
- **RAG's "medium" confidence carries a signal on test** (36% accurate vs 72% for "high"; 11% of complaints).
  It was weak on validation (18 cases), so it was not used as a routing threshold.
- **Drafts: 2.78 / 3 on the hand-graded rubric** (30 random test drafts, seed 42; graded by the author, see below).
  A keyword scan of all 1,014 drafts found no promised refunds or outcomes; 8 mention regulations and 35 apologise.

### Draft quality (30 random test drafts, 1–3 per criterion)
| Criterion | Average | Share scored 3 |
|---|---|---|
| Right issue addressed | 2.67 | 73% |
| Grounded in the retrieved cases | 2.73 | 73% |
| No promises or legal claims | 2.83 | 87% |
| Clear, calm tone | 2.87 | 87% |

- **Draft quality follows routing:** "right issue addressed" is 2.96 when RAG chose the right category (23 drafts)
  and 1.71 when it didn't (7).
- **One real guardrail break:** "We acknowledge that this reporting may be inaccurate… to ensure the information is
  corrected" concedes fault and promises an outcome. The keyword scan missed it; reading caught it.
- **Fixable habits:** two drafts tell the consumer the internal category ("categorized under 'Problem with a
  purchase…'"); a few soft assurances ("committed to resolving this matter to your satisfaction"); one vague draft.
- **Who graded:** the author graded 10 drafts in full and the first criterion of 10 more; Claude Code drafted the
  remaining scores with a written reason for each, which the author reviewed and approved. One stricter rule was then
  applied to all 30. Scores and reasons: [results/drafts_to_grade_test_byme.csv](results/drafts_to_grade_test_byme.csv).

Details: [results/results_test.md](results/results_test.md), [confusion matrices](results/confusion_test.png),
[F1 per issue](results/per_issue_f1_test.png), [error analysis](results/error_analysis_test.md).

![Confusion matrices](results/confusion_test.png)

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

## Retrieval
Training complaints (3,679) are embedded with `BAAI/bge-small-en-v1.5` on CPU and stored in a FAISS `IndexFlatIP`
on normalized vectors (= cosine similarity). `search_similar(text, k)` in [src/retrieval.py](src/retrieval.py)
returns the k nearest past complaints with issue, company response and score.

| Validation (307 complaints) | Value |
|---|---|
| precision@5 | **0.517** (chance: 0.175) |
| precision@1 | 0.551 |
| majority vote of 5 neighbours (as a classifier) | 0.612 accuracy |
| embed + search time | 76 ms per complaint (CPU) |

Reading results by hand showed many "mismatched" neighbours are about the same problem under an overlapping label
(e.g. late payments filed as "Problem when making payments" vs "Incorrect information on your report"), and that
the company name strongly influences which neighbours are returned. Test-set precision@5 is reported with the final
results.

## Baselines (validation, 307 complaints)
| Approach | Accuracy | Macro-F1 | Invalid | Median sec / complaint | Minutes / 1K |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | **71.7%** | **0.644** | 0% | 0.0003 | 0.01 |
| Zero-shot `qwen3:4b-instruct` (local) | 68.1% | 0.612 | 0.7% | 0.64 | 12.5 |
| Zero-shot `qwen3:8b` (local) | 61.6% | 0.606 | 0% | 1.03 | 18.8 |

- The zero-shot prompt ([prompts/zero_shot.txt](prompts/zero_shot.txt)) lists issue descriptions built from the CFPB's
  sub-issues. It was checked on 20 training complaints only. The first version made the model copy descriptions into its
  answer (45% invalid), so the answer list was separated out (0% invalid).
- Both LLMs over-predict "Incorrect information on your report" (34–37 predictions vs 12 true), and `qwen3:8b` defaults
  to the catch-all "Other features, terms, or problems" for many purchase disputes. These are labeling conventions that
  issue names alone don't convey, which is what retrieved examples are meant to supply.
- 
## RAG: retrieve, route and draft (validation, 307 complaints)
For each complaint, the 5 most similar training complaints (with their issue and company response) are added to the
prompt ([prompts/rag.txt](prompts/rag.txt)). One structured-JSON call returns the category, the cited cases, a
confidence level and a 3–4 sentence acknowledgment with guardrails (no promised refunds or outcomes, no legal
conclusions, no invented details).

| Approach | Accuracy | Macro-F1 | Invalid | Median sec / complaint | Minutes / 1K |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 71.7% | 0.644 | 0% | 0.0003 | 0.01 |
| Zero-shot `qwen3:8b` | 61.6% | 0.606 | 0% | 1.03 | 18.8 |
| 5-neighbour majority vote (no LLM) | 61.2% | – | – | 0.08 | ~1.3 |
| RAG `qwen3:4b-instruct`, k=5 | 69.1% | 0.607 | 0% | 6.3 | 124 |
| **RAG `qwen3:8b`, k=5** | **71.7%** | **0.646** | 0% | 9.7 | 161 |

- **k = 5** was chosen on validation (k=3: 66.5%, k=10: 68.4% and 50% slower, with prompts near the context limit).
- **Retrieval reverses the model ranking.** Zero-shot, `qwen3:8b` sent 35 of 111 purchase disputes to the catch-all
  issue; with retrieved examples, 3. It goes from 9 points behind the 4B model to 2.6 ahead.
- When the LLM disagrees with the neighbours' majority vote, it is right 55% of the time and the vote 17% (8B).
- **Field order matters with Ollama's structured output.** Ollama sorts schema fields alphabetically, so a field named
  `issue` was generated *after* the reply. Renaming fields so the category comes first removed all invalid outputs
  (4.2% → 0%) and added ~2 points of accuracy.
- Self-reported confidence is not useful for routing: "high" in 94% of answers, which are right 73% of the time.
- On routing alone, RAG ties TF-IDF on validation at ~16,000× the compute; its added value is the drafted reply.
  
## Decisions
| Decision | Why |
|---|---|
| Data window July 2025 – June 2026 | Newest 12 months with normal narrative coverage; July 2026 is only 23% published |
| Cap top issue at 30%, rest proportional (seed 42) | Plan's cap; keeps realistic class frequencies |
| Drop narratives < 20 words and exact duplicate texts | Too short to classify; duplicates would leak between train and test |
| Split by whole dates (test ≈ newest 20%, val ≈ newest 300 of the rest) | Mimics production (predicting future complaints); no single day is shared by two splits |
| Unwrap `b'...'` bytes-literal narratives (1% of rows) | Raw-data format bug; would feed junk characters to the models |
| No BGE query prefix | Complaint-to-complaint search is symmetric |
| Accept 512-token truncation (12.5% of complaints) | Problem is usually stated early; revisit if long complaints retrieve badly |
| Retrieval checked on validation; test only for final results | Anything changed because of a test score would be tuning on test |
| Issue descriptions from CFPB sub-issues (training period) | Grounded definitions; e.g. 72% of "Getting a credit card" complaints are cards opened without consent |
| Zero-shot prompt fixed after 20 training complaints, then frozen | Fixed the format problem in the prompt, not by loosening the answer check; no further tuning of a baseline |
| Invalid LLM answers count as wrong | A broken answer is a failure in production too |
| RAG: k = 5 retrieved complaints | Best validation accuracy and macro-F1; more examples were less similar and slower |
| Schema field names in alphabetical = generation order | Ollama sorts fields; the category must be decided before the reply |
| Cited ids restricted to the ids shown (per-call schema enum) | The model otherwise copied the display format ("Case 123") |
| Final model `qwen3:8b` | Plan's choice; with RAG it beat `qwen3:4b-instruct` on validation (71.7% vs 69.1%, macro-F1 0.646 vs 0.607) |
| Test set run once, after every setting was frozen | No result on test fed back into any choice |
