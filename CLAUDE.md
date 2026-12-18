# CFPB Complaint Triage (RAG)

## Goal
Build a RAG pipeline that reads a real CFPB credit card complaint, retrieves similar past complaints,
routes it to one of 8 issue categories and drafts an acknowledgment. Evals compare three approaches on the
same held-out test set: TF-IDF + logistic regression, zero-shot LLM, and RAG LLM. Full plan: `CFPB_ project_plan.docx`.

## Working with the user
- The user is learning. Explain what each piece of code does and why each decision was made.
- Record the what/why/how of every step in `notes.md` and add each decision to its decision log.
- Do one core step (1–5) at a time. Ask before starting the next step.

## Layout
- `data/raw/`: downloaded CFPB archive (never committed)
- `data/processed/`: filtered/cleaned splits: train, val, test (never committed)
- `src/`: real logic as .py scripts (e.g. `src/retrieval.py`)
- `notebooks/`: exploring and showing results only
- `prompts/`: the exact prompts used
- `results/`: predictions, results table, confusion matrices, graded drafts

## Environment
- Windows 11, Python 3.12 virtual env at `.venv/` (activate: `.venv\Scripts\activate`)
- Embeddings: `BAAI/bge-small-en-v1.5` on CPU (sentence-transformers); vectors in FAISS `IndexFlatIP` on normalized vectors
- LLM: Ollama locally on a GTX 1070 (8 GB). `qwen3:4b-instruct` while building, `qwen3:8b` for final results.
  `num_ctx` = 8192, temperature 0. Thinking off: pass `think=False` for `qwen3:8b`. Do NOT use plain `qwen3:4b`:
  it is the thinking-only 2507 model and `think=False` only hides its reasoning (it still generates it).
- Model files live outside the repo: Ollama in `E:\Models\ollama` (`OLLAMA_MODELS`), Hugging Face in
  `E:\Models\huggingface` (`HF_HOME`). Both are set as Windows user environment variables.

## Rules (non-negotiable)
- Never use the test set for tuning prompts, k or thresholds; tune on the validation slice only.
- Index the training set only.
- Split by date, never randomly.
- Count invalid LLM outputs as wrong; never drop them or retry until they pass.
- Temperature 0; fixed random seed (42).
- Log prompt tokens, output tokens and latency for every LLM call.
- Read the large archive in chunks; never load it whole.
- Run on 50 rows first before any long run.
- Add sanity checks: row counts after each filter, label counts, and an assert that no complaint ID is in both train and test.
- Never change a metric or drop hard rows to make results look better.
