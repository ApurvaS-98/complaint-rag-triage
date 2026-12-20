"""Step 3 baseline: TF-IDF + logistic regression.

Trained on train.parquet only (the same 3,679 complaints the RAG index uses), so the comparison is fair.

Usage:
  python -m src.baseline_tfidf                   # score on validation
  python -m src.baseline_tfidf --split test --final   # Step 5 only
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.metrics import per_issue, save, score

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


def build_model():
    """Words/phrases -> TF-IDF scores -> logistic regression (settings from the plan)."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3),     # lowercases by default
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
    )


def top_words(model, n: int = 8) -> None:
    """Print the words/phrases with the largest positive weight for each issue (what the model learned)."""
    vec, clf = model.named_steps["tfidfvectorizer"], model.named_steps["logisticregression"]
    vocab = np.array(vec.get_feature_names_out())
    print(f"\nTop {n} words/phrases per issue (largest weights):")
    for issue, weights in zip(clf.classes_, clf.coef_):
        print(f"  {issue[:45]:45s} {', '.join(vocab[np.argsort(weights)[::-1][:n]])}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--final", action="store_true", help="required for --split test (Step 5 only)")
    a = p.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Refusing to evaluate on test without --final.")

    train = pd.read_parquet(PROCESSED / "train.parquet")
    evalset = pd.read_parquet(PROCESSED / f"{a.split}.parquet")
    assert not set(train["complaint_id"]) & set(evalset["complaint_id"])

    model = build_model()
    t0 = time.perf_counter()
    model.fit(train["narrative"], train["issue"])
    fit_secs = time.perf_counter() - t0

    t0 = time.perf_counter()
    preds = model.predict(evalset["narrative"])
    per_complaint = (time.perf_counter() - t0) / len(evalset)

    vocab_size = len(model.named_steps["tfidfvectorizer"].vocabulary_)
    summary = {"approach": "tfidf_logreg", "split": a.split, **score(evalset["issue"].tolist(), list(preds),
               seconds=[per_complaint] * len(evalset)), "train_seconds": round(fit_secs, 2),
               "vocabulary_size": vocab_size}
    table = per_issue(evalset["issue"].tolist(), list(preds))
    print(pd.Series(summary).to_string())
    print("\nPer issue:\n" + table.to_string())
    top_words(model)

    name = f"tfidf_{a.split}"
    save(name, summary, table, RESULTS)
    evalset.assign(pred=preds)[["complaint_id", "issue", "pred"]].to_csv(RESULTS / f"{name}_predictions.csv", index=False)
    print(f"\nSaved results/{name}.json, _per_issue.csv, _predictions.csv")


if __name__ == "__main__":
    main()
