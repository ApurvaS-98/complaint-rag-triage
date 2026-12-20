"""Scoring shared by every approach, so all models are measured exactly the same way.

- accuracy: share of complaints with the correct issue.
- macro-F1: F1 computed for each of the 8 issues separately, then averaged (each issue counts equally,
  so a model that ignores small issues is penalized).
- INVALID predictions are not one of the 8 labels, so they can never be correct: they lower accuracy and
  the recall of the true issue. They are never dropped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.labels import INVALID, ISSUE_NAMES


def score(y_true: list[str], y_pred: list[str], seconds: list[float] | None = None) -> dict:
    """Accuracy, macro-F1, invalid rate and (optionally) speed for one approach."""
    assert len(y_true) == len(y_pred), "predictions and labels have different lengths"
    assert set(y_true) <= set(ISSUE_NAMES), "unknown true label"
    out = {
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=ISSUE_NAMES, average="macro", zero_division=0), 4),
        "invalid_rate": round(sum(p == INVALID for p in y_pred) / len(y_pred), 4),
    }
    if seconds is not None:
        s = np.asarray(seconds)
        out["median_sec_per_complaint"] = round(float(np.median(s)), 4)
        out["minutes_per_1k_complaints"] = round(float(s.mean() * 1000 / 60), 2)
    return out


def per_issue(y_true: list[str], y_pred: list[str]) -> pd.DataFrame:
    """Precision, recall, F1 and support for each of the 8 issues."""
    p, r, f, n = precision_recall_fscore_support(y_true, y_pred, labels=ISSUE_NAMES, average=None,
                                              zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "n": n}, index=ISSUE_NAMES).round(3)


def save(name: str, summary: dict, table: pd.DataFrame, results_dir: Path) -> None:
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    table.to_csv(results_dir / f"{name}_per_issue.csv")
