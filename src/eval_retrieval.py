"""Step 2 check: precision@k of the retrieval index.

precision@k = share of the k retrieved training complaints whose issue matches the query's issue,
averaged over all queries.

Usage:
  python -m src.eval_retrieval                 # validation set (default; use this for any tuning)
  python -m src.eval_retrieval --split test --final   # test set: Step 5 only, never for tuning
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.retrieval import PROCESSED, ROOT, load_index, search_batch

RESULTS = ROOT / "results"


def evaluate(split: str, k: int, n_examples: int) -> None:
    queries = pd.read_parquet(PROCESSED / f"{split}.parquet").reset_index(drop=True)
    _, lookup = load_index()
    assert not set(queries["complaint_id"]) & set(lookup["complaint_id"]), "query complaint is in the index"

    t0 = time.perf_counter()
    hits = search_batch(queries["narrative"].tolist(), k=k)
    secs = time.perf_counter() - t0

    # Per query: how many of the k neighbours share its issue
    queries["matches"] = [int((h["issue"] == q).sum()) for h, q in zip(hits, queries["issue"])]
    queries[f"precision@{k}"] = queries["matches"] / k
    queries["top1_correct"] = [h["issue"].iloc[0] == q for h, q in zip(hits, queries["issue"])]
    # Majority vote of the k neighbours (ties -> the issue of the highest-ranked neighbour among the tied)
    def vote(h: pd.DataFrame) -> str:
        counts = h["issue"].value_counts()
        tied = set(counts[counts == counts.max()].index)
        return next(i for i in h["issue"] if i in tied)
    queries["knn_vote_correct"] = [vote(h) == q for h, q in zip(hits, queries["issue"])]
    queries["top1_score"] = [h["score"].iloc[0] for h in hits]

    # Chance baseline: k random training complaints. P(match) = share of the query's issue in the index.
    train_share = lookup["issue"].value_counts(normalize=True)
    chance = queries["issue"].map(train_share).mean()

    summary = {
        "split": split,
        "k": k,
        "n_queries": len(queries),
        "index_size": len(lookup),
        f"precision@{k}": round(queries[f"precision@{k}"].mean(), 4),
        f"chance_precision@{k}": round(chance, 4),
        "precision@1": round(queries["top1_correct"].mean(), 4),
        f"knn_majority_vote_accuracy@{k}": round(queries["knn_vote_correct"].mean(), 4),
        "share_with_0_matches": round((queries["matches"] == 0).mean(), 4),
        "median_top1_similarity": round(float(queries["top1_score"].median()), 4),
        "ms_per_query_embed_plus_search": round(secs / len(queries) * 1000, 1),
    }
    per_issue = (
        queries.groupby("issue")
        .agg(n=("issue", "size"), precision=(f"precision@{k}", "mean"), share_in_index=("issue", "first"))
        .assign(share_in_index=lambda d: d.index.map(train_share))
        .sort_values("precision", ascending=False)
        .round(3)
    )

    print(json.dumps(summary, indent=2))
    print(f"\nPer-issue precision@{k} ({split}):")
    print(per_issue.to_string())

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"retrieval_{split}.json").write_text(json.dumps(summary, indent=2))
    per_issue.to_csv(RESULTS / f"retrieval_{split}_per_issue.csv")

    # Examples to read by hand: spread across the split (every n-th query), not cherry-picked.
    step = max(1, len(queries) // n_examples)
    lines = [f"# Retrieval examples ({split}, k={k})\n",
             f"Every {step}th query, not cherry-picked. Narratives cut to 300 characters.\n"]
    for i in range(0, step * n_examples, step):
        q, h = queries.iloc[i], hits[i]
        lines.append(f"\n## Query {q['complaint_id']}: *{q['issue']}* ({q['matches']}/{k} match)\n")
        lines.append(f"> {q['narrative'][:300]}...\n")
        lines.append("\n| # | score | issue | match | narrative (start) |\n|---|---|---|---|---|")
        for j, r in h.iterrows():
            text = r["narrative"][:160].replace("|", "/")
            lines.append(f"| {j + 1} | {r['score']:.3f} | {r['issue']} | {'✅' if r['issue'] == q['issue'] else '❌'} | {text}… |")
    (RESULTS / f"retrieval_{split}_examples.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved results/retrieval_{split}.json, _per_issue.csv, _examples.md")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--examples", type=int, default=10)
    p.add_argument("--final", action="store_true", help="required for --split test (Step 5 only)")
    a = p.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Refusing to evaluate on test without --final. Use val for anything you might tune.")
    evaluate(a.split, a.k, a.examples)


if __name__ == "__main__":
    main()
