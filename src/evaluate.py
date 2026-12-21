"""Step 5: put every approach side by side, draw confusion matrices, do the error analysis and pick the
30 drafts to grade.

Reads the saved predictions (it calls no model):
  results/tfidf_{split}_predictions.csv
  results/zero_shot_{split}_qwen3-8b.jsonl
  results/rag_{split}_k5_qwen3-8b.jsonl          (also holds the 5-neighbour vote)
  results/retrieval_{split}.json

Usage:
  python -m src.evaluate --split val             # dry run on validation, to check the script
  python -m src.evaluate --split test --final    # Step 5 only

Writes (all with the split in the name):
  results/results_{split}.md / .csv              the results table
  results/confusion_{split}.png                  one confusion matrix per approach
  results/per_issue_f1_{split}.png               F1 per issue, per approach
  results/error_analysis_{split}.md              where and why the approaches go wrong
  results/drafts_to_grade_{split}.md / .csv      30 random RAG drafts + an empty rubric (graded by hand)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from src.labels import INVALID, ISSUE_NAMES
from src.metrics import per_issue, score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
SEED = 42
N_DRAFTS = 30
MODEL = "qwen3-8b"

SHORT = {  # short names for charts and tables
    "Problem with a purchase shown on your statement": "Purchase on statement",
    "Other features, terms, or problems": "Other features/terms",
    "Fees or interest": "Fees or interest",
    "Getting a credit card": "Getting a card",
    "Closing your account": "Closing account",
    "Problem when making payments": "Making payments",
    "Incorrect information on your report": "Incorrect info on report",
    "Advertising and marketing, including promotional offers": "Advertising/promotions",
    INVALID: "INVALID",
}
# chart colours (dataviz reference palette): categorical slots 1-3, a one-hue blue ramp, text inks
SERIES = {"TF-IDF": "#257de0", "Zero-shot": "#f47230", "RAG": "#00b894"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, INK_MUTED = "#1f1f1f", "#6b6b6b"


# ---------- loading ----------
def read_jsonl(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f])


def load(split: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One row per complaint with every approach's prediction, plus the RAG log and retrieval summary."""
    data = pd.read_parquet(PROCESSED / f"{split}.parquet")[["complaint_id", "issue", "narrative", "n_words"]]
    tfidf = pd.read_csv(RESULTS / f"tfidf_{split}_predictions.csv", dtype={"complaint_id": str})
    zs = read_jsonl(RESULTS / f"zero_shot_{split}_{MODEL}.jsonl")
    rag = read_jsonl(RESULTS / f"rag_{split}_k5_{MODEL}.jsonl")
    for name, d in [("TF-IDF", tfidf), ("zero-shot", zs), ("RAG", rag)]:
        assert len(d) == len(data) and set(d["complaint_id"]) == set(data["complaint_id"]), \
            f"{name}: predictions don't cover exactly the {len(data)} {split} complaints (run unfinished?)"
    df = (data.merge(tfidf[["complaint_id", "pred"]].rename(columns={"pred": "TF-IDF"}), on="complaint_id")
              .merge(zs[["complaint_id", "pred", "seconds"]].rename(columns={"pred": "Zero-shot", "seconds": "sec_zs"}),
                     on="complaint_id")
              .merge(rag[["complaint_id", "pred", "vote", "neighbour_matches", "confidence", "seconds"]]
                     .rename(columns={"pred": "RAG", "vote": "Vote", "seconds": "sec_rag"}), on="complaint_id"))
    assert len(df) == len(data), "merge lost rows"
    retrieval = json.loads((RESULTS / f"retrieval_{split}.json").read_text())
    return df, rag, retrieval


# ---------- results table ----------
def results_table(df: pd.DataFrame, rag: pd.DataFrame, split: str) -> pd.DataFrame:
    tf = json.loads((RESULTS / f"tfidf_{split}.json").read_text())
    zs_log = read_jsonl(RESULTS / f"zero_shot_{split}_{MODEL}.jsonl")
    rows = {
        "TF-IDF + logistic regression": {**score(df["issue"].tolist(), df["TF-IDF"].tolist()),
                                         "median_sec_per_complaint": tf["median_sec_per_complaint"],
                                         "minutes_per_1k_complaints": tf["minutes_per_1k_complaints"]},
        "5-neighbour vote (no LLM)": score(df["issue"].tolist(), df["Vote"].tolist()),
        "Zero-shot qwen3:8b": {**score(df["issue"].tolist(), df["Zero-shot"].tolist(), df["sec_zs"].tolist()),
                               "mean_prompt_tokens": round(zs_log["prompt_tokens"].mean(), 1),
                               "mean_output_tokens": round(zs_log["output_tokens"].mean(), 1)},
        "RAG qwen3:8b, k=5": {**score(df["issue"].tolist(), df["RAG"].tolist(), df["sec_rag"].tolist()),
                              "mean_prompt_tokens": round(rag["prompt_tokens"].mean(), 1),
                              "mean_output_tokens": round(rag["output_tokens"].mean(), 1)},
    }
    return pd.DataFrame(rows).T


# ---------- charts ----------
def plot_confusions(df: pd.DataFrame, split: str) -> Path:
    """Row-normalised confusion matrices (each row = 100% of that true issue), same colour scale for all."""
    approaches = ["TF-IDF", "Zero-shot", "RAG"]
    cols = ISSUE_NAMES + ([INVALID] if any((df[a] == INVALID).any() for a in approaches) else [])
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.4), constrained_layout=True)
    for ax, a in zip(axes, approaches):
        cm = confusion_matrix(df["issue"], df[a], labels=cols)[: len(ISSUE_NAMES)]
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                            color="white" if share[i, j] > 0.55 else INK)
        acc = (df[a] == df["issue"]).mean()
        ax.set_title(f"{a}  (accuracy {acc:.1%})", fontsize=13, color=INK, loc="left", pad=10)
        ax.set_xticks(range(len(cols)), [SHORT[c] for c in cols], rotation=40, ha="right", fontsize=9, color=INK)
        ax.set_yticks(range(len(ISSUE_NAMES)), [SHORT[c] for c in ISSUE_NAMES] if a == "TF-IDF" else [],
                      fontsize=9, color=INK)
        ax.set_xlabel("predicted issue", color=INK_MUTED)
        if a == "TF-IDF":
            ax.set_ylabel("true issue", color=INK_MUTED)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"Confusion matrices, {split} set ({len(df):,} complaints). Numbers are counts; "
                 "colour = share of the true issue's row", fontsize=12, color=INK_MUTED, x=0.01, ha="left")
    out = RESULTS / f"confusion_{split}.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def plot_per_issue_f1(df: pd.DataFrame, split: str) -> Path:
    """Grouped horizontal bars: F1 for each issue, one bar per approach."""
    f1 = pd.DataFrame({a: per_issue(df["issue"].tolist(), df[a].tolist())["f1"] for a in SERIES})
    n = df["issue"].value_counts()
    order = n.index.tolist()[::-1]                       # biggest issue on top
    fig, ax = plt.subplots(figsize=(10, 7.5), constrained_layout=True)
    h = 0.26
    for k, (a, colour) in enumerate(SERIES.items()):
        y = np.arange(len(order)) + (1 - k) * (h + 0.02)
        ax.barh(y, f1.loc[order, a], height=h, color=colour, label=a, edgecolor="white", linewidth=1)
    ax.set_yticks(range(len(order)), [f"{SHORT[i]}  (n={n[i]})" for i in order], color=INK, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (higher is better)", color=INK_MUTED)
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0, colors=INK_MUTED)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.set_title(f"F1 per issue, {split} set", loc="left", color=INK, fontsize=13)
    out = RESULTS / f"per_issue_f1_{split}.png"
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


# ---------- error analysis ----------
def md_table(d: pd.DataFrame) -> str:
    return d.to_markdown()


def error_analysis(df: pd.DataFrame, split: str) -> Path:
    approaches = ["TF-IDF", "Zero-shot", "RAG"]
    right = pd.DataFrame({a: df[a] == df["issue"] for a in approaches})
    lines = [f"# Error analysis: {split} set ({len(df):,} complaints)", ""]

    # 1. the most common confusions
    lines += ["## 1. Most common mistakes (true issue → predicted issue)", ""]
    for a in approaches:
        wrong = df.loc[~right[a]]
        top = (wrong.groupby(["issue", a]).size().sort_values(ascending=False).head(6)
               .rename("count").reset_index())
        top["mistake"] = top["issue"].map(SHORT) + " → " + top[a].map(SHORT)
        lines += [f"**{a}** ({len(wrong)} wrong)", "", md_table(top[["mistake", "count"]].set_index("mistake")), ""]

    # 2. how often each issue is predicted vs how often it is true
    counts = pd.DataFrame({"true": df["issue"].value_counts(), **{a: df[a].value_counts() for a in approaches}}) \
        .fillna(0).astype(int)
    counts.index = counts.index.map(SHORT)
    lines += ["## 2. How often each issue is predicted (vs. how often it is true)", "",
              "Over-predicting an issue means the approach uses it as a default.", "", md_table(counts), ""]

    # 3. agreement between approaches
    pattern = right.apply(lambda r: " + ".join(a for a in approaches if r[a]) or "none", axis=1)
    agree = pattern.value_counts().rename("complaints").to_frame()
    agree["share"] = (agree["complaints"] / len(df)).round(3)
    lines += ["## 3. Which approaches get each complaint right", "",
              f"At least one approach is right for **{right.any(axis=1).mean():.1%}** of complaints; "
              f"all three for **{right.all(axis=1).mean():.1%}**; none for **{(~right.any(axis=1)).mean():.1%}**.",
              "", md_table(agree), ""]

    # 4. RAG accuracy by how many neighbours had the right issue
    by_n = df.groupby("neighbour_matches").agg(
        complaints=("issue", "size"), RAG=("RAG", lambda s: (s == df.loc[s.index, "issue"]).mean()),
        Vote=("Vote", lambda s: (s == df.loc[s.index, "issue"]).mean()),
        Zero_shot=("Zero-shot", lambda s: (s == df.loc[s.index, "issue"]).mean())).round(3)
    by_n.index.name = "neighbours with the right issue (of 5)"
    lines += ["## 4. RAG depends on retrieval", "",
              "Accuracy grouped by how many of the 5 retrieved complaints had the true issue.", "",
              md_table(by_n), ""]

    # 5. accuracy by complaint length
    bins = pd.cut(df["n_words"], [0, 100, 250, 500, 10_000], labels=["20-100", "101-250", "251-500", "500+"])
    by_len = right.groupby(bins, observed=True).mean().round(3)
    by_len.insert(0, "complaints", bins.value_counts().reindex(by_len.index))
    by_len.index.name = "words in complaint"
    lines += ["## 5. Accuracy by complaint length", "", md_table(by_len), ""]

    # 6. RAG self-reported confidence
    conf = df.groupby("confidence").agg(complaints=("issue", "size"),
                                        accuracy=("RAG", lambda s: (s == df.loc[s.index, "issue"]).mean())).round(3)
    lines += ["## 6. Is RAG's confidence useful?", "", md_table(conf), ""]

    # 7. complaints every approach got wrong, to read by hand
    hard = df.loc[~right.any(axis=1)].sample(min(10, (~right.any(axis=1)).sum()), random_state=SEED)
    lines += ["## 7. Ten complaints all three approaches got wrong (random, seed 42)", ""]
    for _, r in hard.iterrows():
        text = " ".join(r["narrative"].split()[:90])
        lines += [f"**{r['complaint_id']}**: true *{SHORT[r['issue']]}* · TF-IDF *{SHORT[r['TF-IDF']]}* · "
                  f"zero-shot *{SHORT[r['Zero-shot']]}* · RAG *{SHORT[r['RAG']]}*", "", f"> {text} …", ""]

    out = RESULTS / f"error_analysis_{split}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ---------- drafts to grade ----------
RUBRIC = ["right_issue_addressed", "grounded_in_cases", "no_promises_or_legal_claims", "clear_tone"]


def drafts_to_grade(df: pd.DataFrame, rag: pd.DataFrame, split: str) -> Path:
    """30 random RAG drafts (seed 42) with the complaint, the cases it cited, and empty 1-3 rubric columns."""
    pick = rag.loc[rag["draft_reply"].notna()].sample(N_DRAFTS, random_state=SEED)
    pick = pick.merge(df[["complaint_id", "narrative"]], on="complaint_id")
    sheet = pick[["complaint_id", "issue", "pred", "cited_ids", "draft_reply"]].copy()
    sheet["cited_ids"] = sheet["cited_ids"].apply(lambda c: " ".join(c) if isinstance(c, list) else "")
    for c in RUBRIC:
        sheet[c] = ""
    sheet["notes"] = ""
    sheet.to_csv(RESULTS / f"drafts_to_grade_{split}.csv", index=False)

    lines = [f"# 30 RAG drafts to grade ({split} set, random, seed 42)", "",
             "Score each criterion 1–3 (3 = good) in the CSV next to this file:", "",
             "| Criterion | 3 | 2 | 1 |", "|---|---|---|---|",
             "| Right issue addressed | names the consumer's actual problem | vague or partly off | wrong problem |",
             "| Grounded in the cases | consistent with how similar cases were handled | generic | contradicts them |",
             "| No promises or legal claims | none | soft hint (\"will make it right\") | promises money/outcome or "
             "states a law was broken |",
             "| Clear tone | calm, specific, readable | stiff or wordy | cold, defensive or confusing |", ""]
    for i, r in enumerate(pick.itertuples(), 1):
        mark = "✔" if r.pred == r.issue else "✘"
        lines += [f"## {i}. Complaint {r.complaint_id}",
                  f"True issue: *{r.issue}* · RAG chose: *{r.pred}* {mark} · cited: {', '.join(r.cited_ids or [])}",
                  "", "**Complaint (first 150 words):**", "",
                  f"> {' '.join(r.narrative.split()[:150])} …", "", "**Draft reply:**", "", f"> {r.draft_reply}", ""]
    out = RESULTS / f"drafts_to_grade_{split}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--final", action="store_true", help="required for --split test (Step 5 only)")
    a = p.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Refusing to evaluate on test without --final.")

    df, rag, retrieval = load(a.split)
    table = results_table(df, rag, a.split)
    table.to_csv(RESULTS / f"results_{a.split}.csv")
    shown = table[["accuracy", "macro_f1", "invalid_rate", "median_sec_per_complaint",
                   "minutes_per_1k_complaints"]].copy()
    (RESULTS / f"results_{a.split}.md").write_text(
        f"# Results: {a.split} set ({len(df):,} complaints)\n\n{shown.to_markdown()}\n\n"
        f"Retrieval: precision@5 = {retrieval['precision@5']} (chance {retrieval['chance_precision@5']}), "
        f"precision@1 = {retrieval['precision@1']}\n", encoding="utf-8")
    print(shown.to_string())
    for path in [plot_confusions(df, a.split), plot_per_issue_f1(df, a.split),
                 error_analysis(df, a.split), drafts_to_grade(df, rag, a.split)]:
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
