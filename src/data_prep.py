"""Step 1: filter, clean, sample and split CFPB credit card complaints.

Pipeline (row counts are printed after every stage):
  1. Read the archive zips in chunks; keep Product == "Credit card", non-empty narrative,
     Date received in [2025-07-01, 2026-07-01).
  2. Light cleaning: collapse whitespace, keep "XXXX" redactions, drop narratives under 20 words,
     drop duplicate complaint IDs and duplicate narrative texts.
  3. Keep the 8 most common issues.
  4. Sample ~5,000 rows: cap any issue at 30%, sample the rest in proportion to real frequency.
  5. Split by date: newest ~20% -> test; newest ~300 of the remainder -> val; the rest -> train.

Outputs:
  data/processed/{train,val,test}.parquet
  results/issue_counts.csv

Usage:  python -m src.data_prep
"""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

# ----------------------------- settings -----------------------------
SEED = 42
START, END = "2025-07-01", "2026-07-01"   # END is exclusive -> July 2025 .. June 2026
PRODUCT = "Credit card"
N_ISSUES = 8
SAMPLE_SIZE = 5_000
MAX_SHARE = 0.30                           # no issue above 30% of the sample
TEST_SHARE = 0.20
VAL_SIZE = 300
MIN_WORDS = 20

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "narratives_archive"
OUT_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# Raw CSV column -> our short name
COLUMNS = {
    "Complaint ID": "complaint_id",
    "Date received": "date_received",
    "Product": "product",
    "Consumer complaint narrative": "narrative",
    "Issue": "issue",
    "Company response to consumer": "company_response",
}


def log(stage: str, df: pd.DataFrame) -> None:
    print(f"  {len(df):>8,} rows  | {stage}")


# ----------------------------- 1. load + filter -----------------------------
def load_filtered() -> pd.DataFrame:
    """Read every archive zip in 100k-row chunks and keep only matching rows (never the whole file)."""
    kept, total_rows = [], 0
    for path in sorted(RAW_DIR.glob("*.zip")):
        with zipfile.ZipFile(path) as z, z.open(z.infolist()[0].filename) as f:
            for chunk in pd.read_csv(f, dtype=str, usecols=list(COLUMNS), chunksize=100_000):
                total_rows += len(chunk)
                chunk = chunk.rename(columns=COLUMNS)
                mask = (
                    (chunk["product"] == PRODUCT)
                    & (chunk["narrative"].fillna("").str.strip() != "")
                    & (chunk["date_received"] >= START)
                    & (chunk["date_received"] < END)
                )
                kept.append(chunk[mask])
    df = pd.concat(kept, ignore_index=True)
    print(f"  {total_rows:>8,} rows  | all complaints in the archive files")
    log(f"Product == '{PRODUCT}', narrative not empty, {START} <= date < {END}", df)
    return df


# ----------------------------- 2. light cleaning -----------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # ~1% of narratives were stored as Python bytes literals: b'...' with literal "\n" text.
    # Remove the b'/b" wrapper and turn literal \n, \r, \t into spaces. The closing quote is sometimes
    # missing (redaction replaced the end with XXXX), so strip it only when present.
    wrapped = df["narrative"].str.match(r"""^b['"]""")
    df.loc[wrapped, "narrative"] = (
        df.loc[wrapped, "narrative"].str[2:].str.replace(r"""['"]\s*$""", "", regex=True)
    )
    df["narrative"] = df["narrative"].str.replace(r"\\[nrt]", " ", regex=True)
    print(f"  {int(wrapped.sum()):>8,} narratives unwrapped from b'...' bytes literals")
    # Collapse runs of whitespace/newlines into single spaces. "XXXX" redactions are left as they are.
    df["narrative"] = df["narrative"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["date_received"] = pd.to_datetime(df["date_received"])
    df["n_words"] = df["narrative"].str.split().str.len()

    df = df.drop_duplicates("complaint_id")
    log("dropped duplicate complaint IDs", df)

    df = df[df["n_words"] >= MIN_WORDS]
    log(f"dropped narratives under {MIN_WORDS} words", df)

    # Identical narrative text filed more than once (e.g. copy-pasted to several complaints).
    # Keep the earliest so the same text can't end up in both train and test (leakage).
    df = df.sort_values(["date_received", "complaint_id"]).drop_duplicates("narrative", keep="first")
    log("dropped duplicate narrative texts (kept earliest)", df)
    return df


# ----------------------------- 3. top issues -----------------------------
def keep_top_issues(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    counts = df["issue"].value_counts()
    top = counts.head(N_ISSUES).index.tolist()
    print("\n  Issue counts (after cleaning; * = kept):")
    for issue, n in counts.items():
        print(f"   {'*' if issue in top else ' '} {n:>6,}  {n / counts.sum():5.1%}  {issue}")
    df = df[df["issue"].isin(top)]
    print()
    log(f"kept the {N_ISSUES} most common issues", df)
    return df, top


# ----------------------------- 4. sample -----------------------------
def allocate(counts: pd.Series, total: int, max_share: float) -> pd.Series:
    """How many rows to draw per issue: proportional to real frequency, but capped at max_share.

    Capped issues get exactly the cap; the leftover is shared among the others in proportion
    to their size. Repeat in case redistributing pushes another issue over the cap.
    """
    cap = int(total * max_share)
    alloc = pd.Series(0, index=counts.index)
    capped: set[str] = set()
    while True:
        free = [i for i in counts.index if i not in capped]
        remaining = total - cap * len(capped)
        share = counts[free] / counts[free].sum() * remaining
        over = share[share > cap].index
        if len(over) == 0:
            break
        capped.update(over)
    alloc[list(capped)] = cap
    # Largest-remainder rounding so the total is exactly `total`
    floor = np.floor(share).astype(int)
    leftover = remaining - floor.sum()
    floor[(share - floor).sort_values(ascending=False).index[:leftover]] += 1
    alloc[free] = floor
    assert alloc.sum() == total and (alloc <= counts).all()
    return alloc


def sample(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["issue"].value_counts()
    alloc = allocate(counts, SAMPLE_SIZE, MAX_SHARE)
    parts = [df[df["issue"] == issue].sample(n=n, random_state=SEED) for issue, n in alloc.items()]
    out = pd.concat(parts)
    log(f"sampled {SAMPLE_SIZE:,} rows (max {MAX_SHARE:.0%} per issue, rest proportional, seed {SEED})", out)
    return out


# ----------------------------- 5. split by date -----------------------------
def split_by_date(df: pd.DataFrame, n_newest: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Put the ~n_newest most recent rows in `newer`. The cut is made on a whole date, so no single
    day is shared between the two parts (the size can be off by a few rows because of that)."""
    df = df.sort_values(["date_received", "complaint_id"]).reset_index(drop=True)
    cutoff = df["date_received"].iloc[len(df) - n_newest]
    older, newer = df[df["date_received"] < cutoff], df[df["date_received"] >= cutoff]
    return older, newer


# ----------------------------- main -----------------------------
def main() -> None:
    print("Step 1: data prep\n")
    df = load_filtered()
    df = clean(df)
    df, top = keep_top_issues(df)
    full_counts = df["issue"].value_counts()          # real frequency among the 8 issues
    df = sample(df)

    rest, test = split_by_date(df, int(SAMPLE_SIZE * TEST_SHARE))
    train, val = split_by_date(rest, VAL_SIZE)
    print()
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name:5s} {len(part):>5,} rows  {part['date_received'].min():%Y-%m-%d} -> {part['date_received'].max():%Y-%m-%d}")

    # ---------- sanity checks: the script stops here if any rule is broken ----------
    ids = {n: set(p["complaint_id"]) for n, p in [("train", train), ("val", val), ("test", test)]}
    assert not ids["train"] & ids["test"], "complaint ID in both train and test"
    assert not ids["train"] & ids["val"], "complaint ID in both train and val"
    assert not ids["val"] & ids["test"], "complaint ID in both val and test"
    assert train["date_received"].max() < val["date_received"].min(), "val is not newer than train"
    assert val["date_received"].max() < test["date_received"].min(), "test is not newer than val"
    assert len(train) + len(val) + len(test) == SAMPLE_SIZE
    assert set(df["issue"]) == set(top)
    assert df["issue"].value_counts(normalize=True).max() <= MAX_SHARE + 1e-9
    assert not set(train["narrative"]) & set(test["narrative"]), "same narrative text in train and test"
    print("\n  All sanity checks passed.")

    # ---------- save ----------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["complaint_id", "date_received", "narrative", "issue", "company_response", "n_words"]
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[cols].to_parquet(OUT_DIR / f"{name}.parquet", index=False)

    RESULTS_DIR.mkdir(exist_ok=True)
    summary = pd.DataFrame({
        "rows_before_sampling": full_counts,
        "sample": df["issue"].value_counts(),
        "train": train["issue"].value_counts(),
        "val": val["issue"].value_counts(),
        "test": test["issue"].value_counts(),
    }).fillna(0).astype(int).rename_axis("issue")
    summary["sample_share"] = (summary["sample"] / summary["sample"].sum()).round(3)
    summary.to_csv(RESULTS_DIR / "issue_counts.csv")
    print(f"\n  Saved data/processed/{{train,val,test}}.parquet and results/issue_counts.csv\n")
    print(summary.to_string())


if __name__ == "__main__":
    main()
