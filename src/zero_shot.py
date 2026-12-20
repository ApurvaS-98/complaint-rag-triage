"""Step 3: zero-shot LLM classification (issue names + descriptions, no examples).

Usage:
  python -m src.zero_shot --split train --n 20          # prompt check on 20 TRAINING complaints
  python -m src.zero_shot --split val --n 50            # 50-row trial
  python -m src.zero_shot --split val                   # full validation run
  python -m src.zero_shot --split val --model qwen3:8b  # final model
  python -m src.zero_shot --split test --final --model qwen3:8b   # Step 5 only

Each call is appended to a .jsonl log as soon as it finishes, so a long run that stops can be resumed
(already-finished complaints are skipped; nothing is ever re-asked to get a better answer).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.labels import INVALID, ISSUE_NAMES, ISSUES
from src.llm import DEV_MODEL, call, warm_up
from src.metrics import per_issue, save, score

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
PROMPT_PATH = ROOT / "prompts" / "zero_shot.txt"
SEED = 42
_LOOKUP = {name.lower(): name for name in ISSUE_NAMES}


def build_prompt(narrative: str) -> str:
    # Descriptions and the list of valid answers are kept apart: when they were on one line
    # ("Name: description"), the model copied the whole line and 45% of answers were invalid.
    descriptions = "\n".join(f"* {name} = {desc}" for name, desc in ISSUES.items())
    names = "\n".join(ISSUE_NAMES)
    return PROMPT_PATH.read_text(encoding="utf-8").format(
        issue_descriptions=descriptions, narrative=narrative, issue_names=names)


def parse(text: str) -> str:
    """Map the reply to one of the 8 issues, or INVALID.

    Only formatting is forgiven: surrounding whitespace, quotes, asterisks, a leading "- ",
    a trailing period, and upper/lower case. Anything else (extra words, two issues, a made-up
    issue) is INVALID and counts as wrong.
    """
    t = text.strip().strip("\"'*`").strip()
    t = re.sub(r"^-\s*", "", t).rstrip(".").strip()
    return _LOOKUP.get(t.lower(), INVALID)


def load_rows(split: str, n: int | None) -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / f"{split}.parquet")
    if n is None:
        return df
    # train: a random sample (seed 42) for prompt checks; val/test: first n rows in date order
    return df.sample(n=n, random_state=SEED) if split == "train" else df.head(n)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=None, help="only the first n rows (random n for train)")
    p.add_argument("--model", default=DEV_MODEL)
    p.add_argument("--final", action="store_true", help="required for --split test (Step 5 only)")
    a = p.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Refusing to run on test without --final.")

    rows = load_rows(a.split, a.n)
    tag = f"zero_shot_{a.split}{'' if a.n is None else f'_n{a.n}'}_{a.model.replace(':', '-')}"
    log_path = RESULTS / f"{tag}.jsonl"
    RESULTS.mkdir(exist_ok=True)
    done = {}
    if log_path.exists():
        done = {r["complaint_id"]: r for r in map(json.loads, log_path.read_text(encoding="utf-8").splitlines())}
        print(f"Resuming: {len(done)} complaints already done in {log_path.name}")

    warm_up(a.model)
    with log_path.open("a", encoding="utf-8") as log:
        for row in tqdm(rows.itertuples(), total=len(rows), desc=a.model):
            if row.complaint_id in done:
                continue
            out = call(build_prompt(row.narrative), model=a.model, max_tokens=32)
            rec = {"complaint_id": row.complaint_id, "issue": row.issue, "raw": out["text"],
                   "pred": parse(out["text"]), **{k: v for k, v in out.items() if k != "text"}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            done[row.complaint_id] = rec

    recs = pd.DataFrame([done[c] for c in rows["complaint_id"]])
    summary = {"approach": "zero_shot", "model": a.model, "split": a.split,
               **score(recs["issue"].tolist(), recs["pred"].tolist(), recs["seconds"].tolist()),
               "mean_prompt_tokens": round(recs["prompt_tokens"].mean(), 1),
               "mean_output_tokens": round(recs["output_tokens"].mean(), 1),
               "max_prompt_tokens": int(recs["prompt_tokens"].max()),
               "context_overflows": int(recs["context_overflow"].sum())}
    table = per_issue(recs["issue"].tolist(), recs["pred"].tolist())
    print(pd.Series(summary).to_string())
    print("\nPer issue:\n" + table.to_string())
    invalid = recs[recs["pred"] == INVALID]
    if len(invalid):
        print(f"\nInvalid outputs ({len(invalid)}):")
        for r in invalid.head(10).itertuples():
            print(f"  {r.complaint_id}: {r.raw!r}")
    save(tag, summary, table, RESULTS)
    print(f"\nSaved results/{tag}.json, _per_issue.csv, .jsonl")


if __name__ == "__main__":
    main()
