"""Step 4: RAG classify + draft. Retrieve similar past complaints, show them to the LLM, get structured JSON.

Usage:
  python -m src.rag --split train --n 20 --k 5         # prompt check (the complaint itself is excluded)
  python -m src.rag --split val --n 50 --k 5           # 50-row trial
  python -m src.rag --split val --k 3|5|10             # choose k on validation
  python -m src.rag --split val --k 5 --model qwen3:8b
  python -m src.rag --split test --k 5 --model qwen3:8b --final    # Step 5 only

The reply must match a JSON schema (Ollama structured output). It is still validated: broken JSON, a
missing field or an issue outside the 8 makes the prediction INVALID, which counts as wrong.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.labels import INVALID, ISSUE_NAMES, ISSUES
from src.llm import DEV_MODEL, call, warm_up
from src.metrics import per_issue, save, score
from src.retrieval import search_batch

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
PROMPT_PATH = ROOT / "prompts" / "rag.txt"
SEED = 42
CASE_WORDS = 250          # each retrieved complaint is cut to its first 250 words (the new complaint is not cut)
MAX_REPLY_TOKENS = 400
CONFIDENCE = ["high", "medium", "low"]

# JSON schema given to Ollama: the model can only produce this shape, and it writes the fields in order.
# Ollama (written in Go) sorts the field names alphabetically, whatever order we list them in, so the names
# are chosen so that alphabetical order = the order we want: category -> cited_ids -> confidence -> draft_reply.
# (v1 used "issue", which sorted LAST: the model wrote the whole reply before choosing the category, and when
# the reply got stuck repeating itself the category was never written at all.)
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ISSUE_NAMES},
        "cited_ids": {"type": "array", "items": {"type": "string"}},   # replaced per complaint, see schema_for
        "confidence": {"type": "string", "enum": CONFIDENCE},
        "draft_reply": {"type": "string"},
    },
    "required": ["category", "cited_ids", "confidence", "draft_reply"],
}
assert list(SCHEMA["properties"]) == sorted(SCHEMA["properties"]), "field names must be in alphabetical order"


def schema_for(shown_ids: list[str]) -> dict:
    """The schema with cited_ids limited to the ids actually shown, so the model can't cite anything else.
    (Without this, it copied the display format and cited "Case 15290372" instead of "15290372".)"""
    s = json.loads(json.dumps(SCHEMA))
    s["properties"]["cited_ids"]["items"] = {"type": "string", "enum": shown_ids}
    return s


def truncate(text: str, n_words: int) -> str:
    words = text.split()
    return text if len(words) <= n_words else " ".join(words[:n_words]) + " [...]"


def retrieve(rows: pd.DataFrame, k: int) -> list[pd.DataFrame]:
    """k neighbours per complaint. Fetch k+1 and drop the complaint itself (only happens for training rows)."""
    hits = search_batch(rows["narrative"].tolist(), k=k + 1)
    out = []
    for cid, h in zip(rows["complaint_id"], hits):
        h = h[h["complaint_id"] != cid].head(k).reset_index(drop=True)
        assert len(h) == k and cid not in set(h["complaint_id"])
        out.append(h)
    return out


def build_prompt(narrative: str, cases: pd.DataFrame) -> str:
    descriptions = "\n".join(f"* {name} = {desc}" for name, desc in ISSUES.items())
    blocks = [
        f"[Case {r.complaint_id}] Issue: {r.issue} | Company response: {r.company_response}\n"
        f"\"\"\"{truncate(r.narrative, CASE_WORDS)}\"\"\""
        for r in cases.itertuples()
    ]
    return PROMPT_PATH.read_text(encoding="utf-8").format(
        issue_descriptions=descriptions, cases="\n\n".join(blocks), narrative=narrative)


def validate(text: str, shown_ids: list[str]) -> dict:
    """Check the reply. Any failure -> pred INVALID (counted wrong), with the reason recorded."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {"pred": INVALID, "error": "not valid JSON"}
    if not isinstance(obj, dict) or any(f not in obj for f in SCHEMA["required"]):
        return {"pred": INVALID, "error": "missing field"}
    if obj["category"] not in ISSUE_NAMES:
        return {"pred": INVALID, "error": f"category not one of the 8: {obj['category']!r}"}
    if obj["confidence"] not in CONFIDENCE or not isinstance(obj["cited_ids"], list) \
            or not str(obj["draft_reply"]).strip():
        return {"pred": INVALID, "error": "bad confidence / cited_ids / draft_reply"}
    cited = [str(c) for c in obj["cited_ids"]]
    return {"pred": obj["category"], "error": None, "confidence": obj["confidence"], "cited_ids": cited,
            # ids the model cited that were never shown to it (made-up citations); recorded, not counted wrong
            "bad_citations": [c for c in cited if c not in shown_ids], "draft_reply": obj["draft_reply"]}


def majority(issues: list[str]) -> str:
    """Most common issue among the neighbours; ties go to the highest-ranked one."""
    counts = pd.Series(issues).value_counts()
    tied = set(counts[counts == counts.max()].index)
    return next(i for i in issues if i in tied)


def load_rows(split: str, n: int | None) -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / f"{split}.parquet")
    if n is None:
        return df
    return df.sample(n=n, random_state=SEED) if split == "train" else df.head(n)


def summarize(recs: pd.DataFrame, meta: dict) -> tuple[dict, pd.DataFrame]:
    valid = recs[recs["pred"] != INVALID]
    agrees = recs["pred"] == recs["vote"]
    summary = {
        **meta,
        **score(recs["issue"].tolist(), recs["pred"].tolist(), recs["seconds"].tolist()),
        "retrieval_precision": round(recs["neighbour_matches"].mean() / meta["k"], 4),
        "vote_accuracy": round((recs["vote"] == recs["issue"]).mean(), 4),
        "share_pred_equals_vote": round(agrees.mean(), 4),
        # when the LLM goes against the neighbours' majority, who is right more often?
        "n_overrides": int((~agrees).sum()),
        "llm_right_when_overriding": round((recs.loc[~agrees, "pred"] == recs.loc[~agrees, "issue"]).mean(), 4)
        if (~agrees).any() else None,
        "vote_right_when_overridden": round((recs.loc[~agrees, "vote"] == recs.loc[~agrees, "issue"]).mean(), 4)
        if (~agrees).any() else None,
        "mean_prompt_tokens": round(recs["prompt_tokens"].mean(), 1),
        "max_prompt_tokens": int(recs["prompt_tokens"].max()),
        "mean_output_tokens": round(recs["output_tokens"].mean(), 1),
        "context_overflows": int(recs["context_overflow"].sum()),
        "share_with_bad_citations": round((valid["bad_citations"].str.len() > 0).mean(), 4) if len(valid) else None,
    }
    for level in CONFIDENCE:   # is "high" confidence really more accurate?
        sub = valid[valid["confidence"] == level]
        summary[f"conf_{level}_share"] = round(len(sub) / len(recs), 3)
        summary[f"conf_{level}_accuracy"] = round((sub["pred"] == sub["issue"]).mean(), 3) if len(sub) else None
    return summary, per_issue(recs["issue"].tolist(), recs["pred"].tolist())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--model", default=DEV_MODEL)
    p.add_argument("--final", action="store_true", help="required for --split test (Step 5 only)")
    a = p.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("Refusing to run on test without --final.")

    rows = load_rows(a.split, a.n).reset_index(drop=True)
    tag = f"rag_{a.split}{'' if a.n is None else f'_n{a.n}'}_k{a.k}_{a.model.replace(':', '-')}"
    log_path = RESULTS / f"{tag}.jsonl"
    RESULTS.mkdir(exist_ok=True)
    done = {}
    if log_path.exists():
        done = {r["complaint_id"]: r for r in map(json.loads, log_path.read_text(encoding="utf-8").splitlines())}
        print(f"Resuming: {len(done)} complaints already done in {log_path.name}")

    print(f"Retrieving {a.k} neighbours for {len(rows)} complaints ...")
    neighbours = retrieve(rows, a.k)
    warm_up(a.model)
    with log_path.open("a", encoding="utf-8") as log:
        for row, cases in tqdm(zip(rows.itertuples(), neighbours), total=len(rows), desc=f"{a.model} k={a.k}"):
            if row.complaint_id in done:
                continue
            shown = cases["complaint_id"].tolist()
            out = call(build_prompt(row.narrative, cases), model=a.model, max_tokens=MAX_REPLY_TOKENS,
                       fmt=schema_for(shown))
            rec = {"complaint_id": row.complaint_id, "issue": row.issue, "k": a.k,
                   "case_ids": shown, "case_issues": cases["issue"].tolist(),
                   "case_scores": cases["score"].tolist(),
                   "neighbour_matches": int((cases["issue"] == row.issue).sum()),
                   "vote": majority(cases["issue"].tolist()), "raw": out["text"],
                   **validate(out["text"], shown), **{k: v for k, v in out.items() if k != "text"}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            done[row.complaint_id] = rec

    recs = pd.DataFrame([done[c] for c in rows["complaint_id"]])
    summary, table = summarize(recs, {"approach": "rag", "model": a.model, "split": a.split, "k": a.k,
                                      "case_words": CASE_WORDS})
    print(pd.Series(summary).to_string())
    print("\nPer issue:\n" + table.to_string())
    bad = recs[recs["pred"] == INVALID]
    for r in bad.head(10).itertuples():
        print(f"  INVALID {r.complaint_id}: {r.error} | {str(r.raw)[:120]!r}")
    save(tag, summary, table, RESULTS)
    print(f"\nSaved results/{tag}.json, _per_issue.csv, .jsonl")


if __name__ == "__main__":
    main()
