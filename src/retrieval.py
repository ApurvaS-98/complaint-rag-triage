"""Step 2: embed training complaints, store them in FAISS, and search for similar past complaints.

Build the index once:   python -m src.retrieval
Use it from code:       from src.retrieval import search_similar
                        search_similar("I was charged twice for one purchase", k=5)

How it works
- Each narrative becomes a 384-number vector (BAAI/bge-small-en-v1.5, on CPU).
- Vectors are normalized to length 1, so inner product (dot product) == cosine similarity.
- FAISS IndexFlatIP compares a query against every stored vector (exact search; fast enough for ~4k).
- Only the TRAINING set is indexed, so a val/test complaint can never retrieve itself.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import time

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
INDEX_DIR = PROCESSED / "index"
INDEX_PATH = INDEX_DIR / "train.faiss"
LOOKUP_PATH = INDEX_DIR / "train_lookup.parquet"
BATCH_SIZE = 32


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it (lru_cache remembers the result)."""
    return SentenceTransformer(MODEL_NAME, device="cpu")


def embed(texts: list[str], show_progress: bool = False) -> np.ndarray:
    """Texts -> float32 array of shape (n, 384), each row normalized to length 1.

    No query prefix: queries and stored items are the same kind of text (complaint vs complaint).
    Texts longer than the model's 512-token limit are truncated by the model.
    """
    vecs = get_model().encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )
    return vecs.astype("float32")


def build_index() -> None:
    """Embed train.parquet, build the FAISS index, and save index + lookup table."""
    train = pd.read_parquet(PROCESSED / "train.parquet").reset_index(drop=True)
    print(f"Embedding {len(train):,} training narratives with {MODEL_NAME} on CPU ...")
    t0 = time.perf_counter()
    vecs = embed(train["narrative"].tolist(), show_progress=True)
    secs = time.perf_counter() - t0
    print(f"  done in {secs:.0f} s ({secs / len(train) * 1000:.0f} ms per complaint); shape {vecs.shape}")

    # Sanity checks: right shape, unit length (so inner product really is cosine similarity)
    assert vecs.shape == (len(train), get_model().get_embedding_dimension())
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    assert index.ntotal == len(train)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    # Row i of the lookup table describes vector i in the index.
    train[["complaint_id", "date_received", "issue", "company_response", "narrative"]].to_parquet(
        LOOKUP_PATH, index=False
    )
    print(f"  saved {INDEX_PATH.relative_to(ROOT)} and {LOOKUP_PATH.relative_to(ROOT)}")


@lru_cache(maxsize=1)
def load_index() -> tuple[faiss.Index, pd.DataFrame]:
    """Load the saved index and lookup table once."""
    index = faiss.read_index(str(INDEX_PATH))
    lookup = pd.read_parquet(LOOKUP_PATH)
    assert index.ntotal == len(lookup), "index and lookup table are out of sync; rebuild the index"
    return index, lookup


def search_batch(texts: list[str], k: int = 5) -> list[pd.DataFrame]:
    """Search for many queries at once (faster than one at a time). Returns one DataFrame per query."""
    index, lookup = load_index()
    scores, rows = index.search(embed(texts), k)   # both shape (n_queries, k), best match first
    results = []
    for score_row, idx_row in zip(scores, rows):
        hits = lookup.iloc[idx_row][["complaint_id", "issue", "company_response", "narrative"]].copy()
        hits.insert(1, "score", score_row.round(4))
        results.append(hits.reset_index(drop=True))
    return results


def search_similar(text: str, k: int = 5) -> pd.DataFrame:
    """The k most similar training complaints: complaint_id, score, issue, company_response, narrative."""
    return search_batch([text], k)[0]


if __name__ == "__main__":
    build_index()
