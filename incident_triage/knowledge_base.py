"""Retrieval over past (training) tickets.

v1 baseline: TF-IDF + cosine similarity. Any retriever exposing
`search(query, k) -> list[dict]` can replace it (e.g. Gemini embeddings later).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KB_PATH = ROOT / "data" / "processed" / "train.csv"
RESULT_COLUMNS = ["custom_id", "summary", "type", "category", "queue", "priority", "impact"]


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[dict]: ...


class TfidfKnowledgeBase:
    """TF-IDF retriever over ticket body + summary."""

    def __init__(self, df: pd.DataFrame, body_chars: int = 400):
        missing = {"body", *RESULT_COLUMNS} - set(df.columns)
        if missing:
            raise ValueError(f"Knowledge base is missing columns: {sorted(missing)}")
        self.df = df.reset_index(drop=True)
        self.body_chars = body_chars
        docs = (self.df["summary"].fillna("") + " " + self.df["body"].fillna("")).tolist()
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self.matrix = self.vectorizer.fit_transform(docs)

    @classmethod
    def from_csv(cls, path: str | Path | None = None) -> "TfidfKnowledgeBase":
        path = Path(path or os.getenv("KB_PATH") or DEFAULT_KB_PATH)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python scripts/prepare_data.py` first."
            )
        return cls(pd.read_csv(path, dtype={"custom_id": str}))

    def __len__(self) -> int:
        return len(self.df)

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not query or not query.strip() or k <= 0:
            return []
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        k = min(k, len(scores))
        top = scores.argsort()[::-1][:k]
        results = []
        for idx in top:
            row = self.df.iloc[idx]
            item = {col: row[col] for col in RESULT_COLUMNS}
            body = str(row["body"])
            item["body"] = body if len(body) <= self.body_chars else body[: self.body_chars] + "..."
            item["score"] = round(float(scores[idx]), 4)
            results.append(item)
        return results
