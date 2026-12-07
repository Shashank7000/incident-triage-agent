"""Retrieval over past (training) tickets.

Two interchangeable retrievers share the `search(query, k) -> list[dict]` interface:
  TfidfKnowledgeBase      v1 baseline: TF-IDF + cosine similarity (no API calls)
  EmbeddingKnowledgeBase  Gemini embeddings + exact cosine search (FAISS when available)
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KB_PATH = ROOT / "data" / "processed" / "train.csv"
DEFAULT_CACHE_DIR = ROOT / "data" / "embeddings"
DEFAULT_EMBED_MODEL = "gemini-embedding-2"
RESULT_COLUMNS = ["custom_id", "summary", "type", "category", "queue", "priority", "impact"]

# (texts, task_type) -> array of shape (len(texts), dim)
EmbedFn = Callable[[list[str], str], np.ndarray]


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[dict]: ...


def load_train(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or os.getenv("KB_PATH") or DEFAULT_KB_PATH)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/prepare_data.py` first.")
    return pd.read_csv(path, dtype={"custom_id": str})


def ticket_text(df: pd.DataFrame) -> list[str]:
    return (df["summary"].fillna("") + " " + df["body"].fillna("")).tolist()


class _BaseKnowledgeBase:
    def __init__(self, df: pd.DataFrame, body_chars: int = 400):
        missing = {"body", *RESULT_COLUMNS} - set(df.columns)
        if missing:
            raise ValueError(f"Knowledge base is missing columns: {sorted(missing)}")
        self.df = df.reset_index(drop=True)
        self.body_chars = body_chars

    def __len__(self) -> int:
        return len(self.df)

    def _scores(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not query or not query.strip() or k <= 0:
            return []
        scores = self._scores(query)
        k = min(k, len(scores))
        top = np.argsort(-scores, kind="stable")[:k]
        results = []
        for idx in top:
            row = self.df.iloc[idx]
            item = {col: row[col] for col in RESULT_COLUMNS}
            body = str(row["body"])
            item["body"] = body if len(body) <= self.body_chars else body[: self.body_chars] + "..."
            item["score"] = round(float(scores[idx]), 4)
            results.append(item)
        return results


class TfidfKnowledgeBase(_BaseKnowledgeBase):
    """TF-IDF retriever over ticket summary + body."""

    name = "tfidf"

    def __init__(self, df: pd.DataFrame, body_chars: int = 400):
        super().__init__(df, body_chars)
        self.vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(ticket_text(self.df))

    @classmethod
    def from_csv(cls, path: str | Path | None = None) -> "TfidfKnowledgeBase":
        return cls(load_train(path))

    def _scores(self, query: str) -> np.ndarray:
        return linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()


class GeminiEmbedder:
    """Gemini embeddings with a per-text disk cache (each text is embedded once)."""

    def __init__(self, model: str | None = None, cache_dir: Path | None = None, batch_size: int = 100):
        self.model = model or os.getenv("EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.cache_path = Path(cache_dir or DEFAULT_CACHE_DIR) / f"{self.model}.npz"
        self.batch_size = batch_size
        self._cache: dict[str, np.ndarray] = {}
        if self.cache_path.exists():
            with np.load(self.cache_path) as data:
                self._cache = {k: data[k] for k in data.files}
        self._client = None

    def _key(self, text: str, task: str) -> str:
        return hashlib.sha1(f"{task}\x00{text}".encode("utf-8")).hexdigest()

    def _call_api(self, texts: list[str], task: str) -> list[np.ndarray]:
        from google import genai
        from google.genai import types

        if self._client is None:
            self._client = genai.Client()
        # One Content per text: multimodal embedding models may otherwise merge a
        # plain list of strings into a single input and return one vector.
        contents = [types.Content(role="user", parts=[types.Part(text=t)]) for t in texts]
        resp = self._client.models.embed_content(
            model=self.model, contents=contents, config=types.EmbedContentConfig(task_type=task)
        )
        if len(resp.embeddings) != len(texts):
            raise RuntimeError(
                f"{self.model} returned {len(resp.embeddings)} embeddings for {len(texts)} texts"
            )
        return [np.asarray(e.values, dtype=np.float32) for e in resp.embeddings]

    def __call__(self, texts: list[str], task: str) -> np.ndarray:
        keys = [self._key(t, task) for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        for start in range(0, len(todo), self.batch_size):
            idx = todo[start : start + self.batch_size]
            for i, vec in zip(idx, self._call_api([texts[i] for i in idx], task)):
                self._cache[keys[i]] = vec
        if todo:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache_path, **self._cache)
        return np.stack([self._cache[k] for k in keys])


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.where(norms == 0, 1, norms)).astype(np.float32)


class EmbeddingKnowledgeBase(_BaseKnowledgeBase):
    """Dense retriever: cosine similarity over normalized embeddings.

    Uses an exact FAISS inner-product index when faiss imports; otherwise NumPy,
    which computes the same exact scores (fast enough at this corpus size).
    """

    name = "embedding"

    def __init__(self, df: pd.DataFrame, embed: EmbedFn | None = None, body_chars: int = 400):
        super().__init__(df, body_chars)
        self.embed = embed or GeminiEmbedder()
        self.matrix = _normalize(self.embed(ticket_text(self.df), "RETRIEVAL_DOCUMENT"))
        self._index = None
        try:
            import faiss  # optional

            self._index = faiss.IndexFlatIP(self.matrix.shape[1])
            self._index.add(self.matrix)
        except Exception:  # noqa: BLE001 - ImportError or a blocked DLL
            self._index = None

    @classmethod
    def from_csv(cls, path: str | Path | None = None, embed: EmbedFn | None = None) -> "EmbeddingKnowledgeBase":
        return cls(load_train(path), embed=embed)

    def prime_queries(self, queries: list[str]) -> None:
        """Embed many queries in batches up front (fills the cache)."""
        self.embed(queries, "RETRIEVAL_QUERY")

    def _scores(self, query: str) -> np.ndarray:
        q = _normalize(self.embed([query], "RETRIEVAL_QUERY"))
        if self._index is not None:
            scores, ids = self._index.search(q, len(self.df))
            out = np.empty(len(self.df), dtype=np.float32)
            out[ids[0]] = scores[0]
            return out
        return self.matrix @ q[0]


def build_retriever(name: str | None = None, df: pd.DataFrame | None = None) -> Retriever:
    name = (name or os.getenv("RETRIEVER", "tfidf")).lower()
    df = load_train() if df is None else df
    if name == "tfidf":
        return TfidfKnowledgeBase(df)
    if name == "embedding":
        return EmbeddingKnowledgeBase(df)
    raise ValueError(f"Unknown retriever {name!r}; use 'tfidf' or 'embedding'")
