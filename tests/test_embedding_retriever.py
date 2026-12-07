from pathlib import Path

import numpy as np
import pytest

from evaluation.compare import parse_name
from evaluation.evaluate_triage import prediction_path
from evaluation.metrics import build_prompt
from incident_triage.knowledge_base import (EmbeddingKnowledgeBase, GeminiEmbedder,
                                            build_retriever)

VOCAB = ["vpn", "password", "database", "sign-in", "printer"]


def fake_embed(texts, task):
    """Bag-of-keywords vectors: deterministic, no API."""
    return np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=np.float32)


def test_embedding_search_ranks_semantic_match_first(tickets_df):
    kb = EmbeddingKnowledgeBase(tickets_df, embed=fake_embed)
    hits = kb.search("database is slow", k=2)
    assert hits[0]["custom_id"] == "a3"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-4)  # cosine of identical direction
    assert hits[0]["score"] >= hits[1]["score"]


def test_embedding_uses_document_and_query_task_types(tickets_df):
    seen = []

    def spy(texts, task):
        seen.append(task)
        return fake_embed(texts, task)

    kb = EmbeddingKnowledgeBase(tickets_df, embed=spy)
    kb.search("vpn", k=1)
    assert seen == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


def test_zero_vector_query_does_not_crash(tickets_df):
    kb = EmbeddingKnowledgeBase(tickets_df, embed=fake_embed)
    assert len(kb.search("completely unrelated words", k=3)) == 3


def test_embedder_caches_to_disk_and_skips_known_texts(tmp_path, monkeypatch):
    calls = []

    def fake_api(self, texts, task):
        calls.append(list(texts))
        return [np.ones(3, dtype=np.float32) * len(t) for t in texts]

    monkeypatch.setattr(GeminiEmbedder, "_call_api", fake_api)
    emb = GeminiEmbedder(model="fake-model", cache_dir=tmp_path)
    emb(["a", "bb"], "RETRIEVAL_DOCUMENT")
    emb(["bb", "ccc"], "RETRIEVAL_DOCUMENT")      # only 'ccc' is new
    emb(["a"], "RETRIEVAL_QUERY")                 # same text, other task: new key
    assert calls == [["a", "bb"], ["ccc"], ["a"]]

    reloaded = GeminiEmbedder(model="fake-model", cache_dir=tmp_path)
    out = reloaded(["ccc"], "RETRIEVAL_DOCUMENT")
    assert len(calls) == 3 and out[0][0] == 3.0   # served from disk


def test_build_retriever_rejects_unknown_name(tickets_df):
    with pytest.raises(ValueError):
        build_retriever("bm25", tickets_df)


def test_rag_prompt_variants():
    ex = [{"summary": "s", "type": "Incident", "category": "Network", "queue": "L2 Network",
           "priority": "low", "impact": "User", "score": 0.5}]
    assert "Similar past tickets:" in build_prompt("t", ex, "v1")
    v2 = build_prompt("t", ex, "v2")
    assert "not from these" in v2 and "queue=L2 Network" in v2
    assert build_prompt("t", None, "v2") == build_prompt("t", None, "v1")  # no-RAG unaffected


def test_prediction_paths_round_trip_through_compare():
    rag = prediction_path("gemini-3.5-flash", "low", "llm_rag", "embedding", 5, "v2")
    no_rag = prediction_path("gemini-3.5-flash", "low", "llm_no_rag", "embedding", 5, "v2")
    assert parse_name(rag) == ("gemini-3.5-flash (think-low)", "llm_rag[embedding-k5-v2]")
    assert parse_name(no_rag) == ("gemini-3.5-flash (think-low)", "llm_no_rag")
    assert isinstance(rag, Path) and rag.suffix == ".jsonl"
