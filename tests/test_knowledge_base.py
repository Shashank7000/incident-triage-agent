import pandas as pd
import pytest

from incident_triage.knowledge_base import TfidfKnowledgeBase


def test_most_similar_ticket_ranks_first(kb):
    results = kb.search("my VPN tunnel drops when remote", k=2)
    assert results[0]["custom_id"] == "a1"
    assert results[0]["score"] >= results[1]["score"]


def test_result_fields(kb):
    r = kb.search("database replication lag", k=1)[0]
    assert set(r) >= {"custom_id", "summary", "body", "type", "category", "queue",
                      "priority", "impact", "score"}
    assert r["category"] == "Database"
    assert 0.0 < r["score"] <= 1.0


def test_k_larger_than_corpus_is_capped(kb):
    assert len(kb.search("account", k=50)) == len(kb) == 4


@pytest.mark.parametrize("query,k", [("", 3), ("   ", 3), ("vpn", 0)])
def test_empty_query_or_zero_k_returns_nothing(kb, query, k):
    assert kb.search(query, k=k) == []


def test_long_body_is_truncated(tickets_df):
    tickets_df.loc[0, "body"] = "vpn " * 500
    kb = TfidfKnowledgeBase(tickets_df, body_chars=50)
    body = kb.search("vpn", k=1)[0]["body"]
    assert body.endswith("...") and len(body) == 53


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="missing columns"):
        TfidfKnowledgeBase(pd.DataFrame({"body": ["x"]}))


def test_from_csv_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        TfidfKnowledgeBase.from_csv(tmp_path / "nope.csv")


def test_from_csv_keeps_ids_as_strings(tickets_df, tmp_path):
    tickets_df.loc[0, "custom_id"] = "000123"
    path = tmp_path / "train.csv"
    tickets_df.to_csv(path, index=False)
    kb = TfidfKnowledgeBase.from_csv(path)
    assert kb.search("vpn tunnel", k=1)[0]["custom_id"] == "000123"
