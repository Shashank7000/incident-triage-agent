import pytest

from incident_triage import tools


@pytest.fixture(autouse=True)
def fake_kb(monkeypatch, kb):
    monkeypatch.setattr(tools, "get_knowledge_base", lambda: kb)


def test_search_returns_success_and_results():
    out = tools.search_similar_incidents("suspicious sign-in from unknown location", top_k=2)
    assert out["status"] == "success"
    assert len(out["results"]) == 2
    assert out["results"][0]["queue"] == "Security / SOC"


@pytest.mark.parametrize("top_k,expected", [(0, 1), (-3, 1), (99, 4)])
def test_top_k_is_clamped(top_k, expected):
    # 99 is clamped to MAX_TOP_K (10), then capped by the 4-ticket corpus
    assert len(tools.search_similar_incidents("account", top_k=top_k)["results"]) == expected


def test_empty_text_is_an_error_not_an_exception():
    out = tools.search_similar_incidents("  ")
    assert out["status"] == "error" and out["results"] == []


def test_missing_knowledge_base_is_reported(monkeypatch):
    def boom():
        raise FileNotFoundError("train.csv not found. Run prepare_data")
    monkeypatch.setattr(tools, "get_knowledge_base", boom)
    out = tools.search_similar_incidents("vpn")
    assert out["status"] == "error" and "prepare_data" in out["message"]
