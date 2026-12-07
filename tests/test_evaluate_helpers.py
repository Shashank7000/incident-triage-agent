import json

from evaluation.evaluate_triage import is_network_error, load_cache, retry_delay_seconds


class RemoteProtocolError(Exception):
    """Stand-in with the same name as httpx's exception."""


def test_network_error_detected_through_wrapping():
    try:
        try:
            raise RemoteProtocolError("Server disconnected without sending a response.")
        except RemoteProtocolError as inner:
            raise RuntimeError("Dynamic node triage_agent failed") from inner
    except RuntimeError as outer:
        assert is_network_error(outer)


def test_ordinary_error_is_not_network():
    assert not is_network_error(ValueError("bad"))


def test_retry_delay_uses_server_hint_or_backoff():
    assert retry_delay_seconds("... 'retryDelay': '30s' ...", 0) == 31
    assert retry_delay_seconds("no hint", 0) == 5
    assert retry_delay_seconds("no hint", 10) == 120  # capped


def test_load_cache_skips_failed_calls_and_keeps_latest(tmp_path):
    path = tmp_path / "preds.jsonl"
    rows = [
        {"custom_id": "a", "pred": None, "error": "RemoteProtocolError: ..."},
        {"custom_id": "b", "pred": None},  # unparseable model answer: a real failure, kept
        {"custom_id": "a", "pred": {"priority": "low"}},  # retry succeeded
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cache = load_cache(path)
    assert cache["a"]["pred"] == {"priority": "low"}
    assert "b" in cache and cache["b"]["pred"] is None


def test_load_cache_drops_failure_without_retry(tmp_path):
    path = tmp_path / "preds.jsonl"
    path.write_text(json.dumps({"custom_id": "a", "pred": None, "error": "x"}), encoding="utf-8")
    assert load_cache(path) == {}
