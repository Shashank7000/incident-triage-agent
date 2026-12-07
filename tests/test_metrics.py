import json

import pytest

from evaluation.metrics import (FIELDS, INVALID, build_prompt, compute_metrics, knn_vote,
                                parse_triage_output)
from incident_triage.schemas import LABELS, TriageResult

GOOD = {"type": "Incident", "category": "Network", "queue": "L2 Network",
        "priority": "medium", "impact": "User", "reasoning": "VPN drops for one user."}


# ---- parsing -------------------------------------------------------------

@pytest.mark.parametrize("raw", [
    GOOD,
    json.dumps(GOOD),
    f"```json\n{json.dumps(GOOD)}\n```",
    f"Here is the result: {json.dumps(GOOD)} Hope this helps.",
    TriageResult(**GOOD),
])
def test_parse_accepts_common_shapes(raw):
    assert parse_triage_output(raw) == TriageResult(**GOOD)


@pytest.mark.parametrize("raw", [
    None, "", "no json here", "{not valid json}",
    {**GOOD, "priority": "urgent"},          # label outside the allowed set
    {**GOOD, "queue": "l2 network"},         # wrong case
    {k: v for k, v in GOOD.items() if k != "impact"},  # missing field
])
def test_parse_rejects_bad_output(raw):
    assert parse_triage_output(raw) is None


# ---- prompt building ------------------------------------------------------

def test_prompt_without_examples_has_no_retrieval_section():
    assert "Similar past tickets" not in build_prompt("VPN down")


def test_prompt_with_examples_lists_labels(kb):
    prompt = build_prompt("VPN down", kb.search("vpn", k=2))
    assert "Similar past tickets:" in prompt
    assert "queue=L2 Network" in prompt and "similarity=" in prompt


# ---- kNN baseline ---------------------------------------------------------

def test_knn_vote_is_similarity_weighted():
    ex = [{**GOOD, "score": 0.9},
          {**GOOD, "priority": "low", "score": 0.2},
          {**GOOD, "priority": "low", "score": 0.2}]
    assert knn_vote(ex)["priority"] == "medium"  # 0.9 beats 0.4


def test_knn_vote_with_no_examples_is_invalid():
    assert knn_vote([]) == {f: INVALID for f in FIELDS}


# ---- metrics --------------------------------------------------------------

def test_perfect_predictions():
    y = [GOOD, {**GOOD, "priority": "high"}]
    m = compute_metrics(y, y)
    assert m["exact_match"] == 1.0 and m["mean_accuracy"] == 1.0
    assert all(v["macro_f1"] == 1.0 for v in m["fields"].values())


def test_invalid_predictions_count_as_wrong():
    m = compute_metrics([GOOD, GOOD], [GOOD, None])
    assert m["invalid"] == 1 and m["n"] == 2
    assert m["fields"]["priority"]["accuracy"] == 0.5
    assert m["exact_match"] == 0.5


def test_macro_f1_ignores_labels_absent_from_truth_and_predictions():
    # Only 'medium' appears anywhere, so macro-F1 must be 1.0, not 1/4.
    m = compute_metrics([GOOD], [GOOD])
    assert m["fields"]["priority"]["macro_f1"] == 1.0


def test_macro_f1_penalises_wrong_class():
    y_true = [GOOD, {**GOOD, "priority": "high"}]
    y_pred = [GOOD, GOOD]  # misses 'high'
    m = compute_metrics(y_true, y_pred)
    assert m["fields"]["priority"]["accuracy"] == 0.5
    assert m["fields"]["priority"]["macro_f1"] == pytest.approx((2 / 3 + 0) / 2, abs=1e-4)


def test_per_class_report_covers_full_label_set():
    m = compute_metrics([GOOD], [GOOD])
    assert set(LABELS["priority"]) <= set(m["fields"]["priority"]["per_class"])


def test_mcnemar_counts_discordant_pairs_only():
    from evaluation.metrics import mcnemar
    r = mcnemar([True, True, False, True], [True, False, True, True])
    assert (r["only_a"], r["only_b"]) == (1, 1) and r["p_value"] == 1.0


def test_mcnemar_detects_clear_difference():
    from evaluation.metrics import mcnemar
    r = mcnemar([False] * 20, [True] * 20)
    assert r["only_b"] == 20 and r["p_value"] < 0.001


def test_paired_comparison_has_every_field_and_exact_match():
    from evaluation.metrics import paired_comparison
    out = paired_comparison([GOOD], [GOOD], [None])
    assert set(out) == {*FIELDS, "exact_match"}
    assert out["exact_match"]["only_a"] == 1


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics([GOOD], [])
