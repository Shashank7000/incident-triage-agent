from pathlib import Path

import pandas as pd
import pytest

from incident_triage.schemas import LABELS, TriageResult

TRAIN = Path(__file__).resolve().parents[1] / "data" / "processed" / "train.csv"


def test_label_set_sizes_match_dataset_card():
    assert {k: len(v) for k, v in LABELS.items()} == {
        "type": 3, "category": 10, "queue": 10, "priority": 4, "impact": 3}


@pytest.mark.skipif(not TRAIN.exists(), reason="run scripts/prepare_data.py first")
def test_labels_match_prepared_data_exactly():
    df = pd.read_csv(TRAIN)
    for field, labels in LABELS.items():
        assert set(df[field].unique()) == set(labels), field


def test_schema_exposes_enums_for_structured_output():
    props = TriageResult.model_json_schema()["properties"]
    assert set(props["priority"]["enum"]) == set(LABELS["priority"])
