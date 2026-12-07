"""Download the ITSM ticket dataset and make a stratified 80/20 train/test split.

train.csv -> knowledge base for retrieval
test.csv  -> held out, used only for evaluation (never indexed)

Usage:
    python scripts/prepare_data.py [--test-size 0.2] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_ID = "lvogel/itsm-tickets-synthesized"
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed"
LABEL_COLUMNS = ["type", "category", "queue", "priority", "impact"]
MIN_STRATUM = 5


def make_strata(df: pd.DataFrame) -> pd.Series:
    """Stratify on category x priority, merging strata that are too small.

    Rare combinations are pooled per category ("<category>|rare"); any pool
    still below MIN_STRATUM goes into one global "rare" stratum. This keeps the
    rare 'critical' priority represented in both splits.
    """
    def too_small(s: pd.Series) -> pd.Series:
        return s.map(s.value_counts()) < MIN_STRATUM

    strata = df["category"] + "|" + df["priority"]
    strata = strata.where(~too_small(strata), df["category"] + "|rare")
    strata = strata.where(~too_small(strata), "rare")
    return strata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_dataset(DATASET_ID, split="train").to_pandas()
    df = df.dropna(subset=["body"] + LABEL_COLUMNS).drop_duplicates("custom_id")
    for col in ["body", "summary"]:
        df[col] = df[col].astype(str).str.strip()

    train, test = train_test_split(
        df, test_size=args.test_size, random_state=args.seed, stratify=make_strata(df)
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)

    info = {
        "dataset": DATASET_ID,
        "seed": args.seed,
        "test_size": args.test_size,
        "rows": {"total": len(df), "train": len(train), "test": len(test)},
        "label_counts": {
            split_name: {c: split[c].value_counts().to_dict() for c in LABEL_COLUMNS}
            for split_name, split in [("train", train), ("test", test)]
        },
    }
    (OUT_DIR / "split_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Wrote {len(train)} train / {len(test)} test rows to {OUT_DIR}")


if __name__ == "__main__":
    main()
