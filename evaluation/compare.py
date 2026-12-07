"""Compare every cached evaluation configuration on the same held-out tickets.

Reads results/predictions/*.jsonl (written by evaluate_triage.py; no LLM calls
here), plus a retrieval-only comparison of the retrievers (TF-IDF needs no API;
embeddings come from the on-disk cache, embedding anything missing).

Writes results/comparison.md and results/comparison.json.

Usage:
    python -m evaluation.compare [--retrievers tfidf embedding] [--top-k 5]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate_triage import load_cache  # noqa: E402
from evaluation.metrics import FIELDS, compute_metrics, knn_vote, paired_comparison  # noqa: E402
from incident_triage.knowledge_base import build_retriever  # noqa: E402

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
REFERENCE_RAG = "llm_rag[tfidf-k5-v1]"


def parse_name(path: Path) -> tuple[str, str]:
    """'<model>__think-<t>[__<tag>]__<mode>.jsonl' -> (group, method label)."""
    parts = path.stem.split("__")
    group = f"{parts[0]} ({parts[1]})"
    mode = parts[-1]
    label = f"{mode}[{parts[2]}]" if len(parts) == 4 else mode
    return group, label


def retrieval_quality(test: pd.DataFrame, train: pd.DataFrame, names: list[str], k: int) -> dict:
    """kNN-vote accuracy and neighbour label agreement@k for each retriever."""
    out = {}
    y_true = test[FIELDS].to_dict("records")
    for name in names:
        kb = build_retriever(name, train)
        if hasattr(kb, "prime_queries"):
            kb.prime_queries(test["body"].tolist())
        hits = [kb.search(b, k=k) for b in test["body"]]
        agree = {
            f: round(sum(sum(r[f] == y[f] for r in h) / len(h) for h, y in zip(hits, y_true)) / len(hits), 4)
            for f in FIELDS
        }
        knn = compute_metrics(y_true, [knn_vote(h) for h in hits])
        out[name] = {"agreement_at_k": agree, "knn": knn}
    return out


def fmt_row(name: str, m: dict) -> str:
    cells = [f"{m['fields'][f]['accuracy']:.3f} / {m['fields'][f]['macro_f1']:.3f}" for f in FIELDS]
    return f"| {name} | " + " | ".join(cells) + f" | {m['exact_match']:.3f} | {m['mean_macro_f1']:.3f} |"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrievers", nargs="+", default=["tfidf", "embedding"])
    p.add_argument("--top-k", type=int, default=5)
    args = p.parse_args()

    train = pd.read_csv(DATA / "train.csv", dtype={"custom_id": str})
    test = pd.read_csv(DATA / "test.csv", dtype={"custom_id": str})

    lines = ["# Evaluation comparison", "",
             f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}. "
             "Cells are accuracy / macro-F1; invalid outputs count as wrong.", ""]
    report: dict = {}

    # ---- Retrieval only (no LLM) -------------------------------------------
    rq = retrieval_quality(test, train, args.retrievers, args.top_k)
    report["retrieval"] = rq
    lines += [f"## Retrieval quality on all {len(test)} test tickets (no LLM)", "",
              f"Share of the top-{args.top_k} retrieved training tickets that carry the "
              "query ticket's true label:", "",
              "| Retriever | " + " | ".join(FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
    for name, r in rq.items():
        lines.append(f"| {name} | " + " | ".join(f"{r['agreement_at_k'][f]:.3f}" for f in FIELDS) + " |")
    lines += ["", f"kNN vote over the top-{args.top_k} (a no-LLM classifier):", "",
              "| Method | " + " | ".join(FIELDS) + " | Exact match | Mean macro-F1 |",
              "|---|" + "---|" * (len(FIELDS) + 2)]
    for name, r in rq.items():
        lines.append(fmt_row(f"knn_{name}", r["knn"]))
    lines.append("")

    # ---- LLM configurations ------------------------------------------------
    files = sorted((RESULTS / "predictions").glob("*.jsonl"))
    groups: dict[str, dict[str, dict]] = {}
    for f in files:
        group, label = parse_name(f)
        groups.setdefault(group, {})[label] = load_cache(f)

    report["llm"] = {}
    for group, configs in groups.items():
        common = set(test["custom_id"])
        for cache in configs.values():
            common &= set(cache)
        done = test[test["custom_id"].isin(common)]
        if done.empty:
            continue
        y_true = done[FIELDS].to_dict("records")
        ids = done["custom_id"].tolist()
        preds = {label: [cache[c].get("pred") for c in ids] for label, cache in sorted(configs.items())}
        metrics = {label: compute_metrics(y_true, pr) for label, pr in preds.items()}

        lines += [f"## LLM triage: {group}, {len(done)} tickets scored by every configuration", "",
                  "| Method | " + " | ".join(FIELDS) + " | Exact match | Mean macro-F1 |",
                  "|---|" + "---|" * (len(FIELDS) + 2)]
        for label, m in metrics.items():
            lines.append(fmt_row(label, m))
        lines += ["", "Priority F1 per class:", "", "| Method | low | medium | high | critical |",
                  "|---|---|---|---|---|"]
        for label, m in metrics.items():
            pc = m["fields"]["priority"]["per_class"]
            lines.append(f"| {label} | " + " | ".join(f"{pc[c]['f1-score']:.3f}"
                                                      for c in ["low", "medium", "high", "critical"]) + " |")
        lines.append("")

        # Priority is ordinal: count errors by direction, not just right/wrong.
        order = ["low", "medium", "high", "critical"]
        lines += ["Priority error direction (priority is ordinal):", "",
                  "| Method | Too urgent | Not urgent enough | Off by 2+ levels |", "|---|---|---|---|"]
        direction = {}
        for label, pr in preds.items():
            diffs = [order.index(p["priority"]) - order.index(y["priority"]) if p else None
                     for p, y in zip(pr, y_true)]
            d = {"over": sum(1 for x in diffs if x is not None and x > 0),
                 "under": sum(1 for x in diffs if x is not None and x < 0),
                 "off_by_2plus": sum(1 for x in diffs if x is not None and abs(x) >= 2)}
            direction[label] = d
            lines.append(f"| {label} | {d['over']} | {d['under']} | {d['off_by_2plus']} |")
        lines.append("")

        tests = {}
        for ref in ["llm_no_rag", REFERENCE_RAG]:
            if ref not in preds:
                continue
            for label in preds:
                if label == ref or (ref == REFERENCE_RAG and label == "llm_no_rag"):
                    continue
                tests[f"{label} vs {ref}"] = paired_comparison(y_true, preds[ref], preds[label])
        if tests:
            lines += ["Paired McNemar tests: cells show *(only reference right) / (only "
                      "candidate right), p-value*. p < 0.05 marks a real difference.", "",
                      "| Candidate vs reference | " + " | ".join([*FIELDS, "exact_match"]) + " |",
                      "|---|" + "---|" * (len(FIELDS) + 1)]
            for name, t in tests.items():
                cells = [f"{t[f]['only_a']}/{t[f]['only_b']}, p={t[f]['p_value']:.3f}"
                         + (" *" if t[f]["p_value"] < 0.05 else "") for f in [*FIELDS, "exact_match"]]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            lines.append("")
        report["llm"][group] = {"n": len(done), "metrics": metrics, "paired": tests,
                                "priority_error_direction": direction}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
