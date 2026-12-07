"""Pure helpers for evaluation: prompt building, output parsing, metrics.

No API calls here, so everything is unit-testable.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from pydantic import ValidationError
from sklearn.metrics import accuracy_score, classification_report, f1_score

from incident_triage.schemas import LABELS, TriageResult

FIELDS = list(LABELS)  # type, category, queue, priority, impact
INVALID = "__invalid__"


def format_examples(results: list[dict]) -> str:
    """Render retrieved tickets as compact evidence lines for the prompt."""
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(
            f"{i}. {r['summary']} | type={r['type']} | category={r['category']} | "
            f"queue={r['queue']} | priority={r['priority']} | impact={r['impact']} | "
            f"similarity={r['score']:.2f}"
        )
    return "\n".join(lines)


RAG_HEADERS = {
    # v1: plain evidence list (original ablation)
    "v1": "Similar past tickets:",
    # v2: the v1 run showed retrieval dragged 'low' tickets up to the neighbours'
    # priority, so ask the model to use neighbours for routing, not urgency.
    "v2": (
        "Similar past tickets (useful for type, category and queue; judge priority "
        "and impact from the new ticket's own urgency and reach, not from these):"
    ),
}


def build_prompt(ticket_text: str, examples: list[dict] | None = None, variant: str = "v1") -> str:
    prompt = f"New ticket:\n{ticket_text.strip()}"
    if examples:
        prompt += f"\n\n{RAG_HEADERS[variant]}\n" + format_examples(examples)
    return prompt


def parse_triage_output(raw) -> TriageResult | None:
    """Parse a TriageResult from a dict, a JSON string, or JSON inside text/fences."""
    if raw is None:
        return None
    if isinstance(raw, TriageResult):
        return raw
    try:
        if isinstance(raw, dict):
            return TriageResult.model_validate(raw)
        text = str(raw).strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1)
        elif not text.startswith("{"):
            start, end = text.find("{"), text.rfind("}")
            if start == -1 or end <= start:
                return None
            text = text[start : end + 1]
        return TriageResult.model_validate(json.loads(text))
    except (ValidationError, json.JSONDecodeError, TypeError, ValueError):
        return None


def knn_vote(examples: list[dict]) -> dict:
    """Similarity-weighted majority vote over retrieved tickets' labels."""
    pred = {}
    for field in FIELDS:
        votes: Counter = Counter()
        for r in examples:
            votes[r[field]] += float(r.get("score", 0.0)) + 1e-6
        pred[field] = votes.most_common(1)[0][0] if votes else INVALID
    return pred


def mcnemar(correct_a: list[bool], correct_b: list[bool]) -> dict:
    """Exact McNemar test for two methods scored on the same items.

    b = items only A got right, c = items only B got right. Under H0 (equal
    accuracy) the discordant items split 50/50, so p is a two-sided binomial test.
    """
    from scipy.stats import binomtest

    if len(correct_a) != len(correct_b):
        raise ValueError("inputs must be the same length")
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"only_a": b, "only_b": c, "p_value": round(float(p), 4)}


def paired_comparison(y_true: list[dict], pred_a: list[dict | None], pred_b: list[dict | None]) -> dict:
    """McNemar per field and for exact match (all five fields)."""
    def hit(p, y, fields):
        return bool(p) and all(p.get(f) == y[f] for f in fields)

    out = {}
    for name, fields in [*((f, [f]) for f in FIELDS), ("exact_match", FIELDS)]:
        out[name] = mcnemar([hit(p, y, fields) for p, y in zip(pred_a, y_true)],
                            [hit(p, y, fields) for p, y in zip(pred_b, y_true)])
    return out


def compute_metrics(y_true: list[dict], y_pred: list[dict | None]) -> dict:
    """Per-field accuracy / macro-F1 plus exact match over all five fields.

    Missing or invalid predictions count as wrong (they are never dropped).
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be the same length")
    preds = [p if p else {f: INVALID for f in FIELDS} for p in y_pred]
    out: dict = {"n": len(y_true), "invalid": sum(1 for p in y_pred if not p), "fields": {}}
    for field in FIELDS:
        t = [y[field] for y in y_true]
        p = [x.get(field, INVALID) for x in preds]
        # Macro-F1 over labels that occur in truth or predictions (sklearn's
        # default), never over the INVALID placeholder; invalid outputs still
        # hurt recall. Labels absent from both would add a meaningless 0.
        seen = set(t) | set(p)
        present = [lab for lab in LABELS[field] if lab in seen]
        out["fields"][field] = {
            "accuracy": round(accuracy_score(t, p), 4),
            "macro_f1": round(f1_score(t, p, labels=present, average="macro", zero_division=0), 4),
            "per_class": classification_report(
                t, p, labels=list(LABELS[field]), output_dict=True, zero_division=0
            ),
        }
    exact = [all(x.get(f) == y[f] for f in FIELDS) for y, x in zip(y_true, preds)]
    out["exact_match"] = round(sum(exact) / len(exact), 4) if exact else 0.0
    out["mean_accuracy"] = round(
        sum(v["accuracy"] for v in out["fields"].values()) / len(FIELDS), 4
    )
    out["mean_macro_f1"] = round(
        sum(v["macro_f1"] for v in out["fields"].values()) / len(FIELDS), 4
    )
    return out
