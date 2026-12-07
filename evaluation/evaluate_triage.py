"""Evaluate triage_agent on held-out tickets, with and without retrieval (RAG ablation).

Methods compared on the same tickets:
  majority     most frequent training label per field (no LLM)
  knn          similarity-weighted vote of the top-k retrieved tickets (no LLM)
  llm_no_rag   triage_agent sees only the ticket
  llm_rag      triage_agent sees the ticket plus top-k similar training tickets

Predictions are cached per configuration (model, thinking, retriever, top_k,
RAG prompt, mode) in results/predictions/*.jsonl, so an interrupted or
rate-limited run resumes where it stopped and nothing is paid for twice.
Cross-configuration tables: python -m evaluation.compare

Usage:
    python -m evaluation.evaluate_triage --limit 50 --sleep 4
    python -m evaluation.evaluate_triage --limit 361 --sleep 0 --modes llm_rag \\
        --retriever embedding --rag-prompt v2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (  # noqa: E402
    FIELDS, RAG_HEADERS, build_prompt, compute_metrics, knn_vote, paired_comparison,
    parse_triage_output,
)
from incident_triage.agent import MODEL, THINKING_LEVEL, build_triage_agent  # noqa: E402
from incident_triage.knowledge_base import build_retriever  # noqa: E402

DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
LLM_MODES = ("llm_no_rag", "llm_rag")
RETRYABLE = {429, 500, 503, 504}
MAX_WAIT_S = 300  # longer server-requested waits mean a daily quota is exhausted
APP = "triage_eval"


class QuotaExhausted(RuntimeError):
    pass


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")


def find_api_error(exc: BaseException):
    """Walk the exception chain (ADK wraps model errors) for a google.genai APIError."""
    from google.genai import errors

    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, errors.APIError):
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def is_network_error(exc: BaseException) -> bool:
    """Dropped connections / timeouts (httpx, aiohttp, OS) anywhere in the chain."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        name = type(exc).__name__
        if isinstance(exc, (ConnectionError, TimeoutError)) or name in {
            "RemoteProtocolError", "ConnectError", "ReadError", "ReadTimeout",
            "ConnectTimeout", "WriteError", "PoolTimeout", "ServerDisconnectedError",
        }:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def retry_delay_seconds(err, attempt: int) -> float:
    """Use the server's suggested retryDelay if present, else exponential backoff."""
    match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", str(err))
    if match:
        return float(match.group(1)) + 1
    return min(5 * 2**attempt, 120)


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    cache = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("error"):
                continue  # call failed (not a model answer): retry it on the next run
            cache[rec["custom_id"]] = rec  # later lines win, so a retry replaces a failure
    return cache


async def predict_one(runner, prompt: str) -> dict:
    """One triage call; returns parsed prediction plus raw text, latency and tokens."""
    from google.genai import types

    session = await runner.session_service.create_session(app_name=APP, user_id="eval")
    msg = types.Content(role="user", parts=[types.Part(text=prompt)])
    raw_text, prompt_tok, out_tok = "", 0, 0
    t0 = time.perf_counter()
    async for ev in runner.run_async(user_id="eval", session_id=session.id, new_message=msg):
        usage = getattr(ev, "usage_metadata", None)
        if usage:
            prompt_tok += usage.prompt_token_count or 0
            out_tok += (usage.candidates_token_count or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0
            )
        if ev.is_final_response() and ev.content and ev.content.parts:
            raw_text = "".join(p.text or "" for p in ev.content.parts)
    latency = time.perf_counter() - t0
    session = await runner.session_service.get_session(
        app_name=APP, user_id="eval", session_id=session.id
    )
    parsed = parse_triage_output(session.state.get("triage_result")) or parse_triage_output(raw_text)
    return {
        "pred": parsed.model_dump() if parsed else None,
        "raw": raw_text[:2000],
        "latency_s": round(latency, 2),
        "prompt_tokens": prompt_tok,
        "output_tokens": out_tok,
    }


async def predict_with_retry(runner, prompt: str, max_retries: int) -> dict:
    for attempt in range(max_retries + 1):
        try:
            return await predict_one(runner, prompt)
        except Exception as exc:  # noqa: BLE001 - classify below
            api_err = find_api_error(exc)
            code = getattr(api_err, "code", None)
            delay = retry_delay_seconds(api_err, attempt) if api_err else 0
            if code == 429 and delay > MAX_WAIT_S:
                # Daily quota: the server asks for hours of waiting. Stop and resume later.
                raise QuotaExhausted(f"server asked to wait {delay / 3600:.1f}h") from exc
            transient = code in RETRYABLE or (api_err is None and is_network_error(exc))
            if transient and attempt < max_retries:
                print(f"    {code}; retry {attempt + 1}/{max_retries} in {delay:.0f}s", flush=True)
                await asyncio.sleep(delay)
                continue
            if code == 429:
                raise QuotaExhausted(str(api_err)[:300]) from exc
            return {"pred": None, "error": f"{type(exc).__name__}: {str(api_err or exc)[:300]}"}
    raise AssertionError("unreachable")


def rag_tag(retriever: str, top_k: int, rag_prompt: str) -> str:
    return f"{retriever}-k{top_k}-{rag_prompt}"


def prediction_path(model, thinking, mode, retriever, top_k, rag_prompt) -> Path:
    """One cache file per configuration; retrieval settings only matter for llm_rag."""
    parts = [slug(model), f"think-{thinking}"]
    if mode == "llm_rag":
        parts.append(rag_tag(retriever, top_k, rag_prompt))
    return RESULTS / "predictions" / ("__".join(parts + [mode]) + ".jsonl")


async def run_llm_mode(mode, tickets, kb, args) -> dict[str, dict]:
    from google.adk.runners import InMemoryRunner

    model, thinking, top_k = args.model, args.thinking, args.top_k
    path = prediction_path(model, thinking, mode, args.retriever, top_k, args.rag_prompt)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(path)
    todo = tickets[~tickets["custom_id"].isin(cache)]
    print(f"[{mode}] {len(tickets) - len(todo)} cached, {len(todo)} to run -> {path.name}", flush=True)
    if todo.empty:
        return cache
    runner = InMemoryRunner(agent=build_triage_agent(model, thinking), app_name=APP)
    with path.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(todo.itertuples(index=False), 1):
            examples = kb.search(row.body, k=top_k) if mode == "llm_rag" else None
            prompt = build_prompt(row.body, examples, variant=args.rag_prompt)
            try:
                rec = await predict_with_retry(runner, prompt, args.max_retries)
            except QuotaExhausted as exc:
                print(f"[{mode}] quota exhausted, stopping (resume later): {exc}", flush=True)
                break
            rec = {"custom_id": row.custom_id, "mode": mode, "model": model, "thinking": thinking, **rec}
            if mode == "llm_rag":
                rec["retrieval"] = rag_tag(args.retriever, top_k, args.rag_prompt)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            cache[row.custom_id] = rec
            status = "ok" if rec.get("pred") else f"FAIL {rec.get('error', 'unparseable')}"
            print(f"  [{mode}] {i}/{len(todo)} {row.custom_id} {status}", flush=True)
            if args.sleep and i < len(todo):
                await asyncio.sleep(args.sleep)
    return cache


def summarize_cost(records: list[dict]) -> dict:
    ok = [r for r in records if "latency_s" in r]
    if not ok:
        return {}
    return {
        "mean_latency_s": round(sum(r["latency_s"] for r in ok) / len(ok), 2),
        "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in ok) / len(ok)),
        "mean_output_tokens": round(sum(r["output_tokens"] for r in ok) / len(ok)),
    }


def write_markdown(report: dict, path: Path) -> None:
    methods = report["methods"]
    lines = [
        f"# Triage evaluation: {report['model']}",
        "",
        f"- Thinking level: {report['thinking']}",
        f"- Held-out tickets evaluated: **{report['n']}** (test split, seed {report['seed']})",
        f"- Retrieval: {report['retriever']}, top_k={report['top_k']} over {report['kb_size']} "
        f"training tickets; RAG prompt {report['rag_prompt']}",
        f"- Generated: {report['generated_at']}",
        "",
        "## Accuracy / macro-F1 per field",
        "",
        "| Method | " + " | ".join(FIELDS) + " | Exact match (all 5) | Mean macro-F1 |",
        "|---|" + "---|" * (len(FIELDS) + 2),
    ]
    for name, m in methods.items():
        cells = [f"{m['fields'][f]['accuracy']:.3f} / {m['fields'][f]['macro_f1']:.3f}" for f in FIELDS]
        lines.append(
            f"| {name} | " + " | ".join(cells) + f" | {m['exact_match']:.3f} | {m['mean_macro_f1']:.3f} |"
        )
    lines += ["", "Cells are accuracy / macro-F1. Invalid or failed outputs count as wrong.", ""]
    llm = {k: v for k, v in methods.items() if k in LLM_MODES}
    if llm:
        lines += ["## LLM cost and reliability", "", "| Method | Invalid outputs | Mean latency (s) | Mean prompt tokens | Mean output tokens |", "|---|---|---|---|---|"]
        for name, m in llm.items():
            c = m.get("cost", {})
            lines.append(
                f"| {name} | {m['invalid']} | {c.get('mean_latency_s', '-')} | "
                f"{c.get('mean_prompt_tokens', '-')} | {c.get('mean_output_tokens', '-')} |"
            )
        lines.append("")
    paired = report.get("paired_rag_vs_no_rag")
    if paired:
        lines += [
            "## Does retrieval help? Paired McNemar test (llm_rag vs llm_no_rag)",
            "",
            "Same tickets, two methods. Only the tickets where exactly one method is right count.",
            "",
            "| Field | Only no-RAG right | Only RAG right | p-value |",
            "|---|---|---|---|",
        ]
        for name, r in paired.items():
            lines.append(f"| {name} | {r['only_a']} | {r['only_b']} | {r['p_value']:.3f} |")
        lines += ["", "p < 0.05 means the difference is unlikely to be chance.", ""]
    lines += ["## Priority F1 per class", "", "| Method | " + " | ".join(["low", "medium", "high", "critical"]) + " |", "|---|---|---|---|---|"]
    for name, m in methods.items():
        pc = m["fields"]["priority"]["per_class"]
        lines.append(f"| {name} | " + " | ".join(f"{pc[c]['f1-score']:.3f}" for c in ["low", "medium", "high", "critical"]) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=50, help="number of held-out tickets (max 361)")
    p.add_argument("--modes", nargs="+", default=list(LLM_MODES), choices=LLM_MODES)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--thinking", default=THINKING_LEVEL,
                   help="minimal | low | medium | high | default")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--retriever", default="tfidf", choices=["tfidf", "embedding"])
    p.add_argument("--rag-prompt", default="v1", choices=sorted(RAG_HEADERS))
    p.add_argument("--sleep", type=float, default=4.0, help="seconds between LLM calls")
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    train = pd.read_csv(DATA / "train.csv", dtype={"custom_id": str})
    test = pd.read_csv(DATA / "test.csv", dtype={"custom_id": str})
    # Fixed shuffled order: a larger --limit extends a smaller run (cache reuse).
    tickets = test.sample(frac=1.0, random_state=args.seed).head(args.limit).reset_index(drop=True)
    kb = build_retriever(args.retriever, train)
    if hasattr(kb, "prime_queries"):
        kb.prime_queries(tickets["body"].tolist())  # batch-embed all queries once
    args.thinking = args.thinking.lower()
    print(f"Model {args.model} (thinking={args.thinking}); {len(tickets)} tickets; modes {args.modes}; "
          f"retrieval {rag_tag(args.retriever, args.top_k, args.rag_prompt)}", flush=True)

    caches = {mode: asyncio.run(run_llm_mode(mode, tickets, kb, args)) for mode in args.modes}
    # Score only tickets every requested LLM mode finished, so methods are comparable.
    done = tickets[tickets["custom_id"].apply(lambda c: all(c in caches[m] for m in args.modes))]
    if done.empty:
        print("No completed tickets to score yet.")
        return
    y_true = done[FIELDS].to_dict("records")

    methods: dict[str, dict] = {}
    majority = {f: train[f].mode()[0] for f in FIELDS}
    methods["majority"] = compute_metrics(y_true, [majority] * len(done))
    methods[f"knn_{args.retriever}"] = compute_metrics(y_true, [knn_vote(kb.search(b, k=args.top_k)) for b in done["body"]])
    preds = {}
    for mode in args.modes:
        recs = [caches[mode][c] for c in done["custom_id"]]
        preds[mode] = [r.get("pred") for r in recs]
        methods[mode] = compute_metrics(y_true, preds[mode])
        methods[mode]["cost"] = summarize_cost(recs)
    paired = None
    if all(m in preds for m in LLM_MODES):
        paired = paired_comparison(y_true, preds["llm_no_rag"], preds["llm_rag"])

    report = {
        "model": args.model,
        "thinking": args.thinking,
        "n": len(done),
        "requested": len(tickets),
        "seed": args.seed,
        "top_k": args.top_k,
        "retriever": args.retriever,
        "rag_prompt": args.rag_prompt,
        "kb_size": len(kb),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "methods": methods,
        "paired_rag_vs_no_rag": paired,
    }
    RESULTS.mkdir(exist_ok=True)
    stem = (f"eval_{slug(args.model)}_think-{args.thinking}_"
            f"{rag_tag(args.retriever, args.top_k, args.rag_prompt)}_n{len(done)}")
    (RESULTS / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, RESULTS / f"{stem}.md")
    print((RESULTS / f"{stem}.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
