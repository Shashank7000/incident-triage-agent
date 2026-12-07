# Triage evaluation: gemini-3.5-flash

- Thinking level: low
- Held-out tickets evaluated: **361** (test split, seed 42)
- Retrieval: tfidf, top_k=5 over 1444 training tickets; RAG prompt v2
- Generated: 2026-12-07T14:53:13+00:00

## Accuracy / macro-F1 per field

| Method | type | category | queue | priority | impact | Exact match (all 5) | Mean macro-F1 |
|---|---|---|---|---|---|---|---|
| majority | 0.634 / 0.259 | 0.177 / 0.030 | 0.186 / 0.031 | 0.493 / 0.165 | 0.537 / 0.233 | 0.000 | 0.144 |
| knn_tfidf | 0.798 / 0.639 | 0.751 / 0.759 | 0.554 / 0.517 | 0.540 / 0.448 | 0.640 / 0.565 | 0.177 | 0.585 |
| llm_rag | 0.911 / 0.849 | 0.853 / 0.836 | 0.693 / 0.671 | 0.632 / 0.490 | 0.867 / 0.764 | 0.324 | 0.722 |

Cells are accuracy / macro-F1. Invalid or failed outputs count as wrong.

## LLM cost and reliability

| Method | Invalid outputs | Mean latency (s) | Mean prompt tokens | Mean output tokens |
|---|---|---|---|---|
| llm_rag | 0 | 2.41 | 994 | 88 |

## Priority F1 per class

| Method | low | medium | high | critical |
|---|---|---|---|---|
| majority | 0.000 | 0.660 | 0.000 | 0.000 |
| knn_tfidf | 0.295 | 0.621 | 0.511 | 0.364 |
| llm_rag | 0.390 | 0.645 | 0.705 | 0.222 |
