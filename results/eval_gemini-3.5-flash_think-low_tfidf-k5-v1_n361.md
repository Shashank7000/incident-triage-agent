# Triage evaluation: gemini-3.5-flash

- Thinking level: low
- Held-out tickets evaluated: **361** (test split, seed 42)
- Retrieval: tfidf, top_k=5 over 1444 training tickets; RAG prompt v1
- Generated: 2026-12-07T14:54:43+00:00

## Accuracy / macro-F1 per field

| Method | type | category | queue | priority | impact | Exact match (all 5) | Mean macro-F1 |
|---|---|---|---|---|---|---|---|
| majority | 0.634 / 0.259 | 0.177 / 0.030 | 0.186 / 0.031 | 0.493 / 0.165 | 0.537 / 0.233 | 0.000 | 0.144 |
| knn_tfidf | 0.798 / 0.639 | 0.751 / 0.759 | 0.554 / 0.517 | 0.540 / 0.448 | 0.640 / 0.565 | 0.177 | 0.585 |
| llm_no_rag | 0.911 / 0.863 | 0.831 / 0.808 | 0.695 / 0.656 | 0.693 / 0.565 | 0.870 / 0.766 | 0.344 | 0.732 |
| llm_rag | 0.917 / 0.858 | 0.856 / 0.844 | 0.709 / 0.678 | 0.662 / 0.503 | 0.892 / 0.852 | 0.355 | 0.747 |

Cells are accuracy / macro-F1. Invalid or failed outputs count as wrong.

## LLM cost and reliability

| Method | Invalid outputs | Mean latency (s) | Mean prompt tokens | Mean output tokens |
|---|---|---|---|---|
| llm_no_rag | 0 | 2.94 | 707 | 86 |
| llm_rag | 0 | 3.4 | 967 | 88 |

## Does retrieval help? Paired McNemar test (llm_rag vs llm_no_rag)

Same tickets, two methods. Only the tickets where exactly one method is right count.

| Field | Only no-RAG right | Only RAG right | p-value |
|---|---|---|---|
| type | 8 | 10 | 0.815 |
| category | 4 | 13 | 0.049 |
| queue | 18 | 23 | 0.533 |
| priority | 25 | 14 | 0.108 |
| impact | 7 | 15 | 0.134 |
| exact_match | 28 | 32 | 0.699 |

p < 0.05 means the difference is unlikely to be chance.

## Priority F1 per class

| Method | low | medium | high | critical |
|---|---|---|---|---|
| majority | 0.000 | 0.660 | 0.000 | 0.000 |
| knn_tfidf | 0.295 | 0.621 | 0.511 | 0.364 |
| llm_no_rag | 0.553 | 0.713 | 0.727 | 0.267 |
| llm_rag | 0.377 | 0.697 | 0.715 | 0.222 |
