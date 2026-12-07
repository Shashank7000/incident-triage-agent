# Triage evaluation: gemini-3.5-flash

- Thinking level: low
- Held-out tickets evaluated: **361** (test split, seed 42)
- Retrieval: embedding, top_k=5 over 1444 training tickets; RAG prompt v1
- Generated: 2026-12-07T14:38:21+00:00

## Accuracy / macro-F1 per field

| Method | type | category | queue | priority | impact | Exact match (all 5) | Mean macro-F1 |
|---|---|---|---|---|---|---|---|
| majority | 0.634 / 0.259 | 0.177 / 0.030 | 0.186 / 0.031 | 0.493 / 0.165 | 0.537 / 0.233 | 0.000 | 0.144 |
| knn_embedding | 0.850 / 0.724 | 0.820 / 0.818 | 0.651 / 0.593 | 0.596 / 0.463 | 0.723 / 0.664 | 0.233 | 0.652 |
| llm_rag | 0.917 / 0.865 | 0.853 / 0.831 | 0.695 / 0.660 | 0.670 / 0.559 | 0.881 / 0.812 | 0.349 | 0.746 |

Cells are accuracy / macro-F1. Invalid or failed outputs count as wrong.

## LLM cost and reliability

| Method | Invalid outputs | Mean latency (s) | Mean prompt tokens | Mean output tokens |
|---|---|---|---|---|
| llm_rag | 0 | 2.54 | 967 | 89 |

## Priority F1 per class

| Method | low | medium | high | critical |
|---|---|---|---|---|
| majority | 0.000 | 0.660 | 0.000 | 0.000 |
| knn_embedding | 0.293 | 0.660 | 0.627 | 0.273 |
| llm_rag | 0.500 | 0.688 | 0.715 | 0.333 |
