# Evaluation comparison

Generated 2026-12-07T14:54:23+00:00. Cells are accuracy / macro-F1; invalid outputs count as wrong.

## Retrieval quality on all 361 test tickets (no LLM)

Share of the top-5 retrieved training tickets that carry the query ticket's true label:

| Retriever | type | category | queue | priority | impact |
|---|---|---|---|---|---|
| tfidf | 0.705 | 0.642 | 0.473 | 0.492 | 0.581 |
| embedding | 0.789 | 0.763 | 0.578 | 0.517 | 0.613 |

kNN vote over the top-5 (a no-LLM classifier):

| Method | type | category | queue | priority | impact | Exact match | Mean macro-F1 |
|---|---|---|---|---|---|---|---|
| knn_tfidf | 0.798 / 0.639 | 0.751 / 0.759 | 0.554 / 0.517 | 0.540 / 0.448 | 0.640 / 0.565 | 0.177 | 0.585 |
| knn_embedding | 0.850 / 0.724 | 0.820 / 0.818 | 0.651 / 0.593 | 0.596 / 0.463 | 0.723 / 0.664 | 0.233 | 0.652 |

## LLM triage: gemini-3.5-flash (think-low), 361 tickets scored by every configuration

| Method | type | category | queue | priority | impact | Exact match | Mean macro-F1 |
|---|---|---|---|---|---|---|---|
| llm_no_rag | 0.911 / 0.863 | 0.831 / 0.808 | 0.695 / 0.656 | 0.693 / 0.565 | 0.870 / 0.766 | 0.344 | 0.732 |
| llm_rag[embedding-k5-v1] | 0.917 / 0.865 | 0.853 / 0.831 | 0.695 / 0.660 | 0.670 / 0.559 | 0.881 / 0.812 | 0.349 | 0.746 |
| llm_rag[tfidf-k5-v1] | 0.917 / 0.858 | 0.856 / 0.844 | 0.709 / 0.678 | 0.662 / 0.503 | 0.892 / 0.852 | 0.355 | 0.747 |
| llm_rag[tfidf-k5-v2] | 0.911 / 0.849 | 0.853 / 0.836 | 0.693 / 0.671 | 0.632 / 0.490 | 0.867 / 0.764 | 0.324 | 0.722 |

Priority F1 per class:

| Method | low | medium | high | critical |
|---|---|---|---|---|
| llm_no_rag | 0.553 | 0.713 | 0.727 | 0.267 |
| llm_rag[embedding-k5-v1] | 0.500 | 0.688 | 0.715 | 0.333 |
| llm_rag[tfidf-k5-v1] | 0.377 | 0.697 | 0.715 | 0.222 |
| llm_rag[tfidf-k5-v2] | 0.390 | 0.645 | 0.705 | 0.222 |

Priority error direction (priority is ordinal):

| Method | Too urgent | Not urgent enough | Off by 2+ levels |
|---|---|---|---|
| llm_no_rag | 88 | 23 | 2 |
| llm_rag[embedding-k5-v1] | 96 | 23 | 2 |
| llm_rag[tfidf-k5-v1] | 99 | 23 | 3 |
| llm_rag[tfidf-k5-v2] | 105 | 28 | 1 |

Paired McNemar tests: cells show *(only reference right) / (only candidate right), p-value*. p < 0.05 marks a real difference.

| Candidate vs reference | type | category | queue | priority | impact | exact_match |
|---|---|---|---|---|---|---|
| llm_rag[embedding-k5-v1] vs llm_no_rag | 7/9, p=0.804 | 7/15, p=0.134 | 21/21, p=1.000 | 27/19, p=0.302 | 5/9, p=0.424 | 26/28, p=0.892 |
| llm_rag[tfidf-k5-v1] vs llm_no_rag | 8/10, p=0.815 | 4/13, p=0.049 * | 18/23, p=0.533 | 25/14, p=0.108 | 7/15, p=0.134 | 28/32, p=0.699 |
| llm_rag[tfidf-k5-v2] vs llm_no_rag | 7/7, p=1.000 | 5/13, p=0.096 | 23/22, p=1.000 | 34/12, p=0.002 * | 7/6, p=1.000 | 33/26, p=0.435 |
| llm_rag[embedding-k5-v1] vs llm_rag[tfidf-k5-v1] | 5/5, p=1.000 | 5/4, p=1.000 | 19/14, p=0.487 | 20/23, p=0.761 | 11/7, p=0.481 | 25/23, p=0.885 |
| llm_rag[tfidf-k5-v2] vs llm_rag[tfidf-k5-v1] | 7/5, p=0.774 | 5/4, p=1.000 | 12/6, p=0.238 | 23/12, p=0.089 | 12/3, p=0.035 * | 24/13, p=0.099 |

