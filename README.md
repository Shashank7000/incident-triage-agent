# Incident Triage Agent

A multi-agent IT incident triage system built with Google's
[Agent Development Kit (ADK)](https://google.github.io/adk-docs/) and Gemini.
For each incoming ticket, the agents:

1. find similar past tickets (retrieval-augmented generation),
2. classify the ticket into **type, category, assignment queue, priority and
   impact** as structured output,
3. draft first-response fix steps, and
4. log the ticket in a mock ITSM system over the **Model Context Protocol (MCP)**.

![Agent flow in the ADK web UI: the coordinator calls the knowledge, triage and resolution agents, then creates the ticket over MCP](docs/demo-agent-flow.png)

![Final triage note with ticket number, labels, reasoning, draft fix steps and similar tickets](docs/demo-triage-note.png)

*A GlobalProtect VPN crash report going through the agents in the ADK web UI.
The left panel shows the agent graph. The event list shows each step in order,
and the last event is the note the coordinator writes, including the ticket
number from the MCP ticket system.*

The core of the project is the **evaluation**. Every design choice was measured
on 361 held-out tickets, against non-LLM baselines, with paired significance
tests.

## Key results

`gemini-3.5-flash`, thinking level `low`, the same 361 held-out tickets for
every row. Invalid outputs would count as wrong; there were none.

| Method | Type | Category | Queue | Priority | Impact | Exact match (all 5) | Mean macro-F1 |
|---|---|---|---|---|---|---|---|
| Most common label | 0.634 | 0.177 | 0.186 | 0.493 | 0.537 | 0.000 | 0.144 |
| k-NN vote, TF-IDF top-5 | 0.798 | 0.751 | 0.554 | 0.540 | 0.640 | 0.177 | 0.585 |
| k-NN vote, embedding top-5 | 0.850 | 0.820 | 0.651 | 0.596 | 0.723 | 0.233 | 0.652 |
| LLM, no retrieval | 0.911 | 0.831 | 0.695 | **0.693** | 0.870 | 0.344 | 0.732 |
| LLM + TF-IDF RAG | **0.917** | **0.856** | **0.709** | 0.662 | **0.892** | **0.355** | **0.747** |
| LLM + embedding RAG | **0.917** | 0.853 | 0.695 | 0.670 | 0.881 | 0.349 | 0.746 |
| LLM + TF-IDF RAG + "judge priority yourself" prompt | 0.911 | 0.853 | 0.693 | 0.632 | 0.867 | 0.324 | 0.722 |

Per-field cells are accuracy. Full tables with macro-F1, per-class F1 and the
significance tests are in [results/comparison.md](results/comparison.md).

**What the numbers show:**

- **The LLM clearly beats both baselines.** Exact match on all five labels is
  about twice the best k-NN baseline (0.34 vs 0.18), and impact accuracy rises
  from 0.64 to 0.87.
- **Retrieval adds little on top of the LLM.** Paired McNemar tests on the same
  tickets find one significant gain: category with TF-IDF RAG (p = 0.049).
  Exact match is a statistical tie (p = 0.70). On this dataset the model can
  label most tickets from the text alone.
- **Better retrieval is not better triage.** Gemini embeddings retrieve clearly
  better than TF-IDF: the share of top 5 neighbours with the correct category
  rises from 0.64 to 0.76, and with the correct queue from 0.47 to 0.58. Yet
  embedding RAG and TF-IDF RAG tie on every field (all p > 0.48).
- **Priority is the hard field, and the errors are systematic.** In every
  configuration the model rates tickets one level too urgent far more often
  than too low (88–105 vs 23–28 of 361 tickets). For example, 31 of 54 `low`
  tickets were labelled `medium`.
- **A prompt that tried to fix this made it worse** (a negative result, kept
  on purpose). Telling the model to judge priority from the ticket alone, not
  from the neighbours, lowered priority accuracy compared with no retrieval
  (p = 0.002). The bias comes from the model's calibration, not from copying
  the neighbours.

**Cost:** an evaluation call averages about 700 input and 90 output tokens, or
about 970 input tokens with five retrieved examples. Mean latency is about
3 s. Setting the thinking level to `low` cut output tokens per call from about
670 to about 90.

## Architecture

```mermaid
flowchart LR
    U([User / service desk]) --> C

    subgraph ADK["Google ADK agents"]
        C["incident_coordinator<br/>(root_agent)"]
        K["knowledge_agent"]
        T["triage_agent<br/>output_schema = TriageResult"]
        R["resolution_agent"]
    end

    C -- AgentTool --> K
    C -- AgentTool --> T
    C -- AgentTool --> R
    K -- function tool --> S[("search_similar_incidents<br/>TF-IDF or Gemini embeddings<br/>over 1,444 training tickets")]
    C -- "MCP (stdio)" --> M[["mock ticket system<br/>create / get / list / update<br/>SQLite"]]
```

| Component | File | Role |
|---|---|---|
| `incident_coordinator` | [incident_triage/agent.py](incident_triage/agent.py) | Root agent. Runs knowledge → triage → resolution → `create_ticket`, writes the triage note, and handles requests about existing tickets. |
| `knowledge_agent` | same | Calls the retrieval tool and summarises the five most similar past tickets. |
| `triage_agent` | same | No tools. Pydantic `output_schema` ([schemas.py](incident_triage/schemas.py)) restricts every field to the exact label sets, with written guidance for priority and impact. |
| `resolution_agent` | same | Drafts 3–6 fix steps, safest first, and marks risky ones "(needs approval)". |
| Retrieval | [knowledge_base.py](incident_triage/knowledge_base.py) | One `search(query, k)` interface over two retrievers: TF-IDF, or `gemini-embedding-2` with exact cosine search (uses FAISS when it can be imported) and an on-disk embedding cache. Selected with `RETRIEVER=tfidf\|embedding`. |
| Ticket system | [mcp_server/](mcp_server/) | MCP server (Python MCP SDK 2.x) over SQLite. Labels are validated against the schema; errors come back as data so the agent can correct itself, and updates report only fields that really changed. |

## Evaluation method

- **Data:** [`lvogel/itsm-tickets-synthesized`](https://huggingface.co/datasets/lvogel/itsm-tickets-synthesized),
  1,805 synthetic ITSM tickets.
  [scripts/prepare_data.py](scripts/prepare_data.py) makes a stratified 80/20
  split (seed 42; strata = category × priority, with rare combinations pooled).
  The 1,444 training tickets form the retrieval knowledge base. The 361 test
  tickets are used only for evaluation and are never indexed, so there is no
  leakage.
- **Methods:** two baselines without an LLM (most common label; similarity-weighted
  k-NN vote) and the `triage_agent` run through ADK's `InMemoryRunner`, with
  and without retrieved examples.
- **Metrics:** per-field accuracy and macro-F1, exact match on all five fields,
  per-class F1, and priority error direction (priority is ordinal).
- **Significance:** exact McNemar tests on paired predictions for each field.
  Most differences between LLM configurations turn out not to be significant,
  and the tables say so.
- **Reproducibility and cost control:** every prediction is cached per
  configuration in [results/predictions/](results/predictions/), so reruns and
  interrupted runs never pay twice. The evaluation retries on 429, 5xx and
  dropped connections, and stops cleanly when a daily quota is exhausted.

## Setup

Requires Python 3.10+ and a Gemini API key from
[Google AI Studio](https://aistudio.google.com/apikey). Google Cloud and
Vertex AI are not needed.

```bash
git clone https://github.com/Shashank7000/incident-triage-agent.git
cd incident-triage-agent
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your key in GOOGLE_API_KEY
python scripts/prepare_data.py  # downloads the dataset, writes data/processed/
```

Run the agents in the ADK web UI and open http://localhost:8000:

```bash
python -m google.adk.cli web incident_triage
```

Paste a ticket to get labels, draft fix steps and a ticket number. Follow-ups
such as "escalate INC000001 to high and note the CFO is affected" go through
the MCP tools.

### Reproduce the results

```bash
pytest                                      # 71 tests, no API calls

# LLM with and without TF-IDF retrieval (722 calls)
python -m evaluation.evaluate_triage --limit 361 --sleep 0
# Embedding retrieval, and the priority prompt variant (361 calls each)
python -m evaluation.evaluate_triage --limit 361 --sleep 0 --modes llm_rag --retriever embedding
python -m evaluation.evaluate_triage --limit 361 --sleep 0 --modes llm_rag --rag-prompt v2

python -m evaluation.compare                # writes results/comparison.md
```

The cached predictions are committed, so the evaluation commands reuse them
and make no LLM calls. To rerun from scratch, delete `results/predictions/`
first. `compare.py` makes no LLM calls either, but its retrieval section embeds
the corpus once (about 1,800 texts, then cached in `data/embeddings/`); use
`--retrievers tfidf` to skip that. The free tier's daily request limit was
20 requests per model when this was built, so a full run needs a
billing-enabled key. Check current pricing in AI Studio; at the token counts
above, a full run is small.

### Windows notes

Windows **Smart App Control** blocks some unsigned or brand-new binaries:

- **pandas 3.x DLLs** are blocked, which is why `requirements.txt` pins `pandas<3`.
- **`adk.exe`** (the console launcher pip creates) is blocked. Use
  `python -m google.adk.cli ...` instead of `adk ...`.
- **FAISS** is blocked. The embedding retriever automatically falls back to an
  exact NumPy cosine search, which gives the same scores at this corpus size.

If PowerShell refuses to run `Activate.ps1`, either run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or call
`.venv\Scripts\python.exe` directly.

## Project layout

```
incident_triage/   ADK agents, label schema, retrievers, function tool
mcp_server/        mock ticket system: SQLite store + MCP server
evaluation/        evaluate_triage.py (runs one configuration), compare.py, metrics.py
scripts/           prepare_data.py
results/           reports and cached per-ticket predictions
tests/             71 pytest tests (no API calls; includes a real MCP stdio round trip)
```

## Limitations

- **Synthetic data:** the tickets are LLM-generated, so they are cleaner and
  more uniform than real service-desk tickets. The absolute scores will not
  carry over directly to production data.
- **No ground-truth resolutions:** the dataset has no resolution or root-cause
  fields. The fix steps are drafts grounded in similar tickets' symptoms and
  general practice, not retrieved fixes, and they are not evaluated
  quantitatively.
- **One model, one run:** all results use `gemini-3.5-flash` at thinking level
  `low`, one sample per ticket. Small differences between configurations are
  within run-to-run noise; the McNemar tests make this explicit.
- **Few critical tickets:** with only 13 `critical` tickets in the test set,
  per-class figures for `critical` are noisy.
- **Dataset license:** the dataset page states no license and has no dataset
  card. Check with the dataset author before any reuse beyond research or a
  portfolio.

## Next steps

- **Calibrate priority** on a validation split carved from the training data
  (never the test set): revise the priority rubric or add an ordinal
  post-correction, then confirm once on the test set.
- **Evaluate the drafted fix steps** with an LLM judge plus a small set of
  human ratings.
- **Compare models** (for example a larger Gemini model, or different thinking
  levels) using the same cached evaluation harness.
- **Expose the triage agent over A2A** so other agents can call it as a service.

## License

The code is released under the [MIT License](LICENSE). The ticket dataset is
not covered by this license; see the dataset note under Limitations.

## Acknowledgements

Ticket data: `lvogel/itsm-tickets-synthesized` on Hugging Face. Built with
Google ADK, the Gemini API, the MCP Python SDK, scikit-learn and pandas.
