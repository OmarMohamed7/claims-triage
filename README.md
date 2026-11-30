# Claims Triage

A multi-step AI pipeline for triaging insurance claims: extracting structured
data from raw submissions, scoring fraud risk, checking policy coverage, and
routing each claim to an automated decision or a human reviewer. It is a fixed
LangGraph workflow with LLMs in two steps (Intake and Adjudication), not a
free-roaming agent, so every decision stays auditable.

## Architecture

```mermaid
flowchart TD
    Submission(["Claim submission"]) --> Intake["Intake Agent"]

    Intake -->|"required fields missing"| RequestInfo["Request Info
    (ask the claimant)"]
    Intake -->|"error or low confidence"| HumanEsc
    Intake --> FraudRisk["Fraud Risk Agent"]
    Intake --> PolicyRetrieval["Policy Retrieval Agent"]

    FraudRisk --> Join(("join"))
    PolicyRetrieval --> Join

    Join -->|"error"| HumanEsc
    Join --> Adjudication["Adjudication Agent
    (rules first, LLM fallback)"]

    Adjudication --> StatusCheck{"Escalated or
    pending review?"}
    StatusCheck -->|yes| HumanEsc["Human Escalation Agent"]
    StatusCheck -->|no| End(["END"])

    RequestInfo --> AwaitAnswer(["pause: wait for the claimant"])
    AwaitAnswer -->|"answer received"| Intake
    HumanEsc --> End
```

- Fraud Risk and Policy Retrieval run in parallel; both only need the
  extracted claim.
- If Intake leaves the claimant name, incident date or claimed amount missing,
  the graph writes one question per missing field to `clarification_questions`
  and pauses (LangGraph `interrupt`). `POST /claims` returns those questions
  with no decision. The claimant answers through
  `POST /claims/{submission_id}/answer`; the answer is appended to the claim
  text and the same claim loops back to Intake. After
  `max_clarification_rounds` (2) without the fields, the claim goes to a human.
- Paused claims are saved by a LangGraph checkpointer in the same Postgres
  database as the adjudicator queue (`REVIEWS_DATABASE_URL`), so they survive
  restarts and work across instances. With that variable empty it falls back to
  memory, and paused claims are lost on restart.
- If Intake fails or its confidence is below the minimum, the claim goes
  straight to Human Escalation, since fraud and policy results on unreliable
  fields would be meaningless.
- High fraud risk never skips ahead or auto-denies. It is an input to
  Adjudication, which escalates the claim.
- A failure in any step is recorded in `state.errors`, and the claim is
  escalated to the adjudicator queue with reason `processing_error` and the
  error in the reasoning. A system error never denies a customer's claim.
- Escalated claims are stored in the adjudicator queue (SQLite, or Postgres when
  `REVIEWS_DATABASE_URL` is set) where a reviewer accepts or refuses them.
- Each packet carries a `queue`: `fraud_review` when the reasons include
  high fraud risk, otherwise `adjudicator`.

- **Intake Agent** — parses a raw claim submission (form text, email body, PDF
  dump) into a structured `ExtractedClaim` using the LLM.
- **Fraud Risk Agent** — an XGBoost classifier (no LLM) that scores fraud risk
  from claim features and buckets it into `low` / `medium` / `high`.
- **Policy Retrieval Agent (RAG)** — hybrid Qdrant + BM25 search over policy
  clauses; coverage, deductible, and limits are parsed from the retrieved text
  with regex (no LLM).
- **Adjudication Agent** — applies deterministic rules first: auto-approve
  (low fraud, confident extraction and retrieval) or auto-escalate (high fraud,
  high-value claim, low confidence). Ambiguous cases fall back to the LLM.
- **Human Escalation Agent** — assembles an audit-ready packet for a human
  reviewer with the claim, policy result, fraud result, and decision.

A LangGraph `StateGraph` (`src/graph.py`) orchestrates the sequence above over
a shared `PipelineState`; each agent is an independent, individually testable
function.

All agents communicate through shared Pydantic schemas defined in
[`src/schemas.py`](src/schemas.py).

## Tech stack

- **Orchestration**: [LangGraph](https://github.com/langchain-ai/langgraph)
- **LLM**: Groq (default), Gemini or DeepSeek, behind a provider abstraction in
  `src/llm.py`.
  Users can also pick a listed model or bring their own key per request.
- **Embeddings**: `fastembed` (`sentence-transformers/all-MiniLM-L6-v2`), run
  in-process
- **API and UI**: FastAPI (`main.py`) and Streamlit (`frontend/`)
- **Adjudicator queue**: SQLite, or Postgres (Supabase) via `psycopg`
- **Policy retrieval**: Qdrant (embedded/local mode), BM25 (`rank-bm25`)
- **Fraud risk**: scikit-learn, XGBoost, pandas, numpy
- **Schemas / config**: Pydantic, `python-dotenv`
- **Package management**: [uv](https://docs.astral.sh/uv/)

## Project structure

```
src/
  agents/      # intake, fraud_risk, policy_retrieval, adjudication, human_escalation
  config.py    # Decision thresholds, model/provider config, paths
  graph.py     # LangGraph pipeline
  llm.py       # LLM provider abstraction
  embeddings.py  # In-process embeddings (fastembed)
  review_store.py  # Adjudicator queue (SQLite / Postgres)
  schemas.py   # Shared Pydantic data contracts
frontend/
  app.py       # Streamlit UI: submit claim, answer questions, adjudicator queue
  samples.py   # Sample claims for the UI dropdown
scripts/
  train_fraud_model.py   # Trains models/fraud_classifier.joblib
  build_policy_index.py  # Builds data/qdrant/ (Qdrant + BM25 + docstore)
  demo_scenarios.py      # Runs the pipeline over multiple scenarios
  eval_*.py              # Retrieval, RAGAS, extraction and clarification evals
  deploy_gcp.sh          # Cloud Run deploy for the API and UI
  dev.sh                 # Runs the API and UI locally
tests/
data/
  raw/claims.csv     # Sample claims dataset
  policy_docs/       # Policy documents indexed for retrieval
  eval/              # Labelled eval cases and last-run scores
main.py                # FastAPI app
```

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/), plus an API key for
the LLM provider you choose (Groq by default).

```bash
uv sync
cp .env.example .env
```

Then set `GROQ_API_KEY` (or the key for another provider) in `.env`.

Build the two local artifacts the pipeline needs, from the project root:

```bash
uv run python -m scripts.train_fraud_model
uv run python -m scripts.build_policy_index
```

Intake and Adjudication call the configured LLM. Fraud Risk and Policy Retrieval
run locally with no LLM. Embeddings are downloaded on first use.

### Configuration

Runtime config lives in `src/config.py` and is overridable via environment
variables (see `.env.example`):

| Variable                                                                                     | Purpose                                      |
| -------------------------------------------------------------------------------------------- | -------------------------------------------- |
| `LLM_PROVIDER` / `LLM_MODEL`                                                                 | LLM used by the Intake and Adjudication agents (`groq`, `gemini`, `deepseek`) |
| `GROQ_API_KEY` / `GEMINI_API_KEY` / `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` | Credentials and endpoints per provider |
| `LLM_CHOICES`                                                                                | Models users may pick in the UI, as `provider:model` |
| `REVIEWS_DATABASE_URL`                                                                       | Postgres URL for the adjudicator queue and saved claim state; SQLite and memory when empty |
| `CHECKPOINT_RETENTION_DAYS`                                                                  | Days to keep saved claim state before startup cleanup deletes it (default 2) |
| `EMBEDDING_MODEL`                                                                            | Embedding model for policy document retrieval |
| `QDRANT_PATH`, `QDRANT_COLLECTION_NAME`, `RAW_CLAIMS_DATASET` | Data paths                                   |
| `FRAUD_MODEL_PATH`                                                                           | Path to the trained fraud classifier         |

Decision boundaries (fraud auto-escalate threshold, auto-approve ceiling,
high-value claim cutoff, minimum extraction/retrieval confidence) are defined in
the `Thresholds` dataclass in `src/config.py`.

## Running

Both the API (`:8000`) and the Streamlit UI (`:8501`) with one command:

```bash
docker compose up --build
```

or without Docker:

```bash
uv sync --group frontend
./scripts/dev.sh
```

Open http://localhost:8501 for the UI and http://localhost:8000/docs for the
API. Use `API_PORT` / `UI_PORT` to change the published ports.

### API

| Endpoint | Purpose |
| --- | --- |
| `GET /health`, `GET /models` | Health check and the models users may pick |
| `POST /claims` | Run the pipeline. Returns `clarification_questions` instead of a decision when required fields are missing |
| `POST /claims/{submission_id}/answer` | Answer those questions and resume the same claim (409 if nothing is pending) |
| `GET /reviews`, `GET /reviews/history` | Pending and past adjudicator queue items |
| `POST /reviews/{submission_id}/decision` | Accept or refuse an escalated claim |

### Deploying

`scripts/deploy_gcp.sh [api|ui|all]` configures the Cloud Run services. The script
only updates the API's env vars and secrets, not its code, and uploads the UI from
the local folder.

## Evaluation

```bash
uv sync --group dev
uv run python -m scripts.eval_retrieval
uv run python -m scripts.eval_ragas --limit 3
uv run python -m scripts.eval_extraction
uv run python -m scripts.eval_clarification
```

- `eval_retrieval` is deterministic and free. It scores policy retrieval against
  the labelled cases in `data/eval/retrieval_cases.json` (document and clause
  hit@1, context precision and recall, MRR, coverage accuracy).
- `eval_ragas` uses [RAGAS](https://docs.ragas.io/) with the configured LLM as
  judge, over the same cases: faithfulness and answer relevancy of the
  Adjudication reasoning, and context precision and recall of the retrieved
  clauses. It makes about 12 LLM calls per case, throttled to `--rpm` (default
  12) for free-tier limits, so the full set takes roughly 25 minutes.

- `eval_extraction` runs the Intake Agent over the labelled claims in
  `data/eval/extraction_cases.json` and writes per-field accuracy, the
  extracted and expected values for each case, and the exact-match rate to
  `data/eval/extraction_last_run.json`. It needs the configured LLM.
- `eval_clarification` takes the cases with missing fields, simulates the
  claimant's answer, and scores extraction before and after it, plus how often
  Intake flags a required field so the claimant is asked. Results go to
  `data/eval/clarification_last_run.json`.

## Testing

```bash
uv run python -m pytest
```
