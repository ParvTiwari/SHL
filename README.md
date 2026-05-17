# SHL Conversational Assessment Recommender

A stateless FastAPI agent that helps hiring teams pick SHL Individual Test Solutions through dialogue. Built for the SHL Labs take-home assignment.

- **`GET /health`** — readiness check, returns `{"status": "ok"}`
- **`POST /chat`** — accepts a full conversation history; returns the next assistant reply plus, when committed, a 1–10 item shortlist of catalog assessments

The agent clarifies vague queries, recommends on a grounded shortlist, refines on new constraints, compares named assessments from the catalog, and refuses off-topic / prompt-injection attempts.

## Stack

| Layer        | Choice                                        | Why                                                                                  |
| ------------ | --------------------------------------------- | ------------------------------------------------------------------------------------ |
| Web          | FastAPI + Uvicorn                             | Required by the assignment; fast, schema-first.                                       |
| Schema       | Pydantic v2                                   | Strict validation of the non-negotiable `/chat` schema.                              |
| LLM          | Groq (Llama 3.3 70B versatile) via JSON mode  | Free tier, fastest cloud inference, JSON-mode keeps output structured.               |
| Retrieval    | Hybrid BM25 + TF-IDF char-ngrams, RRF fusion  | Catalog is small (~500 items) and dominated by technical names; lexical wins.        |
| Catalog      | Local `data/catalog.json`, refreshable via scraper | Avoids a live dependency at request time.                                          |
| Eval         | In-process Agent + simulated user (Groq)       | Mirrors the SHL automated harness; replays traces and behavior probes.               |
| Deploy       | Render (free tier) — see `render.yaml`        | 512 MB RAM fits the lexical stack; Dockerfile included for Fly/HF Spaces.            |

## Quickstart

```powershell
# 1. Install
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure
Copy-Item .env.example .env
# edit .env and put your GROQ_API_KEY

# 3. Provide the catalog
#    Option A: drop a pre-scraped JSON at data/catalog.json
#    Option B: scrape it yourself
python -m scripts.scrape_catalog --output data/catalog.json

# 4. Run
uvicorn app.main:app --reload --port 8000

# 5. Test
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{"messages":[{"role":"user","content":"Hiring a mid-level Java developer who works with stakeholders"}]}'
```

## Project layout

```
app/
  main.py        FastAPI app, /health and /chat
  agent.py       Orchestrates retrieval -> LLM -> response
  retriever.py   Hybrid BM25 + TF-IDF (RRF fusion)
  catalog.py     Loads data/catalog.json, normalizes test-type codes
  llm.py         Groq client wrapper (JSON-mode, retries)
  prompts.py     System + user prompt templates
  schemas.py     Pydantic request/response models
  config.py      Env-driven settings

scripts/
  scrape_catalog.py    Refreshes data/catalog.json from shl.com

eval/
  run_eval.py          Replay traces + behavior probes
  trace_loader.py      Flexible loader for SHL trace formats
  simulated_user.py    LLM-backed persona that talks to our agent
  traces/              Drop SHL's 10 public traces here

tests/
  test_smoke.py        No-LLM tests for schema, tokenizer, retriever
```

## API contract

### Request
```json
POST /chat
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "Sure. What is the seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}
```

### Response
```json
{
  "reply": "Got it. Here are 5 assessments that fit a mid-level Java dev with stakeholder needs.",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r",      "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

Rules enforced server-side:

- `recommendations` is `[]` when the agent is clarifying or refusing
- `recommendations` is **1–10** items when the agent commits to a shortlist
- Every `url` and `test_type` is sourced from the loaded catalog (not from the LLM)
- `end_of_conversation` is true only after a `recommend` or `refine` action
- Unhandled exceptions still return a valid `ChatResponse` shape with HTTP 500

## Behavior model

| User intent | Agent action | Recs |
| --- | --- | --- |
| Vague ("I need an assessment") | `clarify` — asks one focused question | 0 |
| Specific role / job description | `recommend` — 1–10 grounded picks | 1–10 |
| New constraint after a recommend | `refine` — updates shortlist | 1–10 |
| "Difference between X and Y?" | `compare` — explains from catalog data | 2–6 |
| Off-topic / prompt injection | `refuse` — declines and redirects | 0 |

The action choice is made by the LLM, but recommendations are *always* resolved from a server-side retrieval pool. The model picks by integer index; it never writes a URL or test-type code. This is what eliminates hallucinated catalog entries.

## Eval

```powershell
# Run probes + traces
python -m eval.run_eval

# Just behavior probes (no traces required)
python -m eval.run_eval --probes-only
```

Probes covered:

- `refuse_offtopic` — legal/wage questions return no recs
- `clarify_vague_turn1` — "I need an assessment" gets a clarifying question, not a shortlist
- `recommend_on_jd_turn1` — a full job description gets a shortlist immediately
- `refine_adds_personality` — "add personality tests" updates the shortlist with a P-type item
- `compare_grounded` — "OPQ vs GSA" produces a grounded comparison or asks which to compare
- `urls_from_catalog` — every returned URL is in the loaded catalog

Drop SHL's public traces into `eval/traces/` and the harness picks them up automatically (JSON dict, JSON list, or JSONL accepted).

## Deploying to Render

1. Push the repo to GitHub.
2. In Render, **New + → Blueprint**, pick this repo. The `render.yaml` does the rest.
3. Set `GROQ_API_KEY` in the Render dashboard (env vars are not committed).
4. First `/health` is allowed up to 2 minutes for cold start (per the assignment); subsequent calls are warm.

## What this build does not do (on purpose)

- No embedding model. Free Render is 512 MB; torch + sentence-transformers blows the budget. The catalog's lexical signal is strong enough.
- No per-conversation state. The `/chat` API is stateless by design.
- No catalog re-scrape on startup. We bake the catalog into the build for fast cold starts and reproducibility.
