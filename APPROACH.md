# Approach — SHL Conversational Assessment Recommender

*Two pages. Concise over comprehensive.*

## Problem decomposition

Four behaviors (clarify / recommend / refine / compare) and one refusal lane, all over a stateless API. The risk surface is not the LLM — it's the things the LLM gets wrong: invented URLs, ignored constraints, off-topic compliance, and getting stuck on turn 1.

I split the system into three layers with a clean contract between each:

1. **Retrieval** is deterministic and runs every turn. It produces a candidate pool of ~30 catalog items. The catalog is small (~500 items) and dominated by short technical names. Lexical signal dominates here, so I run BM25 + TF-IDF char-ngrams (3-5) and fuse with **Reciprocal Rank Fusion** (k=60). Char-ngrams matter — `.NET`, `C++`, `C#` and `OPQ32r` are exactly the tokens that destroy a vanilla word tokenizer. RRF sidesteps score-normalization pain.
2. **Agent** makes one LLM call per turn. It receives the full conversation plus the candidate pool, and emits a JSON decision: `{action, reply, picks[], end_of_conversation}`. `picks` are integer indices into the candidate pool. The LLM never writes a URL or `test_type`.
3. **Finalization** resolves picks to catalog entries server-side, enforces 1–10 (or 0) per action, defaults `end_of_conversation`, and guarantees a schema-valid response — even on LLM error or unknown action.

This split is what kills hallucinated assessments. The model can write any name it wants in `reply`, but the structured shortlist comes from a catalog lookup keyed by the integer it returned.

## Retrieval setup

- Source: `data/catalog.json` (refreshable via `scripts/scrape_catalog.py`), normalized to a single `Assessment` dataclass with single-letter test-type codes.
- Per-doc search bag: name, description, test-type labels, job levels, languages, duration, remote/adaptive flags. Stop-word-free, lowercased, but token boundary preserves `+ # .`.
- Channels: BM25Okapi (term-frequency saturation) + scikit-learn TF-IDF char_wb 3-5 (substring fuzz). Fused with RRF.
- Per request, the retrieval query is `latest_user_msg + "\n" + all_prior_user_msgs`. Repeating the latest message weights the most recent intent without losing accumulated context.

I considered sentence-transformers but ruled it out: Render's free tier is 512 MB and torch alone is ~600 MB. The catalog's lexical signal makes that tradeoff easy. The retriever has a `lexical_only` env knob (the default is "both lexical channels enabled") so a future embedding channel can plug in without changing the agent contract.

## Prompt design

A single system prompt enumerates the five actions with strict semantics, a hard-rules section ("never invent a URL", "decline off-topic", "stay in scope"), and a turn-strategy heuristic ("turn 1 + vague → clarify; turn 1 + JD → recommend; new constraint → refine"). The user message bundles the conversation history and a compact JSON of candidates (`i`, `name`, `test_types`, `duration`, `job_levels`, `remote`, `adaptive`, truncated description). Response is JSON-mode — Groq + Llama 3.3 70B produces well-formed JSON reliably; on the rare malformed response, the LLM wrapper extracts the largest `{...}` substring as a fallback.

## Behavior controls beyond the prompt

Prompts alone won't pass the probes — model variance is too high. I added deterministic guards:

- **Pre-LLM injection screen:** the agent short-circuits on obvious injection markers ("ignore previous", "you are now", "developer mode") and returns a scoped refusal with no LLM call.
- **Action whitelist:** any action not in `{clarify, recommend, refine, compare, refuse}` falls back to `clarify` with a safe message.
- **Index range filter:** picks outside `[0, len(hits))` are dropped silently.
- **Min/max enforcement:** `recommend` and `refine` are guaranteed ≥1 item (top up from retrieval rank if needed) and ≤10. `compare` requires ≥2; otherwise it degrades to `clarify`.
- **`end_of_conversation` rule:** true only when action is `recommend` or `refine`.
- **Unhandled exceptions** are caught by a FastAPI exception handler that returns the response schema with status 500 instead of leaking a stack trace and breaking the evaluator's JSON parser.

## Evaluation

`eval/run_eval.py` exposes two layers:

- **Replay harness.** For each trace, an LLM-backed simulated user (Groq, separate system prompt) drives a multi-turn conversation against the agent. The simulator only answers from facts and says "no preference" otherwise — matching the SHL spec. Stops when the agent commits a shortlist or the 8-turn cap is hit. Recall@10 is computed against expected items, with matching by URL or name (and a normalize/lowercase pass).
- **Behavior probes.** Six binary asserts: refuse off-topic, clarify-not-recommend on vague turn 1, recommend on a JD, refine adds a P-type item after asking for personality, compare grounded, every URL in catalog. These run without traces, so the harness is useful even before SHL traces arrive.

Trace formats are unspecified, so `trace_loader.py` accepts JSON dicts, JSON lists, JSONL, and a wrapper `{traces: [...]}`. Field aliases handle `expected | expected_shortlist | labels | relevant`.

## What didn't work / what I'd do next

- **Single big retrieval bag vs. per-channel views.** I started with separate channels for name vs description; merging into one bag with structured suffixes performed at least as well on the probes I could run locally and is simpler.
- **Letting the LLM emit assessment names instead of indices.** I tried this first and immediately saw a hallucinated "OPQ32r-Pro" that doesn't exist. Switching to index-based picks ended this class of error entirely.
- **Long replies.** Llama 3.3 70B sometimes pads. I cap the `reply` at ~1200 chars with a tidy ellipsis. Not aggressive — the structured shortlist does the heavy lifting anyway.
- **Next steps:** add a real semantic channel via the HuggingFace Inference API (it's free, and an out-of-process call keeps memory low); add a small reranker over the LLM's picks to bias toward higher BM25 score when LLM uncertainty is high; expand probes to assert turn-cap honor and edit-after-recommend stability across multiple constraint changes.

## AI-tool usage

I used Claude as a pair-programmer for the scaffolding pass and to draft this approach doc. All prompts, retrieval choices, action semantics, and probe assertions are mine; Claude wrote glue code (Pydantic models, FastAPI bootstrap, trace loader format handling) under direct guidance. Every design decision in this document I can defend on its merits in interview.
