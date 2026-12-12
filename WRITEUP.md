# Write-up: Talent Market Scout Agent

## Architecture
Explicit `StateGraph` over a typed `ScoutState`. Fields: request (`raw_request`, `role`, `location`, `country`, `seniority`, `remote`, `currency`); HITL (`questions`, `qa_log` append-only, `clarify_rounds` cap); search (`plan`, `postings`, `retries`, `assumptions` append-only); analysis (`batch_results` with add-reducer for parallel fan-in); output (`brief`, `brief_markdown`).

Design choice: **LLM for judgement and language, Python for arithmetic.** The LLM decides if a request is clear, plans title variants, extracts skills per posting, and writes narrative. Median, quartiles, counts, disclosure share and skill tallies are computed in code, so every number traces to postings. The brief LLM is told to use only the stats it is given.

Routing: intake→clarify|plan; fetch→broaden|dispatch. Broaden is a deterministic ladder (90-day window, then country-wide), max 2 retries, each recorded in run notes. `Send` fans out 50-posting batches.

Confidence thresholds: High ≥30 postings and ≥60% agreement; Medium 10–29 or mixed; Low <10. Chosen because skill/pay shares below ~10 postings swing by tens of points per posting.

## Human-in-the-loop
`clarify` calls `interrupt({"questions": [...]})`. State is checkpointed by `MemorySaver` under `thread_id`. Caller resumes with `Command(resume=[answers])`; node re-runs, `interrupt()` returns the answers, they append to `qa_log`, and control returns to `intake`, which re-judges with Q&A in context. After 2 rounds of vagueness it proceeds with best guess and flags the assumption.

## Failure modes (honest)
- Not yet run end-to-end against live Adzuna + a real LLM in my build session (no keys). Offline tests cover routing, pause/resume, broaden cap, >200 batching, salary normalisation, dedupe and alias merge using fakes. **Live sample runs in `samples/` still need to be generated with your keys.**
- Description snippets are truncated by Adzuna, so skill counts undercount.
- Salary unit heuristics can misclassify; pay disclosure is often low in some markets, giving thin salary insight.
- Title-keyword relevance filter can admit near-miss roles; LLM relevance flag only partially fixes it.
- Outlook rating is LLM judgement from volume/recency/concentration, not a calibrated supply/demand model (no candidate-side data).
- Posting counts reflect one aggregator, not the whole market.

## What's next
Second pause to approve/edit the plan; persistent checkpointer (SQLite) and LangGraph Store for currency preference; web UI handling the pause; fetch full descriptions for top postings; evals with hand-labelled postings; per-source dedupe across multiple jobs APIs.
