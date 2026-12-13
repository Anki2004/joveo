# Talent Market Scout Agent

LangGraph agent: hiring request → (optional clarifying pause) → search plan → Adzuna postings → batched analysis → structured market brief (JSON + Markdown).

## Graph

```
START → intake ─clear─→ plan → fetch ─enough─→ dispatch ─Send×N─→ analyse_batch → brief → END
          │unclear                    │too few & retries<2
          ▼                           ▼
       clarify (interrupt) → intake   broaden → fetch
```

- **Routing decisions live in the graph**: `route_after_intake` (clarify vs plan), `route_after_fetch` (broaden vs analyse).
- **Pause**: `clarify` calls `interrupt()`; checkpointer (`MemorySaver`) stores state; `Command(resume=answers)` on the same `thread_id` resumes. Answers go back through `intake`, max 2 rounds, then proceeds with stated assumptions.
- **Tool calling**: `search_jobs` (`@tool`, Adzuna) is bound to the model in `fetch`; model chooses calls from the plan.
- **Numbers are computed in Python** (`scout/normalize.py`): median/quartiles, pay-disclosure share, recency, employer counts, skill counts (once per posting, aliases merged). LLM only extracts skills per posting and writes narrative from those stats.
- **Parallel batches**: `Send` fans out 50-posting batches; results merge via a reducer. Handles >200 postings.
- **Structured output**: all LLM steps return Pydantic models (`scout/schemas.py`), with retry + optional fallback model (`FALLBACK_LLM_MODEL`).

## Setup

```bash
python -m venv .talent && source .talent/Scripts/activate   # for bash windows
python -m venv .talent && source .talent/bin/activate  # for bash mac
pip install -r requirements.txt
cp .env.example .env     # fill ANTHROPIC_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY
```
Free Adzuna key: https://developer.adzuna.com/

Any LangChain provider works: set `LLM_MODEL` (e.g. `openai:gpt-4o`) and install its package.

## Run

```bash
streamlit run app.py #for testing locally on web (run this file only if you dont want to test on CLI)

# for testing in CLI
python main.py "Data Analyst, Bangalore" --out samples/clear_run
python main.py "Engineer, Texas" --out samples/ambiguous_run     # pauses and asks
pytest -q tests      # offline tests, fake LLM + fake API
```

The Streamlit chat keeps clarification questions, answers, and market briefs in the conversation.
Send another request to run another search, or choose **Start over** to clear the conversation.

## Known limitations
- Skill extraction uses first 600 chars of each description (API truncates); skills deep in the text are missed.
- No FX conversion: pay reported in the market's local currency only.
- Salary unit detection is heuristic (hourly/monthly guessed from magnitude). Adzuna-predicted salaries are excluded.
- Relevance filter is title-keyword + LLM flag; can over/under-include.
- Search plan not shown for approval (second pause) yet.
- `MemorySaver` is in-memory: pauses do not survive a process restart.
