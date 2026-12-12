"""Typed graph state. Each field explained in WRITEUP.md."""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # --- intake ---
    raw_request: str            # what user typed
    role: str
    location: str
    country: str
    seniority: str | None
    remote: str | None
    currency: str               # preferred output currency (from country default)
    # --- human-in-the-loop ---
    questions: list[str]        # questions currently pending
    qa_log: Annotated[list[dict], operator.add]   # [{"q":..,"a":..}] append-only
    clarify_rounds: int         # cap rounds so vague answers can't loop forever
    # --- search ---
    plan: dict                  # SearchPlan as dict
    postings: list[dict]        # deduped, relevance-filtered
    retries: int                # broaden retries used (max 2)
    assumptions: Annotated[list[str], operator.add]
    # --- analysis (fan-in via reducer) ---
    batch_results: Annotated[list[dict], operator.add]
    # --- output ---
    brief: dict
    brief_markdown: str
