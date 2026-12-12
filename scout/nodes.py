"""Graph nodes + routers."""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt


from .llm import get_llm, structured
from .normalize import COUNTRY_CURRENCY, compute_stats, confidence_for, dedupe, format_display
from .schemas import (BatchSkills, BriefNarrative, IntakeDecision, MarketBrief,
                      RunNotes, SearchPlan)
from .tools import search_jobs

MIN_POSTINGS = 30
MAX_RETRIES = 2
MAX_CLARIFY_ROUNDS = 2
BATCH_SIZE = 50


# ---------------------------------------------------------------- intake
def intake(state):
    qa = "\n".join(f"Q: {x['q']}\nA: {x['a']}" for x in state.get("qa_log", [])) or "(none yet)"
    d: IntakeDecision = structured(IntakeDecision, [
        SystemMessage(content=(
            "You triage hiring requests for a job-market tool. A request is CLEAR only if the role is a "
            "specific job family (e.g. 'Data Analyst', 'Civil Engineer') AND the location is a concrete "
            "city/state/country. 'Engineer' alone is ambiguous. A BROAD location (a state, province, region "
            "or country, e.g. 'Texas') is also ambiguous: ask once whether they want the whole area or a "
            "specific city inside it. Use prior Q&A to resolve ambiguity and never re-ask something already "
            "answered; 'whole state' counts as an answer. If the user names a city, return location as "
            "'City, State' (e.g. 'Dallas, Texas'). "
            "If unclear, write 1-3 short targeted questions. Ask ONLY about what blocks the search "
            "(which job family, which place or how wide the place is). Never ask about optional details "
            "such as remote/on-site, seniority, salary or currency. Never invent details.")),
        HumanMessage(content=f"Request: {state['raw_request']}\nPrior Q&A:\n{qa}"),
    ])
    rounds = state.get("clarify_rounds", 0)
    out = {
        "role": d.role, "location": d.location, "country": d.country.lower() or "us",
        "seniority": d.seniority, "remote": d.remote,
        "currency": COUNTRY_CURRENCY.get(d.country.lower(), "USD"),
        "questions": d.questions[:3],
    }
    if d.is_clear:
        out["questions"] = []
    elif rounds >= MAX_CLARIFY_ROUNDS:
        # still vague after max rounds: stop asking, proceed with best guess and say so
        out["questions"] = []
        if d.role:
            out["assumptions"] = [f"Request stayed vague after {rounds} clarification round(s); "
                                  f"proceeded with role='{d.role}', location='{d.location or 'nationwide'}'."]
        else:
            out["role"] = state["raw_request"]
            out["assumptions"] = ["Could not determine role; used raw request text as search keywords."]
    elif not out["questions"]:
        # model said unclear but wrote no question: fall back to a generic one
        out["questions"] = ["Which specific job title and location (city/state/country) should I research?"]
    return out


def route_after_intake(state) -> str:
    return "clarify" if state.get("questions") else "plan"


# ---------------------------------------------------------------- HITL pause
def clarify(state):
    """interrupt() freezes the run (checkpointed). Command(resume=answers) re-enters this node
    and interrupt() returns the answers."""
    qs = state["questions"]
    answers = interrupt({"questions": qs})
    if isinstance(answers, str):
        answers = [answers]
    log = [{"q": q, "a": str(answers[i]) if i < len(answers) else "(no answer)"} for i, q in enumerate(qs)]
    return {"qa_log": log, "clarify_rounds": state.get("clarify_rounds", 0) + 1, "questions": []}


# ---------------------------------------------------------------- plan
def plan(state):
    p: SearchPlan = structured(SearchPlan, [
        SystemMessage(content="Create a job-search plan: 2-4 realistic title variants (synonyms, not "
                              "different careers), the location string, country code, max_days_old=30, target 100 postings."),
        HumanMessage(content=json.dumps({k: state.get(k) for k in
                     ("role", "location", "country", "seniority", "remote")})),
    ])
    return {"plan": p.model_dump(), "retries": 0, "postings": []}


# ---------------------------------------------------------------- fetch (tool calling)
_STOP = {"and", "the", "senior", "junior", "lead"}


def _relevant_title(title: str, variants: list[str]) -> bool:
    """Keep a posting only if its title contains ALL words of at least one title variant.
    (Any-word matching let 'Software Engineer' into a 'Civil Engineer' search.)
    Substring match, so 'engineer' also matches 'engineering'."""
    t = title.lower()
    for v in variants:
        toks = [w for w in re.findall(r"[a-z]{3,}", v.lower()) if w not in _STOP]
        if toks and all(w in t for w in toks):
            return True
    return False


def fetch(state):
    plan = state["plan"]
    llm = get_llm().bind_tools([search_jobs])
    msgs = [
        SystemMessage(content="You fetch job postings. Call search_jobs once per title variant using the plan's "
                              "location, country and max_days_old. Use pages=2. Do not answer in prose."),
        HumanMessage(content=json.dumps(plan)),
    ]
    got, errors = list(state.get("postings", [])), []
    for _ in range(3):                      # bounded tool loop
        ai = llm.invoke(msgs)
        msgs.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            res = search_jobs.invoke(tc["args"])
            data = json.loads(res)
            if data.get("error"):
                errors.append(data["error"])
            got.extend(data["postings"])
            msgs.append(ToolMessage(content=res[:2000], tool_call_id=tc["id"]))
    got = dedupe(got)
    got = [p for p in got if _relevant_title(p["title"], plan["title_variants"])]
    out = {"postings": got}
    if errors:
        out["assumptions"] = [f"Jobs API issues during fetch: {sorted(set(errors))}. Continued with what was returned."]
    return out


def route_after_fetch(state) -> str:
    if len(state["postings"]) < MIN_POSTINGS and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    return "dispatch"


def broaden(state):
    """Deterministic broadening ladder: attempt 1 = longer window; attempt 2 = drop location to country-wide."""
    r = state.get("retries", 0) + 1
    plan = dict(state["plan"])
    if r == 1:
        plan["max_days_old"] = 90
        note = f"Only {len(state['postings'])} postings found; widened date window to 90 days."
    else:
        plan["where"] = ""
        plan["max_days_old"] = 90
        note = (f"Still only {len(state['postings'])} postings; widened location to country-wide ('{plan['country']}'). "
                "Results may not reflect the requested location.")
    return {"plan": plan, "retries": r, "assumptions": [note]}


# ---------------------------------------------------------------- parallel analysis (Send)
def dispatch(state):
    """Conditional-edge fan-out: one Send per batch of postings. Empty list -> go straight to brief."""
    ps = state["postings"]
    if not ps:
        return "brief"
    return [Send("analyse_batch", {"batch": ps[i:i + BATCH_SIZE]}) for i in range(0, len(ps), BATCH_SIZE)]


def analyse_batch(payload):
    batch = payload["batch"]
    slim = [{"posting_id": p["id"], "title": p["title"], "description": p["description"]} for p in batch]
    res: BatchSkills = structured(BatchSkills, [
        SystemMessage(content="For each posting list distinct skills explicitly named (tools, languages, "
                              "methods, certifications). Short names, no soft-skill fluff. Mark relevant=false "
                              "only if the posting is clearly not the same job family as its title suggests."),
        HumanMessage(content=json.dumps(slim)),
    ])
    return {"batch_results": [i.model_dump() for i in res.items]}


# ---------------------------------------------------------------- brief
def brief(state):
    ps = state["postings"]
    results = {r["posting_id"]: r for r in state.get("batch_results", [])}
    kept = [p for p in ps if results.get(p["id"], {}).get("relevant", True)]
    skills = {p["id"]: results.get(p["id"], {}).get("skills", []) for p in kept}
    stats = compute_stats(kept, skills, state.get("currency", "USD"))

    qa = state.get("qa_log", [])
    prompt = {
        "role": state["role"], "location": state["location"] or "nationwide",
        "stats": stats,
        "display": format_display(stats),
        "assumptions": state.get("assumptions", []),
        "retries_used": state.get("retries", 0),
        "title_variants": state["plan"]["title_variants"],
    }
    narrative: BriefNarrative = structured(BriefNarrative, [
        SystemMessage(content=(
            "You write a market brief for a recruiting CSM. Use ONLY numbers present in `stats`; never invent "
            "figures. Each insight needs postings_behind = the real count supporting it, and a topic "
            "(demand, pay, skills, employers, other; use 'pay' for any salary claim). Confidence is "
            "recomputed by the system, so just give your best guess. "
            "FORMAT: never write fractions like 0.54; use the ready-made strings in `display` verbatim "
            "(e.g. '54%', 'USD 115,000'). Any other number over 999 gets thousands commas, percentages are "
            "whole percents, money carries its currency code. "
            "If pay_disclosed_share < 0.5, say pay data covers only part of the postings. "
            "Write one insight for each topic that has data: demand (volume and recency), pay, skills, "
            "employers; 4-5 insights in total. "
            "If postings_analysed < 10, say so plainly in the summary. Outlook: Favourable / Competitive / "
            "Hard to fill, based on posting volume, employer concentration, recency and pay disclosure; one-line reason. "
            "Recommended top_skills must come from stats.top_skills.")),
        HumanMessage(content=json.dumps(prompt)),
    ])
    # Deterministic post-processing: confidence and salary band are set in code, not trusted to the LLM.
    n_all = stats["postings_analysed"]
    for ins in narrative.insights:
        ins.postings_behind = max(0, min(ins.postings_behind, n_all))
        cov = stats["pay_disclosed_share"] if ins.topic == "pay" else None
        ins.confidence = confidence_for(ins.postings_behind, n_all, cov)
    narrative.recommendations.salary_band = format_display(stats).get("salary_band", "Insufficient pay data")

    notes = RunNotes(
        questions_asked=[x["q"] for x in qa], answers_given=[x["a"] for x in qa],
        postings_fetched=len(ps), postings_analysed=len(kept),
        retries_used=state.get("retries", 0), assumptions=state.get("assumptions", []),
    )
    mb = MarketBrief(role=state["role"], location=state["location"] or "nationwide",
                     stats=stats, narrative=narrative, run_notes=notes)
    return {"brief": mb.model_dump(), "brief_markdown": render_markdown(mb)}


def render_markdown(mb: MarketBrief) -> str:
    n, s, rn = mb.narrative, mb.stats, mb.run_notes
    L = [f"# Talent Market Brief: {mb.role} — {mb.location}", "", "## Summary", n.summary, "",
         "## Key numbers (computed from postings)",
         f"- Postings analysed: **{s['postings_analysed']}** (unique employers: {s.get('unique_employers', 0)})"]
    if "salary_median" in s:
        L.append(f"- Salary ({s['currency']}, annual): median **{s['salary_median']:,}**, "
                 f"middle 50% {s['salary_p25']:,}–{s['salary_p75']:,}")
    L.append(f"- Pay disclosed in {s['pay_disclosed_count']} postings ({s['pay_disclosed_share']:.0%})")
    if "median_age_days" in s:
        L.append(f"- Median posting age: {s['median_age_days']} days; {s['share_posted_last_14d']:.0%} posted in last 14 days")
    L.append("- Top employers: " + ", ".join(f"{c} ({k})" for c, k in s["top_employers"][:5]))
    L.append("- Top skills (once per posting): " + ", ".join(f"{k} {c} ({sh:.0%})" for k, c, sh in s["top_skills"][:10]))
    L += ["", "## Insights"]
    L += [f"- **[{i.confidence}]** {i.finding} _(n={i.postings_behind})_" for i in n.insights]
    r = n.recommendations
    L += ["", "## Recommendations", f"- Suggested title: **{r.suggested_title}**",
          f"- Salary band: **{r.salary_band}**", f"- Lead the JD with: {', '.join(r.top_skills)}", "",
          "## Hiring outlook", f"**{n.outlook.rating}** — {n.outlook.reason}", "", "## Run notes"]
    if rn.questions_asked:
        L += [f"- Q: {q} → A: {a}" for q, a in zip(rn.questions_asked, rn.answers_given)]
    else:
        L.append("- No clarifying questions needed.")
    L.append(f"- Fetched {rn.postings_fetched}, analysed {rn.postings_analysed}; broaden retries used: {rn.retries_used}")
    L += [f"- Assumption: {a}" for a in rn.assumptions]
    return "\n".join(L)