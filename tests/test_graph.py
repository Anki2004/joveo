"""Offline tests: fake LLM + fake jobs tool. Verifies routing, pause/resume, broaden loop, batching, stats."""
import json
import uuid

from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import nodes
from scout.graph import build_graph
from scout.normalize import annualize, canon_skill, compute_stats, dedupe
from scout.schemas import (BatchSkills, BriefNarrative, HiringOutlook, Insight, IntakeDecision,
                           PostingSkills, Recommendations, SearchPlan)


def mk_postings(n, start=0, sal=True):
    return [{"id": str(start + i), "title": "Data Analyst", "company": f"Co{(start + i) % 7}",
             "location": f"Loc{start + i}", "salary_min": 800000 + i * 1000 if sal else None,
             "salary_max": 1200000 + i * 1000 if sal else None, "salary_is_predicted": "0",
             "age_days": i % 20, "description": "SQL postgres python"} for i in range(n)]


class FakeTool:
    def __init__(self, counts):
        self.counts, self.calls = counts, 0

    def invoke(self, args):
        c = self.counts[min(self.calls, len(self.counts) - 1)]
        self.calls += 1
        return json.dumps({"total_available": c, "postings": mk_postings(c, start=self.calls * 1000), "error": None})


class FakeLLM:
    def __init__(self): self.n = 0
    def bind_tools(self, _): return self
    def invoke(self, _):
        self.n += 1
        if self.n % 2 == 1:
            return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"title": "Data Analyst"}, "id": f"t{self.n}"}])
        return AIMessage(content="done")


def fake_structured_factory(unclear_first):
    state = {"intake_calls": 0}

    def fake(schema, messages, tries=2):
        if schema is IntakeDecision:
            state["intake_calls"] += 1
            if unclear_first and state["intake_calls"] == 1:
                return IntakeDecision(is_clear=False, role="", location="Texas", country="us",
                                      questions=["Which kind of engineer?"])
            return IntakeDecision(is_clear=True, role="Data Analyst", location="Bangalore", country="in")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in")
        if schema is BatchSkills:
            import json as j
            items = j.loads(messages[1].content)
            return BatchSkills(items=[PostingSkills(posting_id=i["posting_id"], skills=["SQL", "Postgres", "postgresql"], relevant=True) for i in items])
        if schema is BriefNarrative:
            return BriefNarrative(summary="ok", insights=[Insight(finding="x", confidence="High", postings_behind=5)],
                                  recommendations=Recommendations(suggested_title="Data Analyst", salary_band="b", top_skills=["SQL"]),
                                  outlook=HiringOutlook(rating="Competitive", reason="r"))
        raise AssertionError(schema)
    return fake


def setup(monkeypatch, counts, unclear=False):
    monkeypatch.setattr(nodes, "structured", fake_structured_factory(unclear))
    monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: FakeLLM())
    tool = FakeTool(counts)
    monkeypatch.setattr(nodes, "search_jobs", tool)
    return tool


def test_clear_request_skips_pause(monkeypatch):
    setup(monkeypatch, [60])
    r = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "a"}})
    assert "__interrupt__" not in r
    assert r["brief"]["run_notes"]["questions_asked"] == []
    assert r["retries"] == 0
    # confidence is recomputed in code: fake LLM said High with 5 postings behind -> must be Low
    assert r["brief"]["narrative"]["insights"][0]["confidence"] == "Low"
    assert r["brief"]["narrative"]["recommendations"]["salary_band"].startswith("INR ")


def test_pause_and_resume_same_thread(monkeypatch):
    setup(monkeypatch, [60], unclear=True)
    g, cfg = build_graph(), {"configurable": {"thread_id": str(uuid.uuid4())}}
    r = g.invoke({"raw_request": "Engineer, Texas"}, cfg)
    assert r["__interrupt__"][0].value["questions"] == ["Which kind of engineer?"]
    r = g.invoke(Command(resume=["Software"]), cfg)
    assert r["brief"]["run_notes"]["answers_given"] == ["Software"]


def test_broaden_max_two_then_continue(monkeypatch):
    tool = setup(monkeypatch, [5])           # always too few
    r = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "c"}})
    assert r["retries"] == 2 and tool.calls == 3
    assert any("country-wide" in a for a in r["brief"]["run_notes"]["assumptions"])


def test_batches_over_200(monkeypatch):
    setup(monkeypatch, [250])
    r = build_graph().invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "d"}})
    assert r["brief"]["run_notes"]["postings_analysed"] == 250
    assert len(r["batch_results"]) == 250
    # skills merged + counted once per posting
    sk = dict((s, c) for s, c, _ in r["brief"]["stats"]["top_skills"])
    assert sk["PostgreSQL"] == 250


def test_zero_postings_does_not_crash(monkeypatch):
    setup(monkeypatch, [0])
    r = build_graph().invoke({"raw_request": "Data Analyst, Nowhere"}, {"configurable": {"thread_id": "e"}})
    assert r["brief"]["stats"]["postings_analysed"] == 0


def test_salary_normalisation():
    assert annualize({"salary_min": 50, "salary_max": 70}, "USD") == 60 * 2080     # hourly
    assert annualize({"salary_min": 4000, "salary_max": 6000}, "USD") == 5000 * 12  # monthly
    assert annualize({"salary_min": None, "salary_max": None}, "USD") is None
    assert annualize({"salary_min": 900000, "salary_max": 900000, "salary_is_predicted": "1"}, "INR") is None


def test_dedupe_and_aliases():
    a = {"id": "1", "title": "Data Analyst", "company": "X", "location": "Pune"}
    b = {"id": "2", "title": "data analyst", "company": "x", "location": "Pune"}
    assert len(dedupe([a, b])) == 1
    assert canon_skill("Postgres") == canon_skill("PostgreSQL") == "PostgreSQL"
    s = compute_stats(mk_postings(10, sal=False), {}, "INR")
    assert s["pay_disclosed_share"] == 0.0 and "salary_median" not in s


# ---- fixes: case-merge, confidence rules, formatting, title filter ----
def test_skill_case_variants_merge():
    posts = mk_postings(4)
    sk = {"0": ["Roadway Design"], "1": ["Roadway design"], "2": ["roadway design", "PE"], "3": ["P.E.", "Traffic engineering"]}
    s = compute_stats(posts, sk, "USD")
    top = {name: c for name, c, _ in s["top_skills"]}
    assert top["Roadway Design"] == 3 and "Roadway design" not in top
    assert top["Professional Engineer (PE)"] == 2


def test_confidence_rules():
    from scout.normalize import confidence_for
    assert confidence_for(78, 289) == "High"
    assert confidence_for(25, 289) == "Medium"
    assert confidence_for(8, 111) == "Low"
    assert confidence_for(92, 289, coverage=0.318) == "Medium"   # pay coverage <50% caps at Medium
    assert confidence_for(92, 289, coverage=0.15) == "Low"
    assert confidence_for(40, 20) == "Medium"                    # tiny sample caps at Medium
    assert confidence_for(40, 5) == "Low"


def test_format_display():
    from scout.normalize import format_display
    d = format_display({"currency": "USD", "pay_disclosed_share": 0.318, "salary_median": 115000,
                        "salary_p25": 102498, "salary_p75": 130000, "share_posted_last_14d": 0.54})
    assert d["salary_median"] == "USD 115,000" and d["share_posted_last_14d"] == "54%"
    assert d["salary_band"] == "USD 102,498 - 130,000 (annual)" and d["pay_disclosed_share"] == "32%"


def test_title_filter_needs_all_words():
    v = ["Civil Engineer", "Civil Engineering"]
    assert nodes._relevant_title("Senior Civil Engineering Manager", v)
    assert nodes._relevant_title("Civil Engineer II", v)
    assert not nodes._relevant_title("Software Engineer", v)
    assert not nodes._relevant_title("Civil Paralegal", v)


def test_skill_space_variants_merge_but_c_stays_apart():
    from scout.normalize import skill_key
    assert skill_key("AutoCAD Civil 3D") == skill_key("AutoCAD Civil3D")
    assert skill_key("Power-BI") == skill_key("power bi")
    assert skill_key("C") != skill_key("C++")


# ---- Streamlit UI: drive app.py headlessly with the same fakes ----
def _app():
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_resource.clear()                      # fresh graph + MemorySaver per test
    return AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=30)


def test_ui_clear_request_shows_brief(monkeypatch):
    setup(monkeypatch, [60])
    at = _app().run()
    at.chat_input[0].set_value("Data Analyst, Bangalore").run()
    assert not at.exception
    assert any("Talent Market Brief" in m.value for m in at.markdown)
    assert all("Run notes" not in m.value for m in at.markdown)
    assert at.text_input == []              # clear request: no clarification form


def test_ui_pause_then_resume(monkeypatch):
    setup(monkeypatch, [60], unclear=True)
    at = _app().run()
    at.chat_input[0].set_value("Engineer, Texas").run()
    assert not at.exception
    assert at.text_input(key="ans_0_0")
    assert any("I need a little more detail" in m.value for m in at.markdown)
    at.text_input(key="ans_0_0").input("Software")          # answer the clarifying question
    at.button(key="send_answers").click().run()
    assert not at.exception
    assert any("Talent Market Brief" in m.value for m in at.markdown)
    assert any("Software" in m.value for m in at.markdown)  # answer remains in the chat
    assert any("Which kind of engineer?" in m.value for m in at.markdown)
    assert all("Run notes" not in m.value for m in at.markdown)


def test_ui_accepts_another_request_and_can_start_over(monkeypatch):
    setup(monkeypatch, [60])
    at = _app().run()
    at.chat_input[0].set_value("Data Analyst, Bangalore").run()
    assert not at.exception
    at.chat_input[0].set_value("Data Analyst, Pune").run()
    assert not at.exception
    assert sum("Talent Market Brief" in m.value for m in at.markdown) == 2
    assert at.button(key="start_over")
    at.button(key="start_over").click().run()
    assert not at.exception
    assert not any("Talent Market Brief" in m.value for m in at.markdown)
