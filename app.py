"""Chat-style Streamlit UI for the Talent Market Scout agent."""
import json
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()

from scout.graph import build_graph  # noqa: E402  (after load_dotenv so env vars are set)

st.set_page_config(page_title="Talent Market Scout", page_icon=None, layout="centered")


@st.cache_resource
def get_graph():
    """One compiled graph + checkpointer per server process."""
    return build_graph()


def cfg() -> dict:
    return {"configurable": {"thread_id": st.session_state["thread_id"]}}


def reset() -> None:
    for k in ("thread_id", "result", "round", "chat_messages", "error"):
        st.session_state.pop(k, None)


def run_graph(payload) -> None:
    """Invoke (or resume) the graph and store the result. Errors are shown, never raised."""
    st.session_state.pop("error", None)
    try:
        with st.spinner("Agent working: this can take a minute while postings are fetched and analysed..."):
            st.session_state["result"] = get_graph().invoke(payload, cfg())
    except Exception as e:  # LLM or network failure should not crash the page
        st.session_state["result"] = None
        st.session_state["error"] = f"The run failed: {e}"


if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []

title, action = st.columns([5, 1])
title.title("Talent Market Scout")
action.button("Start over", on_click=reset, key="start_over")
st.caption("Describe a role and location. Each new request starts another search in this chat.")

result = st.session_state.get("result")
paused = bool(result) and "__interrupt__" in result

if not st.session_state["chat_messages"] and not paused:
    with st.chat_message("assistant"):
        st.markdown("Hi! What role and location would you like to research?")

for message_index, message in enumerate(st.session_state["chat_messages"]):
    with st.chat_message(message["role"]):
        if message.get("kind") == "error":
            st.error(message["content"])
        else:
            if message.get("kind") == "brief":
                brief = message["brief"]
                stats = brief["stats"]
                cols = st.columns(3)
                cols[0].metric("Postings", stats["postings_analysed"])
                if "salary_median" in stats:
                    cols[1].metric(f"Median pay ({stats['currency']})", f"{stats['salary_median']:,}")
                else:
                    cols[1].metric("Median pay", "n/a")
                cols[2].metric("Pay disclosed", f"{stats['pay_disclosed_share']:.0%}")
            st.markdown(message["content"])
            if message.get("kind") == "brief":
                d1, d2 = st.columns(2)
                d1.download_button("Download Markdown", message["content"], file_name="market_brief.md",
                                   mime="text/markdown", key=f"download_markdown_{message_index}")
                d2.download_button("Download JSON", json.dumps(message["brief"], indent=2),
                                   file_name="market_brief.json", mime="application/json",
                                   key=f"download_json_{message_index}")

# ---- Inline clarification in the conversation ----------------------------------------------------
if paused:
    questions = result["__interrupt__"][0].value["questions"]
    clarification = "I need a little more detail before I search:\n\n" + "\n".join(
        f"- {question}" for question in questions
    )
    with st.chat_message("assistant"):
        st.markdown(clarification)
        with st.form("answers_form"):
            answers = [st.text_input(q, key=f"ans_{st.session_state.get('round', 0)}_{i}")
                       for i, q in enumerate(questions)]
            submitted = st.form_submit_button("Send answer", type="primary", key="send_answers")
        if submitted:
            st.session_state["round"] = st.session_state.get("round", 0) + 1
            clean_answers = [a.strip() or "(no answer)" for a in answers]
            st.session_state["chat_messages"].append({
                "role": "assistant", "kind": "clarification", "content": clarification,
            })
            st.session_state["chat_messages"].append({
                "role": "user",
                "content": "\n".join(f"{q}\n{a}" for q, a in zip(questions, clean_answers)),
            })
            run_graph(Command(resume=clean_answers))
            if st.session_state.get("result") and "brief" in st.session_state["result"]:
                st.session_state["chat_messages"].append({
                    "role": "assistant", "kind": "brief", "brief": st.session_state["result"]["brief"],
                    "content": st.session_state["result"]["brief_markdown"],
                })
            st.rerun()

if st.session_state.get("error"):
    with st.chat_message("assistant"):
        st.error(st.session_state["error"])

if not paused:
    prompt = st.chat_input("e.g. Data Analyst, Bangalore")
    if prompt and prompt.strip():
        st.session_state["chat_messages"].append({"role": "user", "content": prompt.strip()})
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.session_state["round"] = 0
        run_graph({"raw_request": prompt.strip()})
        result = st.session_state.get("result")
        if result and "brief" in result:
            st.session_state["chat_messages"].append({
                "role": "assistant", "kind": "brief", "brief": result["brief"],
                "content": result["brief_markdown"],
            })
        st.rerun()
