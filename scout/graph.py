r"""Graph wiring.

intake --(clear?)--> plan
   |  unclear
   v
clarify (interrupt) --> intake
plan -> fetch --(enough?)--> dispatch --Send--> analyse_batch* --> brief -> END
            \--too few & retries<2--> broaden -> fetch
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan)
    g.add_node("fetch", nodes.fetch)
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("brief", nodes.brief)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", nodes.route_after_intake, {"clarify": "clarify", "plan": "plan"})
    g.add_edge("clarify", "intake")
    g.add_edge("plan", "fetch")
    # route_after_fetch picks broaden vs dispatch; dispatch itself returns Send()s (or "brief")
    g.add_node("dispatch_router", lambda s: {})
    g.add_conditional_edges("fetch", nodes.route_after_fetch, {"broaden": "broaden", "dispatch": "dispatch_router"})
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("dispatch_router", nodes.dispatch, ["analyse_batch", "brief"])
    g.add_edge("analyse_batch", "brief")
    g.add_edge("brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
