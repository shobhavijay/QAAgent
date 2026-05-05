"""
LangGraph StateGraph — QAAgent.

Flow:
  query_rewriter ──► planner ──► OUT_OF_SCOPE ──────────────────► synthesizer → END
                     planner ──► RAG_ANSWER / COMPARATIVE ──► executor ──► reasoner
                                                                                ├─► synthesizer → END
                                                                                ├─► replan ──► planner
                                                                                └─► human_review
                                                                                        ├─► synthesizer → END
                                                                                        └─► planner (refined query)
"""
from langgraph.graph import StateGraph, END

from .state import AgentState
from .agents.query_rewriter import query_rewriter_node
from .agents.planner        import planner_node
from .agents.executor       import executor_node
from .agents.reasoner       import reasoner_node
from .agents.synthesizer    import synthesizer_node
from .agents.replan         import replan_node
from .agents.human_review   import human_review_node


def _route_planner(state: AgentState) -> str:
    if state.get("strategy") == "OUT_OF_SCOPE":
        return "synthesizer"
    return "executor"


def _route_reasoner(state: AgentState) -> str:
    decision = state.get("reasoner_decision", "retry")
    if decision == "sufficient":
        return "synthesizer"
    if decision == "needs_human":
        return "human_review"
    return "replan"


def _route_human_review(state: AgentState) -> str:
    decision = state.get("reasoner_decision", "retry")
    if decision == "sufficient":
        return "synthesizer"
    return "planner"


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)

    g.add_node("query_rewriter", query_rewriter_node)
    g.add_node("planner",        planner_node)
    g.add_node("executor",       executor_node)
    g.add_node("reasoner",       reasoner_node)
    g.add_node("synthesizer",    synthesizer_node)
    g.add_node("replan",         replan_node)
    g.add_node("human_review",   human_review_node)

    g.set_entry_point("query_rewriter")
    g.add_edge("query_rewriter", "planner")
    g.add_edge("executor",       "reasoner")
    g.add_edge("replan",         "planner")
    g.add_edge("synthesizer",    END)

    g.add_conditional_edges(
        "planner",
        _route_planner,
        {"executor": "executor", "synthesizer": "synthesizer"},
    )
    g.add_conditional_edges(
        "reasoner",
        _route_reasoner,
        {"synthesizer": "synthesizer", "replan": "replan", "human_review": "human_review"},
    )
    g.add_conditional_edges(
        "human_review",
        _route_human_review,
        {"synthesizer": "synthesizer", "planner": "planner"},
    )

    return g.compile(checkpointer=checkpointer)


graph = build_graph()
