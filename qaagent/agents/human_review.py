"""
Human-in-the-loop review node.
Fires when retrieval confidence is too low to answer reliably.
"""
from langgraph.types import interrupt

from .. import config
from ..logging_config import get_logger
from ..state import AgentState

log = get_logger("human_review")


def human_review_node(state: AgentState) -> dict:
    score    = state.get("top_score", 0.0)
    coverage = state.get("coverage", 0.0)
    hops     = state.get("hop_count", 0)

    human_threshold = state.get("human_threshold") or config.HUMAN_THRESHOLD
    hard_floor      = human_threshold * config.HARD_FLOOR_FRACTION

    if hops >= config.MAX_HOPS:
        reason = f"Max hops ({hops}) reached. Best score={score:.3f}, coverage={coverage:.1%}."
    else:
        reason = f"Low retrieval confidence (score={score:.3f}, coverage={coverage:.1%})."

    user_input: str = interrupt({
        "reason":        reason,
        "current_query": state["query"],
        "top_score":     round(score, 3),
        "hard_floor":    round(hard_floor, 3),
        "instruction": (
            "Options:\n"
            "  • Type a refined query to retry\n"
            "  • 'give answer' — answer with what was found (only if score is not too low)\n"
            "  • 'skip'        — abort"
        ),
    })

    user_input = (user_input or "").strip().lower()

    if user_input == "skip":
        log.info("Human chose skip")
        return {
            "final_answer":      "No answer — query skipped by user.",
            "sources_used":      [],
            "reasoner_decision": "sufficient",
        }

    if user_input in ("give answer", "continue"):
        if score < hard_floor:
            log.info("Hard floor triggered: score=%.3f < floor=%.3f", score, hard_floor)
            return {
                "final_answer": (
                    f"Cannot provide an answer — retrieval confidence is too low "
                    f"(score={score:.3f}, minimum required={hard_floor:.3f}). "
                    f"The knowledge base does not contain sufficient information "
                    f"for this query."
                ),
                "sources_used":      [],
                "reasoner_decision": "sufficient",
            }
        log.info("Human chose give answer — score %.3f >= floor %.3f", score, hard_floor)
        return {"reasoner_decision": "sufficient"}

    log.info("Human refined query: %r", user_input)
    return {
        "query":             user_input,
        "retrieved_chunks":  [],
        "hop_count":         0,
        "top_score":         0.0,
        "coverage":          0.0,
        "reasoner_decision": "retry",
    }
