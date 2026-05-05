"""
Reasoner — pure Python, zero LLM calls.

Decisions:
  sufficient  — scores good enough → synthesizer
  retry       — borderline, one retry allowed
  needs_human — too low after max hops → human review
"""
from ..logging_config import get_logger
from ..state import AgentState
from .. import config

log = get_logger("reasoner")


def reasoner_node(state: AgentState) -> dict:
    chunks    = state.get("retrieved_chunks", [])
    hop_count = state.get("hop_count", 0)

    suf_threshold   = state.get("sufficiency_threshold") or config.SUFFICIENCY_THRESHOLD
    min_coverage    = state.get("min_coverage")          or config.MIN_COVERAGE
    human_threshold = state.get("human_threshold")       or config.HUMAN_THRESHOLD

    if not chunks:
        log.info("Reasoner: no chunks → needs_human")
        return {"reasoner_decision": "needs_human", "top_score": 0.0, "coverage": 0.0}

    scores    = [float(c.get("score", 0.0)) for c in chunks]
    top_score = max(scores)
    coverage  = sum(1 for s in scores if s > 0.5) / len(scores)

    log.info("Reasoner: top_score=%.3f  coverage=%.2f  hop=%d", top_score, coverage, hop_count)

    if top_score >= suf_threshold and coverage >= min_coverage:
        decision = "sufficient"
    elif hop_count >= config.MAX_HOPS or top_score < human_threshold:
        decision = "needs_human"
    else:
        decision = "retry"

    log.info("Reasoner decision: %s", decision)
    return {"reasoner_decision": decision, "top_score": top_score, "coverage": coverage}
