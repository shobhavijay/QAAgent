"""Replan node — routes back to the planner for another hop."""
from ..state import AgentState


def replan_node(state: AgentState) -> dict:
    hop = state.get("hop_count", 0)
    print(f"  [replan] hop {hop} — score={state.get('top_score', 0.0):.3f} below threshold, retrying...")
    return {"tool_calls": []}
