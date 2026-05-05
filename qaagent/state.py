"""Shared state passed between all LangGraph nodes."""
from typing import TypedDict


class AgentState(TypedDict):
    # ── input ──────────────────────────────────────────────────────────
    query: str                      # original user query (never mutated)
    resolved_query: str             # coreference-resolved rewrite of query (set by query_rewriter)
    chat_history: list[str]         # prior Q&A turns

    # ── runtime thresholds (set once from CLI flags at startup) ────────
    sufficiency_threshold: float
    min_coverage: float
    human_threshold: float
    top_k: int

    # ── planner output ─────────────────────────────────────────────────
    strategy: str                   # "RAG_ANSWER" | "COMPARATIVE" | "OUT_OF_SCOPE"
    search_queries: list[str]       # expanded queries for ChromaDB
    out_of_scope_note: str          # pre-built disclaimer for OUT_OF_SCOPE parts

    # ── executor output ────────────────────────────────────────────────
    retrieved_chunks: list[dict]    # chunks with score + source metadata
    hop_count: int

    # ── reasoner output ────────────────────────────────────────────────
    reasoner_decision: str          # "sufficient" | "retry" | "needs_human"
    top_score: float
    coverage: float

    # ── synthesizer output ─────────────────────────────────────────────
    final_answer: str
    sources_used: list[str]         # deduplicated source list for display

    # ── observability ──────────────────────────────────────────────────
    llm_calls: int
