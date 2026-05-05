"""
Query Rewriter — resolves follow-up questions into self-contained queries.

Only fires an LLM call when chat_history is non-empty AND the query contains
reference words (it, its, that, this, etc.). Free passthrough otherwise.
"""
import re

from langchain_ollama import ChatOllama

from .. import config
from .prompts import QUERY_REWRITER_PROMPT
from ..logging_config import get_logger
from ..state import AgentState

log = get_logger("query_rewriter")
_llm = ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_BASE_URL, timeout=60)

_REFERENCE_WORDS = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|the same|such|he|she|his|her)\b",
    re.IGNORECASE,
)


async def query_rewriter_node(state: AgentState) -> dict:
    query   = state["query"].strip()
    history = state.get("chat_history", [])

    if not history or not _REFERENCE_WORDS.search(query):
        log.info("No rewrite needed — passthrough: %r", query)
        return {"resolved_query": query}

    history_text = "\n".join(history[-4:])
    prompt = QUERY_REWRITER_PROMPT.format(chat_history=history_text, query=query)

    try:
        response  = await _llm.ainvoke(prompt)
        rewritten = response.content.strip().strip('"').strip("'")
        if not rewritten:
            rewritten = query
    except Exception as e:
        log.warning("Rewriter LLM error (%s) — using original query", e)
        rewritten = query

    if rewritten != query:
        log.info("Rewritten: %r → %r", query, rewritten)
    else:
        log.info("Query unchanged: %r", query)

    return {"resolved_query": rewritten}
