"""
Synthesizer — single Ollama LLM call.
Uses COMPARATIVE_PROMPT for comparison queries, SYNTHESIZER_PROMPT otherwise.
"""
import time

from langchain_ollama import ChatOllama

from .. import config
from .prompts import SYNTHESIZER_PROMPT, COMPARATIVE_PROMPT
from ..logging_config import get_logger
from ..state import AgentState

log = get_logger("synthesizer")
_llm = ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_BASE_URL, timeout=120)

_MAX_CONTEXT_CHARS = 4000
_TOP_CHUNKS        = 5


def _build_context(chunks: list[dict]) -> str:
    positive = [c for c in chunks if c.get("score", 0.0) > 0]
    to_use   = positive[:_TOP_CHUNKS] if positive else chunks[:_TOP_CHUNKS]

    parts, total = [], 0
    for c in to_use:
        src   = c.get("source", "unknown")
        page  = c.get("page", "")
        text  = c.get("text", "").strip()
        loc   = f" p.{page}" if page else ""
        entry = f"[{src}{loc}]\n{text}"
        if total + len(entry) > _MAX_CONTEXT_CHARS:
            break
        parts.append(entry)
        total += len(entry)
    return "\n\n".join(parts)


def _build_sources(chunks: list[dict]) -> list[str]:
    seen, sources = set(), []
    for c in chunks[:_TOP_CHUNKS]:
        if c.get("score", 0.0) <= 0:
            continue
        src   = c.get("source", "unknown")
        page  = c.get("page", "")
        ctype = c.get("type", "")
        label = src
        if page:
            label += f" (page {page})"
        if ctype == "transcript":
            label += " [video transcript]"
        elif ctype == "paper":
            label += " [research paper]"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def _build_history_section(chat_history: list[str]) -> str:
    if not chat_history:
        return ""
    recent = chat_history[-2:]
    return "Previous conversation:\n" + "\n".join(recent) + "\n\n"


async def synthesizer_node(state: AgentState) -> dict:
    if state.get("final_answer"):
        return {}

    chunks    = state.get("retrieved_chunks", [])
    history   = state.get("chat_history", [])
    llm_calls = state.get("llm_calls", 0)
    oos_note  = state.get("out_of_scope_note", "")

    if not chunks:
        answer = oos_note or "No relevant information found in the knowledge base."
        return {"final_answer": answer, "sources_used": [], "chat_history": history}

    context         = _build_context(chunks)
    history_section = _build_history_section(history)
    effective_query = state.get("resolved_query") or state["query"]
    template        = COMPARATIVE_PROMPT if state.get("strategy") == "COMPARATIVE" else SYNTHESIZER_PROMPT
    prompt          = template.format(
        chat_history_section = history_section,
        context              = context,
        query                = effective_query,
    )

    t0 = time.monotonic()
    try:
        response  = await _llm.ainvoke(prompt)
        elapsed   = time.monotonic() - t0
        answer    = response.content.strip()
        llm_calls += 1
        log.info("Synthesized in %.2fs (%d chunks)", elapsed, len(chunks[:_TOP_CHUNKS]))
    except Exception as e:
        log.error("LLM error: %s", e)
        answer = f"Synthesis failed: {e}"

    if oos_note:
        answer = f"{oos_note}\n\n{answer}"

    sources = _build_sources(chunks)
    turn    = f"Q: {state['query']}\nA: {answer}"

    return {
        "final_answer": answer,
        "sources_used": sources,
        "llm_calls":    llm_calls,
        "chat_history": history + [turn],
    }
