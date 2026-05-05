"""
Executor — direct ChromaDB + CrossEncoder retrieval, zero LLM calls.

For RAG_ANSWER  : single retrieval query.
For COMPARATIVE : one retrieval per entity, results merged and deduplicated.
"""
import asyncio
from functools import partial

from ..logging_config import get_logger
from ..retriever import load_vectorstore, retrieve
from ..state import AgentState

log = get_logger("executor")

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        log.info("Loading vectorstore...")
        _vectorstore = load_vectorstore()
    return _vectorstore


def _run_retrieve(query: str, top_k: int) -> list[dict]:
    return retrieve(query, _vectorstore, top_k=top_k)


async def executor_node(state: AgentState) -> dict:
    queries   = state.get("search_queries", [])
    top_k     = state.get("top_k", 10)
    hop_count = state.get("hop_count", 0)

    if not queries:
        log.warning("Executor called with no search_queries")
        return {"retrieved_chunks": [], "hop_count": hop_count + 1}

    _get_vectorstore()
    loop = asyncio.get_event_loop()

    if len(queries) == 1:
        log.info("Executor: single query %r  top_k=%d", queries[0], top_k)
        chunks = await loop.run_in_executor(
            None, partial(_run_retrieve, queries[0], top_k)
        )
    else:
        log.info("Executor: parallel queries %s  top_k=%d", queries, top_k)
        tasks = [
            loop.run_in_executor(None, partial(_run_retrieve, q, top_k))
            for q in queries
        ]
        results = await asyncio.gather(*tasks)

        seen: dict[str, dict] = {}
        for batch in results:
            for chunk in batch:
                key = chunk["text"].strip()
                if key not in seen or chunk["score"] > seen[key]["score"]:
                    seen[key] = chunk
        chunks = sorted(seen.values(), key=lambda c: c["score"], reverse=True)[:top_k]

    log.info("Executor: %d chunks returned (hop %d)", len(chunks), hop_count + 1)
    return {"retrieved_chunks": chunks, "hop_count": hop_count + 1}
