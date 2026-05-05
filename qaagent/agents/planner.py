"""
Planner — pure Python, zero LLM calls.

Responsibilities:
  1. Parse query structure (simple / comparative / multi-part)
  2. Extract entities/parts
  3. Domain keyword check → classify as RAG_ANSWER | COMPARATIVE | OUT_OF_SCOPE
  4. Expand search terms for better CrossEncoder matching
  5. Build immediate disclaimer for OUT_OF_SCOPE parts
"""
import re
from ..logging_config import get_logger
from ..state import AgentState

log = get_logger("planner")

_DOMAIN_KEYWORDS: set[str] = {
    "rag", "retrieval", "augmented", "generation", "retrieved", "retrieve",
    "vector", "embedding", "embeddings", "semantic", "similarity", "dense",
    "sparse", "index", "indexing", "chunk", "chunking",
    "transformer", "attention", "self-attention", "bert", "gpt", "llm",
    "language", "model", "mistral", "llama", "claude", "gemini", "palm",
    "neural", "network", "deep", "learning", "encoder", "decoder",
    "fine-tuning", "finetuning", "fine", "tuning", "training", "inference",
    "prompt", "prompting", "chain-of-thought", "cot", "few-shot", "zero-shot",
    "in-context", "instruction", "alignment", "rlhf",
    "raptor", "self-rag", "hyde", "rerank", "reranking", "cross-encoder",
    "bi-encoder", "colbert", "dpr", "bm25", "mmr",
    "machine", "classification", "regression", "gradient", "loss",
    "backpropagation", "dataset", "benchmark", "evaluation", "accuracy",
    "hallucination", "grounding", "context", "knowledge", "base",
    "arxiv", "paper", "research", "study", "survey", "published",
    "algorithm", "architecture", "framework", "approach", "method",
}

_EXPANSIONS: dict[str, str] = {
    "rag":      "rag retrieval augmented generation",
    "raptor":   "raptor recursive abstractive processing tree retrieval",
    "self-rag": "self-rag self-reflective retrieval augmented generation",
    "hyde":     "hyde hypothetical document embeddings retrieval",
    "bert":     "bert bidirectional encoder representations transformers",
    "gpt":      "gpt generative pre-trained transformer language model",
    "llm":      "llm large language model",
    "mmr":      "mmr maximum marginal relevance diversity retrieval",
    "dpr":      "dpr dense passage retrieval",
    "colbert":  "colbert contextualized late interaction bert retrieval",
    "bm25":     "bm25 sparse retrieval term frequency ranking",
}

_COMPARE_PATTERN = re.compile(
    r"^(compare|comparison|difference|contrast|distinguish|versus|vs\.?)\b",
    re.IGNORECASE,
)
_SPLIT_CONNECTORS = re.compile(
    r"\s+(?:vs\.?|versus|and|or|compared?\s+to|against|differ\s+from)\s+",
    re.IGNORECASE,
)
_COMPARE_STRIP = re.compile(
    r"^(compare|comparison\s+between|difference\s+between|"
    r"contrast\s+between|contrast)\s+",
    re.IGNORECASE,
)
_QUESTION_COMPARE = re.compile(
    r"^how\s+(?:does|do|did|would|can|should)\s+(.+?)\s+"
    r"(?:compare[sd]?\s+to|differ\s+from|stack\s+up\s+(?:against|to))\s+(.+?)[\?.]?$",
    re.IGNORECASE,
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z][\w\-]*", text.lower()))


def _in_domain(text: str) -> bool:
    return bool(_tokens(text) & _DOMAIN_KEYWORDS)


def _expand(term: str) -> str:
    key = term.strip().lower()
    return _EXPANSIONS.get(key, term.strip())


def _split_comparative(query: str) -> list[str]:
    m = _QUESTION_COMPARE.match(query)
    if m:
        return [m.group(1).strip(), m.group(2).strip()]
    cleaned = _COMPARE_STRIP.sub("", query).strip()
    parts   = [p.strip() for p in _SPLIT_CONNECTORS.split(cleaned) if p.strip()]
    return parts if len(parts) >= 2 else [query]


def planner_node(state: AgentState) -> dict:
    query = (state.get("resolved_query") or state["query"]).strip()
    log.info("Planning query: %r", query)

    words = _tokens(query)

    is_comparative = bool(
        _COMPARE_PATTERN.match(query)
        or {"vs", "versus", "compare", "comparison", "difference", "contrast"} & words
    )

    if is_comparative:
        parts     = _split_comparative(query)
        in_scope  = [p for p in parts if _in_domain(p)]
        out_scope = [p for p in parts if not _in_domain(p)]

        if out_scope and not in_scope:
            note = (
                f"This agent only answers questions about ML/AI research topics. "
                f"The following parts of your query are outside its knowledge base: "
                f"{', '.join(out_scope)}."
            )
            log.info("Strategy: OUT_OF_SCOPE — all parts outside domain")
            return {"strategy": "OUT_OF_SCOPE", "search_queries": [],
                    "out_of_scope_note": note}

        note = (
            f"Note: '{', '.join(out_scope)}' is outside this agent's knowledge base "
            f"and will not be included in the answer."
        ) if out_scope else ""

        search_queries = [_expand(p) for p in (in_scope if in_scope else parts)]
        log.info("Strategy: COMPARATIVE — queries=%s", search_queries)
        return {"strategy": "COMPARATIVE", "search_queries": search_queries,
                "out_of_scope_note": note}

    if not _in_domain(query):
        note = (
            "This agent only answers questions about ML/AI research topics "
            "(RAG, transformers, LLMs, embeddings, etc.). "
            "Your query does not appear to be within its knowledge base."
        )
        log.info("Strategy: OUT_OF_SCOPE")
        return {"strategy": "OUT_OF_SCOPE", "search_queries": [],
                "out_of_scope_note": note}

    search_queries = [_expand(query)]
    log.info("Strategy: RAG_ANSWER — query=%s", search_queries)
    return {"strategy": "RAG_ANSWER", "search_queries": search_queries,
            "out_of_scope_note": ""}
