from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from sentence_transformers import CrossEncoder

from . import config

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)


def load_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(config.VECTORSTORE_DIR),
        embedding_function=embeddings,
    )


def retrieve(query: str, vectorstore: Chroma, top_k: int = None) -> list[dict]:
    """
    Two-stage retrieval:
      Stage 1 — MMR: fetch diverse candidates from ChromaDB.
      Stage 2 — CrossEncoder rerank: score each (query, chunk) pair.

    Returns list of dicts with keys:
      text, score, source, title, type, page
    """
    top_k  = top_k or config.TOP_K
    fetch_k = max(top_k * 2, 20)

    candidates = vectorstore.max_marginal_relevance_search(
        query, k=fetch_k, fetch_k=fetch_k * 2
    )

    seen: set[str] = set()
    unique = []
    for doc in candidates:
        key = doc.page_content.strip()
        if key not in seen:
            seen.add(key)
            unique.append(doc)

    pairs  = [(query, doc.page_content) for doc in unique]
    scores = _cross_encoder.predict(pairs)
    ranked = sorted(zip(scores, unique), key=lambda x: x[0], reverse=True)

    return [
        {
            "text":   doc.page_content,
            "score":  float(score),
            "source": doc.metadata.get("source", "unknown"),
            "title":  doc.metadata.get("title",  ""),
            "type":   doc.metadata.get("type",   "unknown"),
            "page":   doc.metadata.get("page",   ""),
        }
        for score, doc in ranked[:top_k]
    ]
