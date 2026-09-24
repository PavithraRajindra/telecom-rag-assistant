"""Cross-encoder re-ranking for retrieved chunks.

Vector similarity search is fast but approximate. A cross-encoder scores the
(query, chunk) pair directly, which is slower but noticeably more accurate,
so we use it to re-order a small candidate set before it reaches the LLM.
"""
from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = CrossEncoder(RERANKER_MODEL)
    return _model


def rerank(query: str, documents: list, top_n: int) -> list:
    """Re-rank LangChain Document objects by relevance to the query.

    Returns the top_n documents, most relevant first.
    """
    if not documents:
        return []
    model = _get_model()
    pairs = [(query, doc.page_content) for doc in documents]
    scores = model.predict(pairs)
    scored = sorted(zip(documents, scores), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, _score in scored[:top_n]]
