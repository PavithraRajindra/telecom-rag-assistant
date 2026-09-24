"""Load the FAISS index and run retrieval + re-ranking."""
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import EMBEDDING_MODEL, INDEX_DIR, RERANK_TOP_N, RETRIEVAL_TOP_K
from src.reranker import rerank

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        if not INDEX_DIR.exists():
            raise FileNotFoundError(
                f"No index found at {INDEX_DIR}. Run `python -m src.ingest` first."
            )
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        # allow_dangerous_deserialization: safe here because we only ever load
        # an index this same project built locally, never a third-party file.
        _vectorstore = FAISS.load_local(
            str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )
    return _vectorstore


def search(query: str, top_k: int = RETRIEVAL_TOP_K, top_n: int = RERANK_TOP_N):
    """Return the top_n re-ranked chunks for a query.

    top_k candidates come from FAISS similarity search; they're then
    re-ranked by the cross-encoder and truncated to top_n.
    """
    vectorstore = _get_vectorstore()
    candidates = vectorstore.similarity_search(query, k=top_k)
    return rerank(query, candidates, top_n=top_n)
