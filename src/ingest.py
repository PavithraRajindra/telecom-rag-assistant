"""Build the FAISS vector index from documents in data/.

Run with:  python -m src.ingest
Re-run any time you add, remove, or edit files in data/.
"""
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, EMBEDDING_MODEL, INDEX_DIR


def load_documents():
    """Load every .txt and .pdf file under data/ as LangChain Documents."""
    docs = []
    paths = sorted(p for p in DATA_DIR.glob("**/*") if p.is_file())
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".txt":
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
        elif suffix == ".pdf":
            docs.extend(PyPDFLoader(str(path)).load())
        # Other file types are silently skipped; add loaders here as needed.
    return docs


def build_index():
    docs = load_documents()
    if not docs:
        raise SystemExit(
            f"No .txt or .pdf documents found in {DATA_DIR}. "
            "Add your own source material (or keep the sample telecom notes) and retry."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} document(s) -> split into {len(chunks)} chunk(s) "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")

    print(f"Embedding chunks with '{EMBEDDING_MODEL}' (first run downloads the model)...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"Saved FAISS index to {INDEX_DIR}")


if __name__ == "__main__":
    build_index()
