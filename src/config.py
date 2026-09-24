"""Central configuration for the RAG assistant.

All values can be overridden via environment variables / a .env file
(see .env.example) so the pipeline can be tuned without touching code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "vectorstore" / "faiss_index"

# --- Models -----------------------------------------------------------
# Embedding + reranker run fully locally (no API key, no per-call cost).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Generation uses the Gemini API (free tier). gemini-3.1-flash-lite is the
# current stable, free-tier Gemini 3 model as of late 2026 — check
# https://ai.google.dev/gemini-api/docs/models before relying on this long
# term, Google's model lineup changes every few months.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# --- Chunking -----------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

# --- Retrieval ------------------------------------------------------------
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 8))   # candidates before rerank
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", 3))         # chunks passed to the LLM
