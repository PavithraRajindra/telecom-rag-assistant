# Telecom RAG Assistant

An agentic Retrieval-Augmented Generation (RAG) system that answers telecom
networking questions (LTE handover, 5G architecture, network slicing, QoS)
grounded in a document knowledge base, with source citations, a re-ranking
step, a calculator tool, and a quantitative evaluation harness.

Built as a portfolio project targeting Generative AI / RAG engineering
roles — every component below maps to a specific line in a typical GenAI
job description.

## Architecture

```mermaid
flowchart LR
    A[data/*.txt, *.pdf] -->|chunk| B[RecursiveCharacterTextSplitter]
    B -->|embed| C[sentence-transformers]
    C --> D[(FAISS index)]

    E[User query] --> F{Agent<br/>Gemini + tool calling}
    F -->|calls| G[retrieve_context tool]
    G -->|similarity search top-k| D
    G -->|cross-encoder rerank top-n| H[Re-ranked chunks]
    H --> F
    F -->|calls if numeric| I[calculator tool]
    F --> J[Answer + cited sources]

    K[FastAPI /query] --> F
    L[eval/evaluate.py] -->|latency, relevance,<br/>groundedness| F
```

The agent decides **when** to retrieve or calculate rather than following a
fixed retrieve-then-generate pipeline — this is the "agentic RAG" pattern,
distinct from a static RAG chain.

## What this project demonstrates

| Component | File(s) | Maps to |
|---|---|---|
| Chunking strategy | `src/ingest.py` | Document chunking |
| Embedding generation | `src/ingest.py` | Local, free, sentence-transformers |
| Vector database | `src/retriever.py` | FAISS |
| Retrieval + re-ranking | `src/retriever.py`, `src/reranker.py` | Cross-encoder re-rank |
| LLM orchestration | `src/agent.py` | LangChain (`create_agent`) |
| Agentic tool-calling | `src/agent.py` | Retrieval-as-tool + calculator |
| Backend API | `src/api.py` | FastAPI |
| Evaluation framework | `eval/` | Relevance, groundedness, latency |
| Containerization | `Dockerfile` | Docker |

## Project structure

```
telecom-rag-assistant/
├── data/                    # Source documents (swap in your own .txt/.pdf)
├── src/
│   ├── config.py            # All tunables, loaded from .env
│   ├── ingest.py            # Chunk -> embed -> FAISS index
│   ├── retriever.py         # Similarity search + rerank
│   ├── reranker.py          # Cross-encoder re-ranking
│   ├── agent.py             # Agentic RAG core (LangChain + Gemini)
│   └── api.py                # FastAPI endpoints
├── eval/
│   ├── questions.json       # Test questions (seeded, out-of-scope, numeric)
│   └── evaluate.py          # Scoring: relevance, groundedness, latency
├── chat.py                  # CLI for quick manual testing
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

## Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/<your-username>/telecom-rag-assistant.git
cd telecom-rag-assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get a free Gemini API key

Get one at [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey),
then:

```bash
cp .env.example .env
# edit .env and paste your key into GOOGLE_API_KEY
```

### 3. Build the vector index

```bash
python -m src.ingest
```

This downloads the embedding model (first run only, ~90MB) and builds
`vectorstore/faiss_index/` from everything in `data/`. Re-run this any time
you add or change documents.

### 4. Try it from the command line

```bash
python chat.py
```

```
> What is the difference between X2-based and S1-based handover?
```

### 5. Run the API

```bash
uvicorn src.api:app --reload
```

Test it:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the three standard 5G network slice types?"}'
```

Interactive docs at `http://127.0.0.1:8000/docs`.

### 6. Run the evaluation harness

```bash
python -m eval.evaluate
```

This runs every question in `eval/questions.json` against the live agent
and prints a pass/fail table plus average latency, then writes full results
to `eval/results.json`. It checks three things: does the answer contain the
expected facts (**relevance**), does the agent correctly refuse out-of-scope
questions instead of making something up (**groundedness**), and how long
each answer took (**latency**).

### 7. Run with Docker (optional)

```bash
docker build -t telecom-rag-assistant .
docker run -p 8000:8000 --env-file .env telecom-rag-assistant
```

## Using your own documents

Swap the sample files in `data/` for your own `.txt` or `.pdf` documents
(course notes, product manuals, your own domain of choice), then re-run
`python -m src.ingest`. Nothing else needs to change — the pipeline and
agent are domain-agnostic; only `SYSTEM_PROMPT` in `src/agent.py` mentions
"telecom networking assistant" and is worth editing to match your new domain.

## Pushing this to GitHub

```bash
cd telecom-rag-assistant
git init
git add .
git commit -m "Initial commit: agentic RAG assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/telecom-rag-assistant.git
git push -u origin main
```

`.env` and `vectorstore/` are already in `.gitignore` — your API key and the
generated index will not be committed. On a fresh clone, anyone (including
recruiters browsing your repo) can run steps 1–3 to regenerate the index
locally.

Then, on GitHub: add a repo description, add the topics `rag`
`langchain` `fastapi` `llm` `gemini` `vector-search`, and paste a couple of
example `chat.py` transcripts or your `eval/results.json` summary into the
repo's About/README so a visitor doesn't have to run it to see it works.

## Known limitations (worth stating honestly if asked in an interview)

- **Evaluation is keyword-based, not an LLM judge.** It's fast and free,
  but a true faithfulness/relevance score would use a second LLM call (or a
  framework like RAGAS) to grade each answer. Noted as a natural next step.
- **Single-node FAISS, not a managed vector DB.** Fine for a few hundred
  documents; a production system with millions of chunks would use
  Pinecone, Weaviate, or pgvector for horizontal scaling and metadata
  filtering.
- **No conversation memory.** Each query is independent. Adding multi-turn
  memory would mean passing prior `messages` back into `agent.invoke(...)`.
- **Model names move fast.** `GEMINI_MODEL` in `.env` defaults to
  `gemini-3.1-flash-lite` (stable, free-tier, as of late 2026). Check
  [ai.google.dev/gemini-api/docs/models](https://ai.google.dev/gemini-api/docs/models)
  if it stops working — Google deprecates models on a few months' notice.

## Suggested resume bullet

> Built an agentic RAG assistant (Python, LangChain, FastAPI, FAISS) with
> chunking, embedding generation, retrieval, and cross-encoder re-ranking;
> gave the agent tool-calling access to retrieval and a calculator; and
> built an evaluation harness scoring relevance, groundedness, and latency
> across a test question set. Containerized with Docker.

## License

MIT — see [LICENSE](LICENSE).
