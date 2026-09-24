"""Agentic RAG: an LLM agent that decides when to retrieve context or run a
calculation, rather than a fixed retrieve-then-generate pipeline.

Built on langchain.agents.create_agent (the current LangChain 1.0+ agent
API as of late 2026). If a fresh `pip install` pulls a newer LangChain
release and this import path has moved again, check the migration notes at
https://docs.langchain.com for the current equivalent.
"""
import time

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from src import retriever
from src.config import GEMINI_MODEL, GOOGLE_API_KEY

SYSTEM_PROMPT = """You are a telecom networking assistant.

Rules:
- Always call retrieve_context before answering a factual question about
  telecom concepts, protocols, or procedures.
- Answer using ONLY the information returned by retrieve_context. If it does
  not contain the answer, say you don't know instead of guessing.
- Use the calculator tool for any arithmetic (e.g. throughput, load, or
  capacity estimates) instead of computing it yourself.
- When you answer from retrieved context, cite the source file name(s) at
  the end in the form: (source: filename.txt)
"""


@tool
def retrieve_context(query: str) -> str:
    """Search the knowledge base for passages relevant to the query.
    Call this for any factual question about the ingested documents."""
    docs = retriever.search(query)
    if not docs:
        return "No relevant context found in the knowledge base."
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"[source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '1200 * 15 / 1000'.
    Use this for numeric estimates like total throughput or capacity.
    Only pass digits and + - * / ( ) . characters."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Error: expression contains disallowed characters."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307 - inputs are character-filtered above
    except Exception as exc:  # noqa: BLE001 - surface any eval error to the agent
        return f"Error evaluating expression: {exc}"


_agent = None


def _build_agent():
    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your "
            "Gemini API key (https://aistudio.google.com/app/apikey)."
        )
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, google_api_key=GOOGLE_API_KEY, temperature=0)
    return create_agent(
        model=llm,
        tools=[retrieve_context, calculator],
        system_prompt=SYSTEM_PROMPT,
    )


def get_agent():
    global _agent
    if _agent is None:
        _agent = _build_agent()
    return _agent


def answer_question(query: str) -> dict:
    """Run the agent on a question. Returns answer, sources used, and latency."""
    agent = get_agent()

    start = time.perf_counter()
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    final_message = result["messages"][-1]
    answer = final_message.content

    sources = set()
    for msg in result["messages"]:
        if getattr(msg, "name", None) == "retrieve_context":
            for line in str(msg.content).splitlines():
                if line.startswith("[source:"):
                    sources.add(line.strip("[]").replace("source: ", "").strip())

    return {"answer": answer, "sources": sorted(sources), "latency_ms": latency_ms}
