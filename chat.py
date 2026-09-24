"""Interactive CLI for testing the RAG agent without spinning up the API.

Run with:  python chat.py
"""
from src.agent import answer_question


def main():
    print("Telecom RAG Assistant — type 'exit' to quit.\n")
    while True:
        query = input("> ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        result = answer_question(query)
        print(f"\n{result['answer']}\n")
        if result["sources"]:
            print(f"Sources: {', '.join(result['sources'])}")
        print(f"Latency: {result['latency_ms']} ms\n")


if __name__ == "__main__":
    main()
