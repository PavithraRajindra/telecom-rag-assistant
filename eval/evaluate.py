"""Lightweight evaluation harness: relevance/groundedness + latency.

Run with:  python -m eval.evaluate

This is a heuristic, keyword-based evaluator, not an LLM-as-judge — cheap,
fast, and dependency-free, which is the right trade-off for a small demo
knowledge base. For a larger or production system, swap `keyword_hit` for
an LLM-graded relevance/faithfulness check (e.g. RAGAS) and note that as a
deliberate extension in your writeup.
"""
import json
from pathlib import Path

from src.agent import answer_question

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
RESULTS_PATH = Path(__file__).parent / "results.json"

UNKNOWN_PHRASES = ["don't know", "do not know", "no relevant", "not available", "cannot find", "unable to find"]


def keyword_hit(text: str, keywords: list) -> bool:
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def run_eval():
    questions = json.loads(QUESTIONS_PATH.read_text())
    results = []

    for item in questions:
        q = item["question"]
        expected_keywords = item.get("expected_keywords", [])
        should_be_unanswerable = item.get("unanswerable", False)

        out = answer_question(q)
        answer = out["answer"]

        if should_be_unanswerable:
            # Correct behavior here is refusing to answer, not hallucinating.
            passed = any(phrase in answer.lower() for phrase in UNKNOWN_PHRASES)
        else:
            passed = keyword_hit(answer, expected_keywords) if expected_keywords else bool(out["sources"])

        results.append(
            {
                "question": q,
                "answer": answer,
                "sources": out["sources"],
                "latency_ms": out["latency_ms"],
                "passed": passed,
            }
        )
        print(f"[{'PASS' if passed else 'FAIL'}] ({out['latency_ms']} ms) {q}")

    n = len(results)
    passed_count = sum(r["passed"] for r in results)
    avg_latency = round(sum(r["latency_ms"] for r in results) / n, 1) if n else 0

    print("\n--- Summary ---")
    print(f"Pass rate (relevance + groundedness): {passed_count}/{n} ({100 * passed_count / n:.0f}%)")
    print(f"Average latency: {avg_latency} ms")

    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Full results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    run_eval()
