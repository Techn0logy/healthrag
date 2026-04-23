"""
CLI query tool for quick local testing without standing up the API.

Usage:
    python scripts/ask.py "What medications is Jane Doe currently taking?"
    python scripts/ask.py "What are the timeframes for Part D prior authorization?"
    python scripts/ask.py --source policy "Can AWVs be delivered via telehealth?"
"""

import argparse
import time
from pathlib import Path

from healthrag.llm import LLMClient
from healthrag.retrieval import Retriever, format_context_block

INDEX_PATH = Path("./index.pkl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=str)
    parser.add_argument("--source", choices=["fhir", "policy"], default=None)
    parser.add_argument("--k", type=int, default=6)
    args = parser.parse_args()

    if not INDEX_PATH.exists():
        raise SystemExit("Index not found. Run: python scripts/build_index.py")

    retriever = Retriever()
    retriever.load(INDEX_PATH)

    start = time.perf_counter()
    results = retriever.search(args.question, k=args.k, source_filter=args.source)
    context = format_context_block(results)

    llm = LLMClient()
    answer = llm.answer(args.question, context)
    elapsed = int((time.perf_counter() - start) * 1000)

    print("\n=== ANSWER ===\n")
    print(answer)
    print(f"\n=== METADATA ===")
    print(f"Retrieved {len(results)} chunks, latency {elapsed}ms, model {llm.model}")
    print("\nTop retrievals:")
    for r in results:
        print(f"  {r.chunk.citation} score={r.score:.3f} ({r.chunk.source_type})")


if __name__ == "__main__":
    main()
