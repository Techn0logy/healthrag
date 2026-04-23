"""
Offline indexer. Run this once (or any time the corpus changes) to build
a persisted vector index. The API will load from index.pkl on startup if
it exists, which keeps cold-start fast.

Usage:
    python scripts/build_index.py
"""

from pathlib import Path

from healthrag.chunking import chunk_fhir_bundle, chunk_policy_document
from healthrag.retrieval import Retriever

DATA_ROOT = Path("./data")
INDEX_PATH = Path("./index.pkl")


def main() -> None:
    chunks = []

    fhir_dir = DATA_ROOT / "sample_fhir"
    if fhir_dir.exists():
        for p in sorted(fhir_dir.glob("*.json")):
            c = chunk_fhir_bundle(p)
            print(f"  FHIR  {p.name}: {len(c)} chunks")
            chunks.extend(c)

    policy_dir = DATA_ROOT / "sample_policy"
    if policy_dir.exists():
        for p in sorted(policy_dir.glob("*.txt")):
            c = chunk_policy_document(p)
            print(f"  POLICY {p.name}: {len(c)} chunks")
            chunks.extend(c)

    if not chunks:
        raise SystemExit(f"No documents found under {DATA_ROOT}")

    print(f"\nBuilding embeddings for {len(chunks)} chunks...")
    retriever = Retriever()
    retriever.build(chunks)
    retriever.save(INDEX_PATH)
    print(f"Index saved to {INDEX_PATH}")


if __name__ == "__main__":
    main()
