"""
Minimal in-memory vector index.

Uses sentence-transformers (all-MiniLM-L6-v2) for local embeddings. No
external API calls for retrieval, which keeps latency low and makes it
trivial to run in an air-gapped environment (relevant for HIPAA-sensitive
deployments where leaving the network perimeter needs a BAA).

For production scale, swap this for pgvector, Qdrant, or Pinecone. The
Retriever interface stays the same.
"""

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from .chunking import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name)
        self.chunks: list[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list")
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.embeddings = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=True
        )

    def search(
        self,
        query: str,
        k: int = 6,
        source_filter: Optional[str] = None,
    ) -> list[RetrievalResult]:
        if self.embeddings is None:
            raise RuntimeError("Index not built. Call build() first.")

        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        # Cosine similarity since vectors are normalized.
        scores = self.embeddings @ q_emb

        # Apply optional source type filter.
        candidate_idx = np.arange(len(self.chunks))
        if source_filter:
            candidate_idx = np.array(
                [i for i, c in enumerate(self.chunks) if c.source_type == source_filter]
            )
            if candidate_idx.size == 0:
                return []
            scores = scores[candidate_idx]

        top = np.argsort(-scores)[:k]
        return [
            RetrievalResult(chunk=self.chunks[candidate_idx[i]], score=float(scores[i]))
            for i in top
        ]

    def save(self, path: Path) -> None:
        payload = {"chunks": self.chunks, "embeddings": self.embeddings}
        path.write_bytes(pickle.dumps(payload))

    def load(self, path: Path) -> None:
        payload = pickle.loads(path.read_bytes())
        self.chunks = payload["chunks"]
        self.embeddings = payload["embeddings"]


def format_context_block(results: list[RetrievalResult]) -> str:
    """
    Render retrieved chunks in a format the LLM can cite cleanly.
    Each block leads with its [doc_id: chunk_id] tag so the model can echo it.
    """
    blocks = []
    for r in results:
        header = f"{r.chunk.citation} (source: {r.chunk.source_type}, score: {r.score:.3f})"
        blocks.append(f"{header}\n{r.chunk.text}")
    return "\n\n---\n\n".join(blocks)
