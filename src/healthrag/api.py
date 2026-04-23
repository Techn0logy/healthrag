"""
FastAPI service exposing the RAG pipeline.

Endpoints:
  GET  /health        liveness
  POST /query         run a question through retrieval + Claude

The index is built once at startup from the data/ directory. For a real
deployment you'd swap this for a persistent vector store and a background
indexing job, but for a starter we optimize for clarity.
"""

import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .audit import log_query
from .chunking import chunk_fhir_bundle, chunk_policy_document
from .llm import LLMClient, DEFAULT_MODEL
from .retrieval import Retriever, format_context_block

DATA_ROOT = Path(os.getenv("HEALTHRAG_DATA", "./data"))
INDEX_CACHE = Path(os.getenv("HEALTHRAG_INDEX", "./index.pkl"))

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = Retriever()

    if INDEX_CACHE.exists():
        retriever.load(INDEX_CACHE)
    else:
        chunks = []
        fhir_dir = DATA_ROOT / "sample_fhir"
        policy_dir = DATA_ROOT / "sample_policy"

        if fhir_dir.exists():
            for p in sorted(fhir_dir.glob("*.json")):
                chunks.extend(chunk_fhir_bundle(p))
        if policy_dir.exists():
            for p in sorted(policy_dir.glob("*.txt")):
                chunks.extend(chunk_policy_document(p))

        if not chunks:
            raise RuntimeError(
                f"No documents found under {DATA_ROOT}. "
                f"Run scripts/ingest_sample_data.py first."
            )

        retriever.build(chunks)
        retriever.save(INDEX_CACHE)

    state["retriever"] = retriever
    state["llm"] = LLMClient()
    yield
    state.clear()


app = FastAPI(
    title="Healthcare RAG Starter",
    description="Citation-aware RAG over FHIR clinical data and CMS policy documents.",
    version="0.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    user_id: str = Field(..., description="Caller-supplied user identifier for audit trail")
    source_filter: Optional[str] = Field(
        None,
        description="Optional: 'fhir' or 'policy' to restrict retrieval to one corpus",
    )
    k: int = Field(6, ge=1, le=20)


class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    source_type: str
    score: float


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[Citation]
    model: str
    latency_ms: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": len(state["retriever"].chunks)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if req.source_filter and req.source_filter not in ("fhir", "policy"):
        raise HTTPException(400, "source_filter must be 'fhir' or 'policy' if provided")

    start = time.perf_counter()

    retriever: Retriever = state["retriever"]
    llm: LLMClient = state["llm"]

    results = retriever.search(req.question, k=req.k, source_filter=req.source_filter)
    if not results:
        raise HTTPException(404, "No matching content in the index")

    context_block = format_context_block(results)
    answer = llm.answer(req.question, context_block)

    # Extract which chunks the model actually cited, not just what we retrieved.
    # Citation format in the prompt is [doc_id: chunk_id].
    cited = set(re.findall(r"\[([^\[\]:]+):\s*([^\[\]]+)\]", answer))
    cited_chunks = [(d.strip(), c.strip()) for d, c in cited]

    latency_ms = int((time.perf_counter() - start) * 1000)

    request_id = log_query(
        user_id=req.user_id,
        question=req.question,
        cited_chunks=cited_chunks,
        model=llm.model,
        latency_ms=latency_ms,
    )

    # Surface the full retrieval set (not just what was cited) so the caller
    # can audit retrieval quality independently from generation quality.
    citations = [
        Citation(
            doc_id=r.chunk.doc_id,
            chunk_id=r.chunk.chunk_id,
            source_type=r.chunk.source_type,
            score=r.score,
        )
        for r in results
    ]

    return QueryResponse(
        request_id=request_id,
        answer=answer,
        citations=citations,
        model=llm.model,
        latency_ms=latency_ms,
    )
