"""Healthcare RAG Starter: local-first, citation-aware retrieval over FHIR and policy docs."""

from .chunking import Chunk, chunk_fhir_bundle, chunk_policy_document
from .retrieval import Retriever, RetrievalResult, format_context_block
from .llm import LLMClient
from .audit import log_query

__all__ = [
    "Chunk",
    "chunk_fhir_bundle",
    "chunk_policy_document",
    "Retriever",
    "RetrievalResult",
    "format_context_block",
    "LLMClient",
    "log_query",
]

__version__ = "0.1.0"
