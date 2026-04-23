"""
Local LLM client via Ollama.

Ollama runs entirely on the host. No API keys, no network egress, no BAA
required. For healthcare workloads this is the default posture.
"""

import os
from typing import Optional

import httpx

DEFAULT_MODEL = os.getenv("HEALTHRAG_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

SYSTEM_PROMPT = """You answer healthcare questions using retrieved context from \
FHIR clinical resources and regulatory policy documents.

Rules:
1. Cite every factual claim as [doc_id: chunk_id]. If the context does not \
support an answer, say so. Do not guess.
2. You are not a clinician. Do not diagnose or recommend treatment.
3. Keep answers scoped to what the user asked.
4. Note effective dates on regulatory answers when available.
"""


class LLMClient:
    def __init__(self, model: Optional[str] = None, host: Optional[str] = None):
        self.model = model or DEFAULT_MODEL
        self.host = host or OLLAMA_HOST

    def answer(self, question: str, context_block: str, max_tokens: int = 1024) -> str:
        prompt = (
            f"Retrieved context:\n\n{context_block}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the retrieved context. Cite claims as [doc_id: chunk_id]."
        )

        response = httpx.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
