"""
Structured audit logging.

HIPAA's Security Rule (45 CFR 164.312(b)) requires audit controls that record
and examine activity in systems containing ePHI. This module writes one JSON
line per query with the fields a compliance team actually wants:

- timestamp, request_id
- user_id (caller's responsibility to supply; don't trust client-supplied values in prod)
- question (full text retained; redact upstream if your threat model requires it)
- cited chunks with their doc_id and chunk_id
- model and latency

This is a starter pattern. Production deployments should ship these to a
tamper-evident store (CloudWatch Logs with an immutable retention policy,
or an append-only audit database) and integrate with the SIEM.
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

AUDIT_LOG_PATH = Path(os.getenv("HEALTHRAG_AUDIT_LOG", "./audit.log"))

_logger = logging.getLogger("healthrag.audit")
_logger.setLevel(logging.INFO)
if not _logger.handlers:
    handler = logging.FileHandler(AUDIT_LOG_PATH)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)


def log_query(
    user_id: str,
    question: str,
    cited_chunks: list[tuple[str, str]],
    model: str,
    latency_ms: int,
    request_id: Optional[str] = None,
) -> str:
    """
    Emit one audit record. Returns the request_id so the caller can surface it
    to the user (useful for support and for evidentiary traceability).
    """
    rid = request_id or str(uuid.uuid4())
    record = {
        "request_id": rid,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "question": question,
        "cited_chunks": [{"doc_id": d, "chunk_id": c} for d, c in cited_chunks],
        "model": model,
        "latency_ms": latency_ms,
    }
    _logger.info(json.dumps(record))
    return rid
