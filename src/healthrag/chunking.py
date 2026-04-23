"""
Semantic chunking for heterogeneous healthcare content.

Two corpus types, two chunking strategies:

- FHIR resources are structured JSON. Each resource (Patient, Condition,
  Observation, etc.) is a natural semantic unit. Don't split them; flatten
  each one into a readable text block with the FHIR metadata preserved.

- Policy/regulatory documents are prose. Split on paragraph boundaries and
  merge small paragraphs into target-size chunks so a single chunk carries
  enough context to answer a question on its own.

Both paths produce Chunk objects with stable IDs so citations round-trip.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

TARGET_CHARS = 1200   # roughly 250-300 tokens, comfortable for retrieval
MIN_CHARS = 400       # below this we merge with a neighbor


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    source_type: str  # "fhir" | "policy"
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}: {self.chunk_id}]"


def chunk_fhir_bundle(path: Path) -> list[Chunk]:
    """
    One chunk per FHIR resource. Synthea bundles contain an 'entry' array
    where each entry wraps a resource.
    """
    bundle = json.loads(path.read_text())
    doc_id = path.stem
    chunks: list[Chunk] = []

    entries = bundle.get("entry", [])
    for i, entry in enumerate(entries):
        resource = entry.get("resource", {})
        r_type = resource.get("resourceType", "Unknown")
        r_id = resource.get("id", f"idx{i}")

        text = _flatten_fhir_resource(resource)
        if not text.strip():
            continue

        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=f"{r_type}-{r_id}",
                text=text,
                source_type="fhir",
                metadata={"resource_type": r_type, "resource_id": r_id},
            )
        )
    return chunks


def _flatten_fhir_resource(resource: dict) -> str:
    """
    Produce a human-readable summary of a FHIR resource. This is intentionally
    simple: for a production system you'd use fhir.resources or similar, but
    for retrieval quality the key signal is keyword density, and a flat text
    serialization carries enough of that to be useful.
    """
    r_type = resource.get("resourceType", "Unknown")
    lines = [f"FHIR Resource: {r_type}"]

    # Extract a handful of high-signal fields per resource type.
    if r_type == "Patient":
        name = resource.get("name", [{}])[0]
        given = " ".join(name.get("given", []))
        family = name.get("family", "")
        lines.append(f"Name: {given} {family}".strip())
        lines.append(f"Gender: {resource.get('gender', 'unknown')}")
        lines.append(f"Birth date: {resource.get('birthDate', 'unknown')}")
    elif r_type == "Condition":
        code = resource.get("code", {})
        display = code.get("text") or _first_coding_display(code)
        lines.append(f"Condition: {display}")
        lines.append(f"Onset: {resource.get('onsetDateTime', 'unknown')}")
        lines.append(
            f"Clinical status: {_first_coding_display(resource.get('clinicalStatus', {}))}"
        )
    elif r_type == "Observation":
        code = resource.get("code", {})
        display = code.get("text") or _first_coding_display(code)
        value = resource.get("valueQuantity", {})
        lines.append(f"Observation: {display}")
        if value:
            lines.append(f"Value: {value.get('value')} {value.get('unit', '')}")
        lines.append(f"Effective: {resource.get('effectiveDateTime', 'unknown')}")
    elif r_type == "MedicationRequest":
        med = resource.get("medicationCodeableConcept", {})
        display = med.get("text") or _first_coding_display(med)
        lines.append(f"Medication: {display}")
        lines.append(f"Authored: {resource.get('authoredOn', 'unknown')}")
    elif r_type == "Encounter":
        lines.append(f"Encounter class: {resource.get('class', {}).get('display', 'unknown')}")
        period = resource.get("period", {})
        lines.append(f"Period: {period.get('start', '')} to {period.get('end', '')}")
    else:
        # Fallback: dump a truncated JSON so we at least have something to match on.
        lines.append(json.dumps(resource, indent=2)[:800])

    return "\n".join(lines)


def _first_coding_display(codeable: dict) -> str:
    coding = codeable.get("coding", [])
    if coding:
        return coding[0].get("display", coding[0].get("code", ""))
    return codeable.get("text", "")


def chunk_policy_document(path: Path) -> list[Chunk]:
    """
    Paragraph-aware chunking for regulatory prose. Merges short paragraphs
    up to TARGET_CHARS and splits very long paragraphs on sentence boundaries.
    """
    text = path.read_text()
    doc_id = path.stem
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: list[Chunk] = []
    buffer = ""
    idx = 0

    for para in paragraphs:
        # A single paragraph bigger than target: split on sentences.
        if len(para) > TARGET_CHARS:
            if buffer:
                chunks.append(_make_policy_chunk(doc_id, idx, buffer))
                idx += 1
                buffer = ""
            for piece in _split_long_paragraph(para):
                chunks.append(_make_policy_chunk(doc_id, idx, piece))
                idx += 1
            continue

        if len(buffer) + len(para) + 2 <= TARGET_CHARS:
            buffer = f"{buffer}\n\n{para}".strip()
        else:
            if buffer:
                chunks.append(_make_policy_chunk(doc_id, idx, buffer))
                idx += 1
            buffer = para

    if buffer:
        chunks.append(_make_policy_chunk(doc_id, idx, buffer))

    # Merge any trailing sub-minimum chunk into its predecessor.
    if len(chunks) >= 2 and len(chunks[-1].text) < MIN_CHARS:
        tail = chunks.pop()
        chunks[-1].text = f"{chunks[-1].text}\n\n{tail.text}"

    return chunks


def _split_long_paragraph(para: str) -> Iterable[str]:
    sentences = re.split(r"(?<=[.!?])\s+", para)
    buf = ""
    for s in sentences:
        if len(buf) + len(s) + 1 <= TARGET_CHARS:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                yield buf
            buf = s
    if buf:
        yield buf


def _make_policy_chunk(doc_id: str, idx: int, text: str) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        chunk_id=f"p{idx:04d}",
        text=text,
        source_type="policy",
        metadata={"char_count": len(text)},
    )
