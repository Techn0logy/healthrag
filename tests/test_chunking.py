"""
Offline tests that don't require an API key. Run with: pytest tests/
"""

from pathlib import Path

from healthrag.chunking import chunk_fhir_bundle, chunk_policy_document


def test_fhir_chunking_produces_one_chunk_per_resource():
    bundle_path = Path("data/sample_fhir/patient_001_bundle.json")
    chunks = chunk_fhir_bundle(bundle_path)

    # The sample bundle has 8 resources; each should become a chunk.
    assert len(chunks) == 8
    assert all(c.source_type == "fhir" for c in chunks)
    assert all(c.doc_id == "patient_001_bundle" for c in chunks)

    # Citation round-trip: chunk_id should be stable and parseable.
    for c in chunks:
        assert ":" in c.citation
        assert c.chunk_id in c.citation


def test_policy_chunking_produces_reasonable_chunks():
    policy_path = Path("data/sample_policy/cms_awv_coverage_synthetic.txt")
    chunks = chunk_policy_document(policy_path)

    assert len(chunks) >= 2
    assert all(c.source_type == "policy" for c in chunks)
    # Chunks should be non-trivially sized.
    assert all(len(c.text) > 100 for c in chunks)


def test_fhir_chunk_contains_expected_signal():
    bundle_path = Path("data/sample_fhir/patient_001_bundle.json")
    chunks = chunk_fhir_bundle(bundle_path)

    combined = "\n".join(c.text for c in chunks)
    # The bundle has a diabetes condition and metformin; both should appear.
    assert "diabetes" in combined.lower()
    assert "metformin" in combined.lower()
