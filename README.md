# healthrag

A local-first healthcare RAG starter. Runs fully on-host with [Ollama](https://ollama.com). Retrieves over FHIR clinical resources and regulatory policy documents. Every answer cites its sources. Every query is audit-logged.

No cloud. No API keys. No PHI leaving your perimeter.

## Why local

Healthcare data belongs inside your perimeter. Public LLM APIs are appropriate only when the vendor offers a Business Associate Agreement (BAA) covering the specific endpoints you use. Most teams experimenting with healthcare AI skip that step. This starter assumes you will not.

If you later want to route to a BAA-covered cloud provider for specific non-PHI workloads, the `LLMClient` is a single swap.

## What's in the box

- Ollama-backed generation (default model: `llama3.1:8b`)
- Local embeddings via `sentence-transformers/all-MiniLM-L6-v2`
- FHIR-aware and policy-aware chunking
- Citation-required system prompt
- FastAPI `/query` endpoint with structured citations
- JSONL audit log (one record per query)
- Synthetic FHIR and policy samples (no real PHI, safe to fork)

## Quickstart

```bash
# Install Ollama: https://ollama.com
ollama pull llama3.1:8b

git clone https://github.com/Techn0logy/healthrag.git
cd healthrag
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/build_index.py
python scripts/ask.py "What medications is the patient currently taking?"
```

Run the API:

```bash
uvicorn healthrag.api:app --reload
```

Query it:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the timeframes for Part D prior authorization?", "user_id": "demo"}'
```

## Layout

```
src/healthrag/    chunking, retrieval, llm, audit, api
scripts/          build_index.py, ask.py
data/             sample_fhir/, sample_policy/
tests/            offline tests
```

## Tests

```bash
pytest tests/
```

Tests do not require Ollama to be running.

## HIPAA posture

The default configuration keeps all inference local. Nothing leaves the host unless you change it. Sample data is synthetic. Audit logs are file-backed; route them to an append-only store for real deployments. This repo is a starting point, not a certification.

## License

MIT. See [LICENSE](LICENSE).
