# Stock Market Q&A Agent

FastAPI service that answers stock-related questions using:
- live market data (via `yfinance`)
- optional local RAG context (Chroma + your documents)
- an OpenAI tool-calling agent (LangChain)

This repo is set up to be easy to run locally and to keep secrets / local data out
of Git (see `.env.example` and `.gitignore`).

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set OPENAI_API_KEY

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:
```bash
curl http://localhost:8000/health
```

## API

- `POST /ask`
  - body: `{ "query": "...", "market": "US|HK|CN_SH|CN_SZ" }`
- `POST /ingest/upload` (multipart file upload)
- `POST /ingest/path`
  - body: `{ "path": "/absolute/or/relative/path" }`
- `GET /knowledge-base/stats`
- `DELETE /knowledge-base/clear`

Example:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"Why did AAPL move last week?","market":"US"}'
```

## RAG (Local Knowledge Base)

The vector store is persisted under `CHROMA_DIR` (default: `data/chroma`).
Uploaded/ingested files are stored under `UPLOAD_DIR` / `INGEST_SOURCES_DIR`.
Those directories are meant to be local and are ignored by Git.

CLI helpers:
```bash
python scripts/manage_rag.py --stats
python scripts/manage_rag.py --ingest data/sample_docs
python scripts/manage_rag.py --test "semiconductor industry trends" --k 4
python scripts/manage_rag.py --clear --yes
```

## Evaluation

Runs a small set of sample queries against the agent:
```bash
python scripts/eval_agent.py
```

## Notes / Limitations

- Market data uses Yahoo Finance via `yfinance` (best-effort; not an SLA data feed).
- Default models are configured via env vars (`LLM_MODEL`, `LLM_FALLBACK_MODEL`).
- If you’re curious about the LangChain 1.2.0 upgrade details, see
  `LANGCHAIN_1.2.0_UPGRADE_SUMMARY.md`.

## Project Structure

```
app/
  core/              # Config and logging
  utils/             # Technical indicators
  domains/stock/
    api/             # FastAPI routes and handlers
    services/        # Agent, tools, market, retriever
    data/            # Ingestion and scheduled fetch
    schemas/         # Request/response schemas
data/
  sample_docs/       # Optional demo docs
scripts/
  eval_agent.py
  manage_rag.py
```
