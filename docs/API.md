[← Back to README](../README.md)

# API and code map

## Endpoints

Base URL: http://127.0.0.1:8002. Interactive docs: http://127.0.0.1:8002/docs. When `API_KEY` is set, every endpoint
except `GET /` and `GET /health` needs the header `X-API-Key`; a missing or wrong key returns `401`.

| Method | Path | Parameters | Returns |
|---|---|---|---|
| GET | `/` | | status message and the docs path |
| GET | `/health` | | `status`, `checks` (neo4j, postgres), `nodes`, `chunks`; `503` when degraded |
| GET | `/stats` | | node counts by label, relationship counts by type, and row counts (`chunks`, `entity_vectors`, `questions_logged`) |
| GET | `/search` | `q` (2 to 500 characters), `target` = `chunks` or `entities`, `label` (entities only), `top_k` (1 to 20, default 5) | ranked chunks or entities with scores |
| GET | `/graph/{node_id}` | `label` (required, an ontology label), `hops` (1 to 3, default 1) | facts around the node; `404` if there are none |
| GET | `/entity/{name}` | | the best match (exact name or alias, else the nearest embedding), its properties and degree, and two alternatives |
| POST | `/ask` | body: `question` (2 to 1000 characters), `top_k` (1 to 20, default 5), `hops` (1 to 3, default 2), `verbose` (bool, prints to the server log) | the answer (fields below); `503` with `Retry-After: 10` when the gateway is unavailable |
| POST | `/ingest` | body: `query` (arXiv query, 2 to 300 characters), `max_papers` (1 to 25, default 5), `max_chunks` (1 to 100, optional) | `202` with a job; `409` if a job is already running |
| GET | `/ingest/{job_id}` | | job `status` (`queued`, `fetching`, `ingesting`, `done`, `failed`), `log`, `result`, `error`; `404` if unknown (jobs reset on restart) |

Unexpected errors return `500` with a reference id; the details go to the server log.

### `POST /ask` response

| Field | Meaning |
|---|---|
| `answer` | the generated answer, with chunk citations like `[2405.13002:0]` |
| `route`, `confidence`, `route_overridden` | the router's decision (`chitchat`, `vector`, `graph` or `both`), its confidence, and whether the low-confidence rule or an error changed it |
| `template`, `fallback_reason` | the graph template used (or `fallback_neighborhood`), and why the graph search fell back if it did |
| `citations` | the cited chunk ids |
| `citations_ok` | whether every citation is a passage the model saw; `null` when no answer was generated (chitchat, nothing found) |
| `repaired` | whether the one repair call ran |
| `redirected` | the papers did not cover the question; the answer points to a related one they do cover |
| `facts` | graph facts: `src`, `src_label`, `rel`, `dst`, `dst_label`, and up to 3 evidence chunk ids |
| `passages` | every passage the model saw, vector hits first: `chunk_id`, `doc_id`, `text` (first 300 characters), `score` (`null` for graph evidence), `source` (`vector` or `graph`) |
| `latency_ms` | time per pipeline step, and `total` |

### Examples

Linux and macOS:

```bash
curl -X POST http://127.0.0.1:8002/ask -H "Content-Type: application/json" \
  -d '{"question": "Which methods improve on RAG?", "top_k": 5, "hops": 2}'

curl "http://127.0.0.1:8002/search?q=graph%20neural%20network&target=entities&label=Method"

curl -X POST http://127.0.0.1:8002/ingest -H "Content-Type: application/json" \
  -d '{"query": "abs:\"knowledge graph\"", "max_papers": 5}'
# 202: {"job_id": "...", "status": "queued", ...}; then GET /ingest/<job_id>
```

Windows (PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8002/ask -ContentType "application/json" `
  -Body '{"question": "Which methods improve on RAG?", "top_k": 5, "hops": 2}'

Invoke-RestMethod "http://127.0.0.1:8002/search?q=graph%20neural%20network&target=entities&label=Method"
```

Add `-H "X-API-Key: <key>"` (curl) or `-Headers @{ "X-API-Key" = "<key>" }` (PowerShell) when `API_KEY` is set.

## Command-line tools

| Command | What it does |
|---|---|
| `uv run python -m backend.app.query.ask "question" [--top-k N] [--hops N] [-v]` | asks one question through the whole pipeline and prints the answer, route and latency |
| `uv run python -m backend.app.ingest.fetch_arxiv [--query Q] [--max N]` | fetches and chunks papers into `data/` |
| `uv run python -m backend.app.ingest.loader [--dry-run] [--resolve] [--load] [--reset] [--verify] [--max-chunks N] [-v]` | the ingestion steps (see [SETUP.md](SETUP.md#ingest-papers)) |
| `uv run python export_rag_outputs.py --questions questions.jsonl --out <file>.jsonl [--sleep S]` | exports question, exact context, answer, bucket, route and repaired per question for the LLM judge; re-runs skip questions already in the file |
| `uv run python scripts/validate_export.py <file>.jsonl` | read-only checks on an export (see [TESTING.md](TESTING.md)) |

## Code map

| Path | Role |
|---|---|
| `backend/app/main.py` | FastAPI app: pipeline start-up and shutdown, CORS, routers |
| `backend/app/settings.py` | every setting, loaded from `.env` |
| `backend/app/gateway_client.py` | LLM gateway client: chat calls, jobs, typed errors, per-call provider and cost tracking |
| `backend/app/embeddings.py` | OpenAI embeddings |
| `backend/app/ontology.py` | node and relation types, the extraction schema and cleaning, `ONTOLOGY_VERSION` |
| `backend/app/api/routes.py` | the endpoints |
| `backend/app/api/models.py` | request and response models |
| `backend/app/api/jobs.py` | in-memory ingest job store |
| `backend/app/database/schema.py` | Postgres schema: `chunks`, `entity_vectors`, `extraction_cache`, `routing_log` |
| `backend/app/ingest/fetch_arxiv.py` | fetch papers from arXiv |
| `backend/app/ingest/chunking.py` | split papers into chunks |
| `backend/app/ingest/extractor.py` | extraction through gateway jobs, with the cache, retries and escalation |
| `backend/app/ingest/resolve.py` | entity resolution and the judge |
| `backend/app/ingest/graph_rows.py` | build graph rows from papers, extractions and the resolution |
| `backend/app/ingest/graph_writer.py` | write Neo4j with batched MERGEs |
| `backend/app/ingest/vector_writer.py` | embed and upsert chunks and entities into pgvector |
| `backend/app/ingest/verify.py` | cross-store checks |
| `backend/app/ingest/loader.py` | the ingestion CLI, and `ingest_papers` for `POST /ingest` |
| `backend/app/query/router.py` | route choice and chitchat replies |
| `backend/app/query/vector_search.py` | nearest chunks and entities in pgvector |
| `backend/app/query/graph_search.py` | graph templates, the planner, the entity linker and the fallback |
| `backend/app/query/graph_store.py` | Neo4j access for the graph search |
| `backend/app/query/answer.py` | context assembly, the answer, the citation check and repair |
| `backend/app/query/graphrag.py` | runs route, retrieval and answer in order for one question |
| `backend/app/query/pipeline.py` | `QueryPipeline`: long-lived clients, and the `routing_log` write |
| `backend/app/query/ask.py` | terminal CLI |
| `frontend/app.py` | Streamlit UI: Chat, Explore and Stats pages |
| `frontend/services/backend_client.py` | the UI's API client |
| `export_rag_outputs.py` | exports answers with their exact context for the LLM judge |
| `scripts/validate_export.py` | validates an export file |
| `backend/tests/` | offline pytest suite; fakes in `fakes.py` |
