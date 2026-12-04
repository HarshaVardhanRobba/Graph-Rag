# Graph RAG

Question answering over arXiv papers using a knowledge graph (Neo4j) and vector search (Postgres + pgvector).
An LLM extracts entities and relations from paper chunks; at query time a router picks vector search, graph search or both, and the answer cites its source chunks.

Companion projects:

- [Self-Healing LLM Gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway): every LLM chat call in this repo goes through it.
- [Multi-Agent Research Assistant](https://github.com/HarshaVardhanRobba/Multi-agent-research-assistance)

## Results

<!-- TODO: add evaluation numbers (answer quality, citation accuracy, latency) once measured. Do not estimate. -->

End-to-end gateway outage test (`scripts/e2e_ingest.py` in the gateway repo):

| Check | Result |
|---|---|
| Every provider broken for 90 s at the start of an ingest | 5 extraction jobs queued (queue depth 5) and drained after recovery |
| Chunks extracted | 5 of 5 |
| Same ingest re-run | 0 chunks extracted (all cached) |
| Node counts before and after the re-run | Identical |
| Nodes sharing an id | 0 |
| Gateway jobs per Idempotency-Key | 1 (9 jobs, 9 keys) |

## Setup

Prerequisites:

- Docker with Docker Compose
- [uv](https://docs.astral.sh/uv/)
- Python 3.13 (`.python-version` pins 3.13.18)
- The [LLM gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) running on the `llm-net` Docker network, with a key for the `graph-rag` tenant
- An OpenAI API key (embeddings only)

```bash
cp .env.example .env          # then fill in the values below
uv sync
docker network create llm-net # once; shared with the LLM gateway
docker compose up -d
```

Required in `.env`: `OPENAI_API_KEY`, `GATEWAY_KEY`, `POSTGRES_PASSWORD`, `NEO4J_PASSWORD`, plus `POSTGRES_URL` and `NEO4J_URI` for running the loader from the host. See [Configuration](#configuration) for all variables.

Ingest papers from the host (project root, Docker running):

```bash
uv run python -m backend.app.ingest.fetch_arxiv --max 25   # fetch papers and chunk them into data/
uv run python -m backend.app.ingest.loader --dry-run       # cost estimate only
uv run python -m backend.app.ingest.loader                 # extraction (cached)
uv run python -m backend.app.ingest.loader --resolve       # entity resolution only
uv run python -m backend.app.ingest.loader --load          # resolve, then write Neo4j and Postgres
uv run python -m backend.app.ingest.loader --verify        # cross-store checks
uv run python -m backend.app.ingest.loader --load --reset  # empty both stores, then rebuild
```

`--max-chunks N` limits any step to the first N chunks; `-v` turns on INFO logging. `fetch_arxiv` also takes `--query` (defaults to `ARXIV_QUERY`).

Then open the UI at http://127.0.0.1:8501 or the API docs at http://127.0.0.1:8002/docs.

## Screenshots

<!-- Remove this comment wrapper once the PNGs exist in docs/screenshots/.

![Streamlit UI answering a question with citations](docs/screenshots/ui-answer.png)
![Graph view](docs/screenshots/graph-view.png)
![Ingest job log](docs/screenshots/ingest-job.png)

-->

## Deployment

Local Docker Compose only. All ports bind to 127.0.0.1.

| Service | Image / build | Host port | Networks |
|---|---|---|---|
| `postgres` | `pgvector/pgvector:pg16` | 127.0.0.1:5432 (`POSTGRES_PORT`) | graph-rag-network |
| `neo4j` | `neo4j:5.26` | 127.0.0.1:7474 (browser), 127.0.0.1:7687 (Bolt) | graph-rag-network |
| `backend` | `backend/Dockerfile` (FastAPI, Uvicorn) | 127.0.0.1:8002 -> container 8000 | graph-rag-network, `llm-net` (external) |
| `frontend` | `docker/frontend.Dockerfile` (Streamlit) | 127.0.0.1:8501 | graph-rag-network |

The backend uses host port 8002 because the LLM gateway uses 8000. Only the backend joins `llm-net`; inside Docker it reaches the gateway at `http://gateway:8000/v1` (set in `docker-compose.yml`, overriding `.env`). Compose also overrides the database addresses with the service names `postgres` and `neo4j`.

| Topic | Details |
|---|---|
| Volumes | `graph-rag-postgres-data` (Postgres data), `graph-rag-neo4j-data` (Neo4j data), `./data` mounted at `/app/data` in the backend (papers and chunks JSONL, shared with the loader CLI) |
| Healthchecks | postgres: `pg_isready`; neo4j: HTTP on 7474; backend: `GET /health`; frontend: `/_stcore/health` |
| Start order | backend waits for healthy postgres and neo4j; frontend waits for a healthy backend |
| Restart policy | `unless-stopped` on all four services |
| `.env` changes | `docker compose up -d --force-recreate backend` |
| Code changes | `docker compose up -d --build` |

## Testing

| Command | What it checks |
|---|---|
| `uv run pytest` | 146 unit and API tests in `backend/tests` (fakes for the gateway and stores; no Docker needed) |
| `uv run python -m backend.app.ingest.loader --verify` | Cross-store checks between Neo4j and Postgres on the loaded data; exits 1 on failure |
| `scripts/e2e_ingest.py` in the gateway repo | End-to-end outage test: ingest through the gateway while providers are broken (see [Results](#results)) |

## Documentation

### API

Base URL: http://127.0.0.1:8002. When `API_KEY` is set, every endpoint except `GET /` and `GET /health` requires the header `X-API-Key`; a missing or wrong key returns 401. Interactive docs at `/docs`.

| Method | Path | Parameters | Returns |
|---|---|---|---|
| GET | `/` | | Status message |
| GET | `/health` | | `status`, `checks` (neo4j, postgres), `nodes`, `chunks`; 503 when degraded |
| GET | `/stats` | | Node counts by label, relationship counts, row counts (chunks, entity vectors, logged questions) |
| GET | `/search` | `q` (2-500 chars), `target` = `chunks` \| `entities`, `label` (entities only), `top_k` (1-20, default 5) | Ranked chunks or entities with scores |
| GET | `/graph/{node_id}` | `label` (required, ontology label), `hops` (1-3, default 1) | Facts around the node; 404 if none |
| GET | `/entity/{name}` | | Best match (exact name or alias, else nearest embedding), its properties and degree, two alternatives |
| POST | `/ask` | Body: `question` (2-1000 chars), `top_k` (1-20, default 5), `hops` (1-3, default 2), `verbose` (bool) | See below; 503 with `Retry-After` when the gateway is unavailable |
| POST | `/ingest` | Body: `query` (arXiv query, 2-300 chars), `max_papers` (1-25, default 5), `max_chunks` (1-100, optional) | 202 with a job; 409 if a job is already running |
| GET | `/ingest/{job_id}` | | Job `status` (`queued`, `fetching`, `ingesting`, `done`, `failed`), `log`, `result`, `error`; 404 if unknown (jobs reset on restart) |

`POST /ask` response fields:

| Field | Meaning |
|---|---|
| `answer` | Generated answer with chunk citations |
| `route`, `confidence`, `route_overridden` | Router decision: `chitchat`, `vector`, `graph` or `both` |
| `template`, `fallback_reason` | Graph query template used, and why it fell back if it did |
| `citations`, `citations_ok`, `repaired` | Cited chunk ids, whether they check out, whether the answer was repaired once |
| `redirected` | The papers did not cover the question; the answer points to one they do |
| `facts` | Graph facts: `src`, `src_label`, `rel`, `dst`, `dst_label`, up to 3 evidence chunk ids |
| `passages` | Every passage the model saw: `chunk_id`, `doc_id`, `text` (first 300 chars), `score`, `source` (`vector` or `graph`) |
| `latency_ms` | Time per pipeline step |

### Configuration

From `.env.example`:

| Variable | Default in example | Purpose |
|---|---|---|
| `APP_ENV`, `APP_NAME`, `LOG_LEVEL` | `development`, `graph-rag`, `INFO` | Application settings |
| `OPENAI_API_KEY` | | Embeddings only |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-large` | Embedding model |
| `EMBEDDING_DIM` | not in example; defaults to `1536` | Vector size requested from the embedding model; must match the pgvector columns |
| `GATEWAY_URL` | `http://localhost:8000/v1` | LLM gateway; Compose overrides it with `http://gateway:8000/v1` |
| `GATEWAY_KEY` | | The gateway's key for the `graph-rag` tenant |
| `POSTGRES_URL` | | Host-side connection string, e.g. `postgresql://graph_rag_user:<password>@localhost:5432/graph_rag` |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | `graph_rag`, `graph_rag_user` | Used by the Postgres container and the backend |
| `POSTGRES_PORT` | `5432` | Host port for Postgres |
| `NEO4J_URI` | | Host-side Bolt URI, e.g. `bolt://localhost:7687` |
| `NEO4J_USERNAME`, `NEO4J_PASSWORD` | `neo4j` | Neo4j credentials |
| `API_HOST`, `API_PORT` | `127.0.0.1`, `8002` | API address when run on the host |
| `API_KEY` | | Optional; when set, clients send it as `X-API-Key` |
| `ARXIV_QUERY` | `abs:"retrieval augmented generation"` | Default arXiv query for `fetch_arxiv` |
| `ARXIV_MAX_RESULTS` | `25` | Default paper count for `fetch_arxiv` |
| `MIN_EXTRACT_CONF` | `0.5` | Minimum confidence for extracted entities and relations |
| `EXTRACT_PRICE_IN_PER_MTOK`, `EXTRACT_PRICE_OUT_PER_MTOK` | `2.00`, `10.00` | Prices used by `--dry-run` for the cost estimate |
| `EXTRACT_FALLBACK_CLASS` | | Optional request class for re-extracting hard chunks (e.g. `smart`); unset = no escalation |
| `RESOLVE_JUDGE_CLASS` | | Optional request class for the entity-resolution judge; unset = judge off |

### LLM calls

All chat calls go through the LLM gateway (`GATEWAY_URL`, authenticated with `GATEWAY_KEY`). The gateway picks the model per request class. Embeddings call OpenAI directly (`OPENAI_EMBEDDING_MODEL`).

| `X-Feature` | Request class | Used for |
|---|---|---|
| `kg-extraction` | `bulk` | Entity and relation extraction, sent as gateway jobs with one `Idempotency-Key` per chunk |
| `entity-resolution` | `RESOLVE_JUDGE_CLASS` | Judge for uncertain entity merges |
| `query-router` | `fast` | Choosing the route for a question |
| `chitchat` | `fast` | Replies to non-research messages |
| `graph-plan` | `fast` | Choosing a graph query template |
| `answer` | `smart` | The answer and its one repair |

Extractions are cached in Postgres (`extraction_cache`), keyed by ontology version, request class, paper title and chunk text. Re-running an ingest costs nothing for cached chunks. `migrate_legacy_keys` reuses extractions cached before the gateway switch, which were keyed by model name.

### Ingestion pipeline

| Step | Code | Output |
|---|---|---|
| 1. Fetch arXiv papers | `ingest/fetch_arxiv.py` | `data/papers.jsonl` |
| 2. Chunk | `ingest/chunking.py` | `data/chunks.jsonl` |
| 3. Extract entities and relations | `ingest/extractor.py` | `extraction_cache` table |
| 4. Resolve duplicate entities | `ingest/resolve.py` | `data/merges.jsonl` |
| 5. Load Neo4j and Postgres | `ingest/graph_rows.py`, `graph_writer.py`, `vector_writer.py` | Graph nodes and relations; chunk and entity vectors |
| 6. Verify | `ingest/verify.py` | Cross-store check report |

The CLI runs these through `ingest/loader.py`; `POST /ingest` runs steps 1-5 in a background job.

### Code map

| Path | Contents |
|---|---|
| `backend/app/main.py` | FastAPI app setup |
| `backend/app/settings.py` | Settings loaded from `.env` |
| `backend/app/gateway_client.py` | LLM gateway client: chat completions and jobs |
| `backend/app/embeddings.py` | OpenAI embeddings |
| `backend/app/ontology.py` | Node and relation types, extraction schema, ontology version |
| `backend/app/api/` | `routes.py` (endpoints), `models.py` (request and response models), `jobs.py` (ingest job store) |
| `backend/app/database/schema.py` | Postgres schema (chunks, vectors, extraction cache, routing log) |
| `backend/app/ingest/` | Ingestion pipeline (see above) |
| `backend/app/query/` | `router.py` (route choice), `vector_search.py`, `graph_search.py` and `graph_store.py` (graph templates and Neo4j access), `graphrag.py` and `pipeline.py` (orchestration), `answer.py` (answer and citation check), `ask.py` (terminal CLI: `uv run python -m backend.app.query.ask "question" -v`) |
| `frontend/app.py` | Streamlit UI; `frontend/services/backend_client.py` calls the API |
| `backend/tests/` | Pytest suite with fakes in `fakes.py` |
