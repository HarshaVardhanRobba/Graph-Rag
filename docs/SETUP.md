[← Back to README](../README.md)

# Setup and deployment

## Prerequisites

- Docker with Docker Compose
- [uv](https://docs.astral.sh/uv/), which installs Python 3.13 (`.python-version` pins 3.13.18)
- An OpenAI API key, used for embeddings only
- The [self-healing LLM gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) running on the
  `llm-net` Docker network, with a key for the `graph-rag` tenant. Chat model provider keys live only in the gateway.

| OS | Docker | uv |
|---|---|---|
| Windows | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` |
| Linux | [Docker Engine](https://docs.docker.com/engine/install/) with the Compose plugin; add yourself to the `docker` group or use `sudo` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| macOS | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or `brew install uv` |

## Install and start

Run from the repo folder. After copying `.env.example`, fill in the values in the table below.

**Windows (PowerShell)**

```powershell
Copy-Item .env.example .env               # then fill in the values below
uv sync                                   # .venv with Python 3.13 and every dependency
docker network create llm-net             # once; shared with the gateway's compose stack
docker compose up -d                      # Postgres, Neo4j, the API on 127.0.0.1:8002, the UI on 127.0.0.1:8501
```

**Linux and macOS (bash or zsh)**

```bash
cp .env.example .env                      # then fill in the values below
uv sync                                   # .venv with Python 3.13 and every dependency
docker network create llm-net             # once; shared with the gateway's compose stack
docker compose up -d                      # Postgres, Neo4j, the API on 127.0.0.1:8002, the UI on 127.0.0.1:8501
```

| Variable | Value | Required |
|---|---|---|
| `OPENAI_API_KEY` | your OpenAI key, for embeddings only | yes |
| `GATEWAY_KEY` | the gateway's `graph-rag` tenant key (from its `GATEWAY_KEYS`) | yes |
| `POSTGRES_PASSWORD` | any password; compose will not start Postgres without it | yes |
| `NEO4J_PASSWORD` | any password of 8+ characters; compose will not start Neo4j without it | yes |
| `POSTGRES_URL` | e.g. `postgresql://graph_rag_user:<password>@localhost:5432/graph_rag` | no; when empty it is built from the `POSTGRES_*` parts on `127.0.0.1` |
| `NEO4J_URI` | e.g. `bolt://localhost:7687` | no; defaults to `bolt://127.0.0.1:7687` |
| `API_KEY` | any random string | no; when set, clients send it as `X-API-Key` |

Then open the UI at http://127.0.0.1:8501 or the API docs at http://127.0.0.1:8002/docs.

The UI has three pages:

| Page | What it shows |
|---|---|
| Chat | the answer with its citations, the route, the graph facts (as a graph) and every passage the model saw |
| Explore | vector search over chunks or entities, and the neighbourhood graph around an entity |
| Stats | node, relationship and row counts |

## Ingest papers

From the project root, with Docker running. The loader runs on the host and reaches the databases on 127.0.0.1.

| Command | What it does |
|---|---|
| `uv run python -m backend.app.ingest.fetch_arxiv --max 25` | fetch papers for `ARXIV_QUERY` and chunk them into `data/` |
| `uv run python -m backend.app.ingest.fetch_arxiv --query 'abs:"knowledge graph"' --max 10` | the same, for another arXiv query |
| `uv run python -m backend.app.ingest.loader --dry-run` | print the extraction cost estimate only; no model calls |
| `uv run python -m backend.app.ingest.loader` | extraction only (cached chunks are skipped) |
| `uv run python -m backend.app.ingest.loader --resolve` | entity resolution only |
| `uv run python -m backend.app.ingest.loader --load` | resolve, then write Neo4j and Postgres |
| `uv run python -m backend.app.ingest.loader --verify` | cross-store checks; exits 1 on failure |
| `uv run python -m backend.app.ingest.loader --load --reset` | empty both stores, then rebuild |

`--max-chunks N` limits any loader step to the first N chunks. `-v` turns on INFO logging. `fetch_arxiv` defaults to
`ARXIV_QUERY` and `ARXIV_MAX_RESULTS`, and replaces `data/papers.jsonl` and `data/chunks.jsonl` with what it fetched.
Cached extractions are kept, so fetching the same papers again costs nothing to re-extract.

`POST /ingest` does the same from the API (steps 1 to 5, without a reset). See [API.md](API.md).

## Deployment

Local Docker Compose only (`docker-compose.yml`). All ports bind to 127.0.0.1. The gateway runs in its own compose
stack; the two meet on the external `llm-net` network.

| Service | Image or build | Host port | Networks |
|---|---|---|---|
| `postgres` | `pgvector/pgvector:pg16` | 127.0.0.1:5432 (`POSTGRES_PORT`) | graph-rag-network |
| `neo4j` | `neo4j:5.26` | 127.0.0.1:7474 (browser), 127.0.0.1:7687 (Bolt) | graph-rag-network |
| `backend` | `backend/Dockerfile` (FastAPI, Uvicorn) | 127.0.0.1:8002, container port 8000 | graph-rag-network, `llm-net` (external) |
| `frontend` | `docker/frontend.Dockerfile` (Streamlit) | 127.0.0.1:8501 | graph-rag-network |

The backend uses host port 8002 because the gateway uses 8000. Only the backend joins `llm-net`; inside Docker it
reaches the gateway at `http://gateway:8000/v1` (set in `docker-compose.yml`, overriding `.env`). Compose also points
the backend at the services `postgres` and `neo4j` instead of 127.0.0.1.

| Topic | Details |
|---|---|
| Volumes | `graph-rag-postgres-data` (Postgres), `graph-rag-neo4j-data` (Neo4j), and `./data` mounted at `/app/data` in the backend (papers and chunks, shared with the loader CLI) |
| Health checks | postgres: `pg_isready`; neo4j: HTTP on 7474; backend: `GET /health`; frontend: `/_stcore/health` |
| Start order | the backend waits for healthy Postgres and Neo4j; the frontend waits for a healthy backend |
| Restart policy | `unless-stopped` on all four services |
| Frontend settings | gets only `API_BASE_URL=http://backend:8000` and `API_KEY`, not the whole `.env` |

| After | Run |
|---|---|
| editing `.env` | `docker compose up -d --force-recreate backend` (a restart does not reload `env_file`) |
| changing code | `docker compose up -d --build` |

If port 5432 is already taken on your machine, set `POSTGRES_PORT` in `.env` to a free port (and in `POSTGRES_URL`,
if you set it).

## Configuration

From `.env.example`, plus the settings in `backend/app/settings.py` that have defaults. Empty values in `.env` fall
back to the default.

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV`, `APP_NAME`, `LOG_LEVEL` | `development`, `graph-rag`, `INFO` | application settings |
| `OPENAI_API_KEY` | none | embeddings only |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-large` in `.env.example` (`text-embedding-3-small` in code) | embedding model |
| `EMBEDDING_DIM` | `1536` | vector size requested from the embedding model; must match the pgvector columns |
| `GATEWAY_URL` | `http://localhost:8000/v1` | the LLM gateway; compose sets `http://gateway:8000/v1` for the backend |
| `GATEWAY_KEY` | none | the gateway's `graph-rag` tenant key |
| `GATEWAY_TIMEOUT_S` | `60` | timeout per gateway chat call |
| `GATEWAY_JOB_TIMEOUT_S` | `1800` | how long ingestion waits for a gateway job |
| `GATEWAY_MAX_IN_FLIGHT` | `20` | extraction jobs submitted at once |
| `POSTGRES_URL` | built from the parts below | host-side connection string |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | `graph_rag`, `graph_rag_user` (in `.env.example`), none | used by the Postgres container and the backend |
| `POSTGRES_PORT` | `5432` | host port for Postgres |
| `NEO4J_URI` | `bolt://127.0.0.1:7687` | Bolt URI |
| `NEO4J_USERNAME`, `NEO4J_PASSWORD` | `neo4j`, none | Neo4j credentials |
| `API_HOST`, `API_PORT` | `127.0.0.1`, `8002` | API address when run on the host |
| `API_KEY` | none | optional; when set, clients send it as `X-API-Key` |
| `ARXIV_QUERY` | `abs:"retrieval augmented generation"` | default arXiv query for `fetch_arxiv` |
| `ARXIV_MAX_RESULTS` | `25` | default paper count for `fetch_arxiv` |
| `MIN_EXTRACT_CONF` | `0.5` | minimum confidence for extracted entities and relations |
| `EXTRACT_PRICE_IN_PER_MTOK`, `EXTRACT_PRICE_OUT_PER_MTOK` | `2.00`, `10.00` | prices `--dry-run` uses for the cost estimate |
| `EXTRACT_FALLBACK_CLASS` | none | optional request class for re-extracting hard chunks (e.g. `smart`); unset means no escalation |
| `RESOLVE_JUDGE_CLASS` | none | optional request class for the entity-resolution judge; unset means the judge is off |
| `RESOLVE_THRESHOLD`, `RESOLVE_GREY_LOW` | `0.95`, `0.80` | merge above the threshold; ask the judge between the two |
| `ROUTER_MIN_CONFIDENCE` | `0.6` | below this the route becomes `both` |
| `VECTOR_TOP_K`, `MAX_TOP_K` | `5`, `50` | default passages per question, and the hard upper bound |
| `PG_EF_SEARCH` | `100` | HNSW candidates inspected per query |
| `GRAPH_HOPS` | `2` | default hops, always clamped to 1 to 3 |
| `ENTITY_LINK_MIN_SCORE` | `0.90` | minimum similarity to link a name in the question to a node |
| `FALLBACK_MIN_SCORE` | `0.48` | minimum similarity for the question-level graph fallback |
| `FACT_LIMIT` | `60` | graph facts given to the model |
| `MAX_FACT_CHUNKS` | `10` | extra chunks fetched as evidence for graph facts |
| `ANSWER_MAX_TOKENS` | `900` | answer length cap |
| `CORS_ORIGINS` | `["http://localhost:8501"]` | browser origins allowed to call the API |
