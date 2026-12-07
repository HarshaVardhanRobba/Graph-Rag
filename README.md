<div align="center">

<h1>Graph RAG</h1>

<p><strong>Ask about research papers. Get answers that follow the connections between them.</strong></p>

<p>A knowledge graph and a vector index built from the same arXiv chunks, a router that picks between them, and an answer whose every citation is checked.</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#the-problem">Problem</a> ·
  <a href="#how-it-solves-it">Solution</a> ·
  <a href="#before-and-after">Before and after</a> ·
  <a href="#setup-info">Setup</a> ·
  <a href="#learn-more">Docs</a>
</p>

<p>
  <a href="docs/RESULTS.md"><strong>Results</strong></a> ·
  <a href="docs/ARCHITECTURE.md"><strong>Architecture</strong></a> ·
  <a href="docs/SETUP.md"><strong>Setup</strong></a> ·
  <a href="docs/API.md"><strong>API</strong></a> ·
  <a href="docs/TESTING.md"><strong>Testing</strong></a> ·
  <a href="docs/ECOSYSTEM.md"><strong>Connected projects</strong></a>
</p>

<p>
  <img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-3776AB"/>
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688"/>
  <img alt="Neo4j" src="https://img.shields.io/badge/Neo4j-graph-4581C3"/>
  <img alt="Postgres + pgvector" src="https://img.shields.io/badge/Postgres-pgvector-336791"/>
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-UI-FF4B4B"/>
  <img alt="Tests" src="https://img.shields.io/badge/tests-146%20passed-34D058"/>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"/></a>
</p>

</div>

> **In one line:** a router reads your question and sends it to graph search, vector search or both; the facts and
> passages found go to the answering model, and every citation in its answer is checked against what it was shown.

> **Demo video coming soon:** a short walkthrough from a multi-hop question to a cited answer and its graph.

<!-- [![Demo](docs/screenshots/demo-thumbnail.png)](https://www.youtube.com/watch?v=VIDEO_ID) -->

---

## Overview

**Graph RAG** answers questions about a collection of arXiv papers (by default, papers on retrieval-augmented
generation). Plain retrieval-augmented generation (RAG) finds the text passages that look most like your question and
hands them to a model. That works when one passage holds the answer. It breaks when the answer is spread across
papers: "which methods improve on a method that was evaluated on HotpotQA?" needs several hops, and no single passage
says it. This project also turns the papers into a **knowledge graph** of methods, datasets, tasks, metrics, papers
and authors, so those hops can be followed directly.

It is built around three ideas:

| Idea | Why it matters |
|---|---|
| **One chunk id, two stores** | every graph fact points back to the chunk ids it was extracted from, and the same chunks are embedded in pgvector, so graph answers and vector answers cite the same evidence |
| **A query router** | each question goes to the search that fits it: graph, vector, both, or no search for small talk |
| **Checked citations** | the answer may cite only passages that were actually in its prompt; anything else is repaired once, then removed and flagged |

Every chat model call goes through a
[self-healing LLM gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway), so ingestion and answers
keep working when a model provider goes down.

### Highlights

<table>
  <tr>
    <td width="50%"><strong>Multi-hop by design</strong><br />8 graph query templates follow improvement chains, method-dataset links and shared benchmarks across papers.</td>
    <td width="50%"><strong>Safe graph queries</strong><br />The model picks a template and names the entities; it never writes Cypher. Labels are checked and hops are capped at 3.</td>
  </tr>
  <tr>
    <td><strong>One entity, one node</strong><br />Entity resolution merges "BERT", "bert" and "BERT-base" style variants, with a judge model for borderline and acronym pairs.</td>
    <td><strong>Checked citations</strong><br />Only passages in the prompt are citable. A failed check gets one repair; whatever is still invalid is stripped and flagged.</td>
  </tr>
  <tr>
    <td><strong>Never a flat refusal</strong><br />When the papers do not cover a question, the answer says so and answers the closest question they do cover.</td>
    <td><strong>Free re-ingestion</strong><br />Extractions are cached and every write is a MERGE or upsert. Re-running an ingest extracted <strong>0</strong> chunks and left every node count unchanged.</td>
  </tr>
  <tr>
    <td><strong>Outage-proof ingestion</strong><br />With every model provider broken for <strong>90 s</strong>, all <strong>5</strong> extraction jobs queued and drained after recovery.</td>
    <td><strong>Tested and measurable</strong><br /><strong>146</strong> offline tests. Answers export with their exact prompt context for an LLM judge.</td>
  </tr>
</table>

---

## The problem

Plain vector RAG over research papers looks fine on simple questions and fails quietly on the interesting ones:

| Problem | What actually happens |
|---|---|
| **Vector search misses multi-hop questions** | "Which methods improve on X, and what were they evaluated on?" needs facts from several papers. Similarity search returns passages that mention X and stops there. |
| **The same entity is spread across disconnected nodes** | Extracted names vary: "RAG", "Retrieval-Augmented Generation", "retrieval augmented generation". Each becomes its own node, so the graph's connections break. |
| **Model-written Cypher is unsafe and not reproducible** | Letting the model write graph queries means any query can run, and the same question can produce a different query each time. |
| **Invented citations** | Told to cite only its sources, the model still cites ids it never saw, or attaches a real id to a claim that id does not support. |
| **Re-ingestion is expensive** | Every extraction is a paid model call. Without caching and idempotent writes, re-running an ingest pays again and duplicates nodes. |

> **Image coming soon:** a multi-hop question that plain vector search answers wrongly.

<!-- ![The problem](docs/screenshots/problem.png) -->

---

## How it solves it

Two pipelines share one set of chunk ids. Ingestion builds the graph and the vector index; the query pipeline uses
both.

```mermaid
flowchart LR
    subgraph Ingest
        A[Fetch arXiv papers] --> B[Chunk]
        B --> C[Extract entities and relations<br/>through the gateway]
        C --> D[Resolve entities]
        D --> E[(Neo4j graph)]
        D --> F[(Postgres + pgvector)]
    end
    subgraph Query
        Q[Question] --> R[Router]
        R -- graph --> G[Graph search<br/>query templates]
        R -- vector --> V[Vector search]
        R -- both --> G & V
        G & V --> AN[Answer]
        AN --> CC[Citation check<br/>and one repair]
        CC --> OUT[Cited answer]
    end
    E -.-> G
    F -.-> V
```

| Step | What it does | Code |
|---|---|---|
| 1. Fetch | Downloads arXiv papers (title, authors, date, abstract) for a search query | `ingest/fetch_arxiv.py` |
| 2. Chunk | Splits each paper into chunks of up to 1000 characters with ids like `2405.13002:0` | `ingest/chunking.py` |
| 3. Extract | A model extracts entities and relations per chunk, validated against a fixed ontology and cached | `ingest/extractor.py`, `ontology.py` |
| 4. Resolve | Merges name variants of the same entity into one node | `ingest/resolve.py` |
| 5. Load | Writes Neo4j with MERGE and upserts chunk and entity vectors into pgvector | `ingest/graph_writer.py`, `vector_writer.py` |
| 6. Route | Picks `graph`, `vector`, `both` or `chitchat`; below 0.6 confidence it uses `both` | `query/router.py` |
| 7. Retrieve | Graph: a template plus linked entities, with a fallback. Vector: nearest chunks by cosine similarity | `query/graph_search.py`, `vector_search.py` |
| 8. Answer | Builds the context (graph facts, then passages) and generates a cited answer | `query/answer.py` |
| 9. Check | Every citation must be a passage in the prompt; one repair, then invalid ids are stripped | `query/answer.py` |

And the fix for each problem:

| Problem | How this project solves it |
|---|---|
| Vector search misses multi-hop questions | **Graph search.** The graph follows `IMPROVES_ON`, `EVALUATED_ON`, `ADDRESSES` and other relations across papers. The router sends multi-hop questions there, and `both` combines the graph with vector passages. |
| The same entity spread across nodes | **Ontology plus entity resolution.** Extraction is limited to 4 entity types and 8 model-extracted relation types, each with fixed endpoints. Names are then merged by normalised name, embedding similarity (0.95 or higher), or a judge model for borderline (0.80 to 0.95) and acronym pairs. |
| Model-written Cypher | **Parameterised query templates.** The model chooses one of 8 templates and names the entities. Code links those names to node ids, checks labels against the ontology, caps hops at 1 to 3, and runs a fixed query with parameters. |
| Invented citations | **Citation check and repair.** Only passages whose text is in the prompt are citable, and graph facts show only those ids. A failed check gets one repair call; anything still invalid is stripped and `citations_ok` is set to false. |
| Expensive re-ingestion | **Cache, MERGE and idempotency keys.** Extractions are cached by ontology version, request class, paper title and chunk text. Graph writes are MERGEs, vector writes are upserts, and each gateway job carries one `Idempotency-Key` per chunk. |
| Out-of-scope questions | **Redirect, never refuse.** The answer says the papers do not cover it and answers the closest question they do cover, with citations. |

> **Image coming soon:** the ingest and query pipelines with Neo4j, pgvector and the gateway.

<!-- ![How it works](docs/screenshots/how-it-works.png) -->

Full diagrams, design decisions and what did not work: [ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Before and after

Graph RAG compared with plain vector RAG on the same papers, by question type.

> **Not measured yet.** Every cell below is a placeholder. The comparison needs a labelled question set and the
> LLM judge; no number here will be estimated.

| Question type | Plain vector RAG | Graph RAG |
|---|---|---|
| Single-hop (one fact, one paper) | _coming soon_ | _coming soon_ |
| Two-hop (for example, methods that improve on X) | _coming soon_ | _coming soon_ |
| Three-hop (for example, datasets used by methods that improve on X) | _coming soon_ | _coming soon_ |
| Aggregation (for example, datasets two methods share) | _coming soon_ | _coming soon_ |
| Out-of-scope | _coming soon_ | _coming soon_ |
| Latency per query | _coming soon_ | _coming soon_ |
| Cost per query | _coming soon_ | _coming soon_ |
| One-time ingest cost | none beyond embeddings | _coming soon_ |

Every question already writes its route, latency and gateway cost to the `routing_log` table, so the latency and
cost rows can be filled from real queries. What is measured today: [RESULTS.md](docs/RESULTS.md).

---

## Results and screenshots

**Measured: ingestion through a full provider outage** (`scripts/e2e_ingest.py` in the gateway repo):

| Check | Result |
|---|---|
| Every model provider broken for 90 s at the start of an ingest | 5 extraction jobs queued (queue depth 5) and drained after recovery |
| Chunks extracted | 5 of 5 |
| Same ingest run again | 0 chunks extracted (all cached) |
| Node counts before and after the re-run | identical |
| Nodes sharing an id | 0 |
| Gateway jobs per `Idempotency-Key` | 1 (9 jobs, 9 keys) |

> **Charts and screenshots coming soon.** The numbers above come from a measured run; the images are not made yet.

| Answer with citations | Graph view | Ingest job log |
|:---:|:---:|:---:|
| _Streamlit chat with checked citations_ | _facts around an entity_ | _a `POST /ingest` job, step by step_ |

<!-- | ![Answer with citations](docs/screenshots/ui-answer.png) | ![Graph view](docs/screenshots/graph-view.png) | ![Ingest job log](docs/screenshots/ingest-job.png) | -->

| Accuracy by hop count | Latency per query | Cost per query |
|:---:|:---:|:---:|
| _graph vs vector, by question type_ | _per route_ | _per route, from the gateway_ |

<!-- | ![Accuracy by hop count](docs/screenshots/chart-accuracy-by-hop.png) | ![Latency per query](docs/screenshots/chart-latency.png) | ![Cost per query](docs/screenshots/chart-cost.png) | -->

---

## Part of a connected system

This is one of four projects that work together. Each has its own repo and is useful on its own.

| Project | What it does | How it connects here |
|---|---|---|
| [Self-Healing LLM Gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) | Routes AI calls across providers, trips circuit breakers, fails over, tracks cost | every chat call in this repo goes through it: extraction, entity judging, routing, planning and answers |
| [Multi-Agent Research Assistant](https://github.com/HarshaVardhanRobba/Multi-agent-research-assistance) | Researches any question on the live web and writes a cited report | calls this project's `POST /ask` as an optional second evidence source; one cited answer becomes one finding |
| [LLM-as-judge](https://github.com/HarshaVardhanRobba/LLM-as-judge) | Scores AI answers against a rubric, calibrated against human labels (in progress) | scores this project's exported answers (`rag_outputs_and_errors/rag_outputs*.jsonl`, checked by `scripts/validate_export.py`) |

How they fit together: [ECOSYSTEM.md](docs/ECOSYSTEM.md).

---

## Setup info

### Prerequisites

| | Windows | Linux | macOS |
|---|---|---|---|
| **Docker** | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | [Docker Engine](https://docs.docker.com/engine/install/) + Compose plugin | [Docker Desktop](https://www.docker.com/products/docker-desktop/) |
| **uv** (installs Python 3.13 for you) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or `brew install uv` |

You also need an OpenAI API key (used for embeddings only), and the
[LLM gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) running with a key for the `graph-rag`
tenant. The gateway holds the chat model provider keys; this project never sees them.

### 1. Clone

```bash
git clone https://github.com/HarshaVardhanRobba/Graph-Rag.git
cd Graph-Rag
uv sync                              # creates .venv with Python 3.13 and every dependency
```

### 2. Set the environment

```bash
cp .env.example .env                 # Linux and macOS
Copy-Item .env.example .env          # Windows (PowerShell)
```

Then fill in these values in `.env`:

| Variable | Value |
|---|---|
| `OPENAI_API_KEY` | your OpenAI key, used for embeddings only |
| `GATEWAY_KEY` | your `graph-rag` key from the LLM gateway |
| `POSTGRES_PASSWORD` | any password; the Postgres container is created with it |
| `NEO4J_PASSWORD` | any password of 8+ characters; the Neo4j container is created with it |
| `API_KEY` | optional: when set, every endpoint except `/` and `/health` needs it as `X-API-Key` |

### 3. Start it

Same on every OS:

```bash
docker network create llm-net        # first time only; lets the backend reach the gateway
docker compose up -d                 # Postgres, Neo4j, the API on 127.0.0.1:8002, the UI on 127.0.0.1:8501
```

### 4. Ingest papers

Same on every OS, from the project root:

```bash
uv run python -m backend.app.ingest.fetch_arxiv --max 25   # fetch papers and chunk them into data/
uv run python -m backend.app.ingest.loader --dry-run       # cost estimate only, no model calls
uv run python -m backend.app.ingest.loader --load          # extract (cached), resolve, write both stores
uv run python -m backend.app.ingest.loader --verify        # cross-store checks; exits 1 on failure
```

<details>
<summary>Every ingest command, and ingesting through the API</summary>

```bash
uv run python -m backend.app.ingest.fetch_arxiv --query 'abs:"knowledge graph"' --max 10
uv run python -m backend.app.ingest.loader                 # extraction only (cached)
uv run python -m backend.app.ingest.loader --resolve       # entity resolution only
uv run python -m backend.app.ingest.loader --load --reset  # empty both stores, then rebuild
uv run python -m backend.app.ingest.loader --max-chunks 5  # limit any step to the first 5 chunks
```

`-v` turns on INFO logging. `fetch_arxiv --query` defaults to `ARXIV_QUERY`, and `--max` to `ARXIV_MAX_RESULTS`.

Or start an ingest job through the API, then poll it (add `X-API-Key` if you set `API_KEY`):

Linux and macOS:

```bash
curl -X POST http://127.0.0.1:8002/ingest -H "Content-Type: application/json" \
  -d '{"query": "abs:\"knowledge graph\"", "max_papers": 5, "max_chunks": 20}'
curl http://127.0.0.1:8002/ingest/<job_id>
```

Windows (PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8002/ingest -ContentType "application/json" `
  -Body '{"query": "abs:\"knowledge graph\"", "max_papers": 5, "max_chunks": 20}'
Invoke-RestMethod http://127.0.0.1:8002/ingest/<job_id>
```

</details>

### 5. Ask a question

Open **http://127.0.0.1:8501** and type a question in the chat, or ask from the terminal:

```bash
uv run python -m backend.app.query.ask "Which methods improve on RAG?" -v
```

<details>
<summary>Or call the API</summary>

Linux and macOS:

```bash
curl -X POST http://127.0.0.1:8002/ask -H "Content-Type: application/json" \
  -d '{"question": "Which datasets was GFM-RAG evaluated on?", "top_k": 5, "hops": 2}'
```

Windows (PowerShell's `curl` is a different command, so use `Invoke-RestMethod`):

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8002/ask -ContentType "application/json" `
  -Body '{"question": "Which datasets was GFM-RAG evaluated on?", "top_k": 5, "hops": 2}'
```

If you set `API_KEY`, add `-H "X-API-Key: <key>"` (curl) or `-Headers @{ "X-API-Key" = "<key>" }` (PowerShell).
Every endpoint and response field is listed in [API.md](docs/API.md).

</details>

### 6. Run the tests (optional)

The tests run offline: the gateway and both databases are faked. No keys or Docker needed.

```bash
uv run pytest
```

Every setting, the Docker services and deployment notes: [SETUP.md](docs/SETUP.md).

---

## Project structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app setup
│   │   ├── settings.py          # every setting, loaded from .env
│   │   ├── gateway_client.py    # LLM gateway client: chat calls and ingestion jobs
│   │   ├── embeddings.py        # OpenAI embeddings
│   │   ├── ontology.py          # allowed node and relation types, extraction schema
│   │   ├── api/                 # endpoints, request and response models, ingest job store
│   │   ├── database/            # Postgres schema: chunks, vectors, extraction cache, routing log
│   │   ├── ingest/              # fetch, chunk, extract, resolve, load and verify
│   │   └── query/               # router, vector and graph search, answer and citation check
│   ├── tests/                   # offline pytest suite with fakes
│   └── Dockerfile               # backend image
├── frontend/                    # Streamlit UI and its API client
├── docker/                      # frontend image and the pgvector init script
├── scripts/
│   └── validate_export.py       # read-only checks on an exported answers file
├── export_rag_outputs.py        # exports question, exact context and answer rows for the LLM judge
├── questions.jsonl              # sample questions for the export
├── rag_outputs_and_errors/      # exported answers and their error logs
├── docs/                        # results, architecture, setup, API, testing, connected projects
├── docker-compose.yml           # Postgres, Neo4j, backend and frontend
└── pyproject.toml               # dependencies and tool settings
```

---

## Learn more

| Document | What is in it |
|---|---|
| [Results](docs/RESULTS.md) | the outage ingest run, the export runs, test counts, what is not measured |
| [Architecture](docs/ARCHITECTURE.md) | system diagram, ingest and query flows, graph templates, gateway calls, design decisions, what did not work |
| [Setup and deployment](docs/SETUP.md) | install per OS, ingest commands, Docker Compose services, every configuration variable |
| [API and code map](docs/API.md) | endpoints, the `POST /ask` response, what each file does |
| [Testing](docs/TESTING.md) | the offline suite, cross-store verification, export validation, the outage test |
| [Connected projects](docs/ECOSYSTEM.md) | the gateway, the research assistant and LLM-as-judge, and how they fit together |

## Tech stack

| Layer | Technology |
|---|---|
| Knowledge graph | Neo4j 5.26 |
| Vector search | Postgres 16 with pgvector (HNSW, cosine) |
| Chat model calls | the self-healing LLM gateway (OpenAI-compatible), request classes `fast`, `smart` and `bulk` |
| Embeddings | OpenAI embeddings API |
| Paper source | arXiv API |
| API | FastAPI with Uvicorn |
| Web UI | Streamlit |
| Validation and settings | Pydantic, pydantic-settings |
| Packaging | uv |

## Inspiration

I wanted to do research for myself, but kept running into hurdles along the way. So I set out to build something
that would help. I searched the internet, read research papers and worked through YouTube tutorials, and found the
approach this project is built on: turning papers into a knowledge graph and using it together with vector search,
so an answer can follow the connections between papers instead of stopping at the closest passage.

## Contributing and license

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT License](LICENSE).

<div align="center">
<sub>Built with Neo4j, Postgres and pgvector, FastAPI and Streamlit.</sub>
</div>
