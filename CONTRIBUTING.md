# Contributing

Thanks for taking a look. Issues and pull requests are welcome.

## Development setup

```bash
uv sync
uv run pytest
```

The test suite runs offline: the gateway, Neo4j, Postgres and embeddings are faked. No keys, gateway or Docker are
needed. To run the full stack, see [docs/SETUP.md](docs/SETUP.md).

## Before you open a pull request

- `uv run pytest` passes, and `uv run ruff check .` reports no new errors.
- New behaviour has a test. Citation checks, entity resolution, graph templates and failure paths are the parts most
  worth testing.
- Chat model calls go through `backend/app/gateway_client.py` and name a request class (`fast`, `smart`, `bulk`),
  never a provider model.
- The model never writes Cypher. A new kind of graph question gets a new parameterised template in
  `backend/app/query/graph_search.py`.
- A change to node or relation types in `backend/app/ontology.py` bumps `ONTOLOGY_VERSION`.
- No secrets in commits. `.env` is gitignored; add new settings to `.env.example` and to the configuration table in
  [docs/SETUP.md](docs/SETUP.md).
- If a change moves a measured number, update [docs/RESULTS.md](docs/RESULTS.md) with the new measurement and its
  date. Do not estimate.

## Reporting a bug

Open an issue with the question you asked, the `POST /ask` response (route, template, fallback reason, citations and
passages), and the backend log lines around it. Remove anything private first.
