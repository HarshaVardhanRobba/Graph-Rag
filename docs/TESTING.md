[← Back to README](../README.md)

# Testing

## Offline test suite

```bash
uv run pytest            # same command on Windows, Linux and macOS
```

124 test functions in 10 files under `backend/tests/`, collected as 146 tests with parametrisation. Last run
(2026-12-07): 146 passed in 7.4 s. The gateway, Neo4j,
Postgres and embeddings are replaced by fakes (`fakes.py`) or mocked HTTP (`respx`), so no Docker, network or keys are
needed.

| File | Test functions | Covers |
|---|---|---|
| `test_answer.py` | 14 | context layout and caps, only included chunks citable, citation parsing, one repair, stripping and flagging, redirect instead of refusal |
| `test_api.py` | 13 | every endpoint, the API key, CORS, validation errors, hidden error details, background ingest jobs |
| `test_extractor.py` | 19 | cache keys and hits, retries with an error hint, escalation, cost estimate, legacy cache migration, idempotency keys |
| `test_gateway.py` | 11 | the gateway client: request class and feature headers, request ids, typed errors, jobs, the `503` on `/ask`, provider and cost summary |
| `test_graph_rows.py` | 8 | graph rows from papers, extractions and merges: canonical names, aliases, evidence, mentions, labels from the ontology |
| `test_graph_search.py` | 13 | read-only templates, clamped hops and whitelisted labels, the planner menu, the entity linker, the fallback, fact de-duplication |
| `test_ontology.py` | 8 | name normalisation, validation and cleaning, generic names, constraints, the strict extraction schema |
| `test_resolve.py` | 14 | every resolution rule, no chained merges, acronym pairs, the judge and its errors |
| `test_router.py` | 17 | routes, the low-confidence rule, router errors, chitchat, which retrieval runs per route, embedding the question once |
| `test_vector_search.py` | 7 | cosine query, `ef_search` per transaction, `top_k` clamping, the optional score cutoff |

## Cross-store verification

```bash
uv run python -m backend.app.ingest.loader --verify
```

Runs against the loaded databases (Docker must be running) and exits 1 if any check fails:

| Check | Passes when |
|---|---|
| chunks: Neo4j == Postgres | both stores hold the same number of chunks |
| every Postgres chunk has an embedding | no chunk is missing its vector |
| entity_vectors == entity nodes + papers | every entity and paper node has a vector |
| every source_chunks id exists in Postgres | every evidence id on a graph fact points to a real chunk |
| no entity without a MENTIONS edge | every entity is mentioned by at least one chunk |
| no chunk without a paper | every chunk belongs to a paper |

## Export validation

`export_rag_outputs.py` writes the rows the LLM judge scores. `scripts/validate_export.py` checks a file without
changing it:

```bash
uv run python scripts/validate_export.py rag_outputs_and_errors/rag_outputs_v3.jsonl
```

| Reported | Why it matters |
|---|---|
| total lines and JSON parse failures | every row must load |
| rows with an empty context or answer | an empty context makes every answer look unsupported |
| rows without graph facts in the context | expected for `vector` routes; on a `graph` route it means facts are missing |
| count per bucket and per route | the question mix the judge will see |
| rows where the citation repair ran | answers that needed a second call |
| duplicate questions | each question should appear once |
| min, median and max length of context and answer | outliers worth a look |

The latest result is in [RESULTS.md](RESULTS.md#answer-exports-for-the-llm-judge).

## Outage test (in the gateway repo)

`scripts/e2e_ingest.py`, on the `Graph-Rag` branch of the
[gateway repo](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway), runs an ingest through this project's
`POST /ingest` while every model provider is broken, then runs it again and checks for duplicates:

```bash
python scripts/e2e_ingest.py --query 'all:"tail latency"' --max-papers 2 --max-chunks 8
```

| Option | Default |
|---|---|
| `--outage` | 90 seconds |
| `--gr-url` | `http://localhost:8002` |
| `--gateway` | `http://localhost:8000` |

It needs both stacks running. The result is in [RESULTS.md](RESULTS.md#ingestion-through-a-full-provider-outage).
