[← Back to README](../README.md)

# Results

Every number on this page was measured on real runs. Anything not measured is listed under
[Not measured](#not-measured).

## Ingestion through a full provider outage

`scripts/e2e_ingest.py` (on the `Graph-Rag` branch of the
[gateway repo](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway)) breaks every model provider behind the
gateway (100% server errors) just before an ingest starts, for 90 seconds by default. The ingest's extraction calls
are gateway jobs (request class `bulk`, one `Idempotency-Key` per chunk), so they wait in the gateway's queue instead
of failing. After recovery the script runs the same ingest again and checks for duplicates.

| Check | Result |
|---|---|
| Every provider broken for 90 s at the start of an ingest | 5 extraction jobs queued (queue depth 5) and drained after recovery |
| Chunks extracted | 5 of 5 |
| Same ingest run again | 0 chunks extracted (all cached) |
| Node counts before and after the re-run | identical |
| Nodes sharing an id in Neo4j | 0 |
| Gateway jobs per `Idempotency-Key` | 1 (9 jobs, 9 keys) |

## Answer exports for the LLM judge

`export_rag_outputs.py` runs each question in `questions.jsonl` through the real pipeline and saves the question, the
exact context the answering model saw, the answer, and (from v3) the route and whether a repair ran. The files are in
`rag_outputs_and_errors/`.

| Export | Gateway's first-choice provider | Rows written | Errors | Notes |
|---|---|---|---|---|
| first run (only in git history, commit `a489231`) | Groq | 4 of 5 (after one retry) | 3 lines (`503`, all providers degraded) | router and graph planner failed with `tool_use_failed` on every question, so routing fell back to `both`; one answer was cut off mid-citation |
| `rag_outputs.jsonl` | NVIDIA NIM | 5 of 5 | 0 | context holds the passage texts only, without graph facts or passage ids |
| `rag_outputs_v2.jsonl` | NVIDIA NIM | 5 of 5 | 0 | context is now the exact prompt text: graph facts, then passages with their ids |
| `rag_outputs_v3.jsonl` | NVIDIA NIM | 5 of 5 | 0 | adds `route` and `repaired` |

`scripts/validate_export.py rag_outputs_and_errors/rag_outputs_v3.jsonl` (2026-12-06):

| Check | Result |
|---|---|
| Lines, JSON parse failures | 5, 0 |
| Empty context or answer | none |
| Rows without graph facts in the context | 3 of 5 (the three `vector` routes) |
| Routes | `vector` 3, `graph` 1, `both` 1 |
| Rows where the citation repair ran | 0 of 5 |
| Duplicate questions | none |
| Context length (characters) | min 2,553, median 3,978, max 13,339 |
| Answer length (characters) | min 257, median 364, max 637 |

These 5 questions are a smoke test of the export, not an evaluation set.

## The local corpus

The author's working corpus, built with the default arXiv query (`abs:"retrieval augmented generation"`). The files
in `data/` are gitignored, so a fresh clone starts empty.

| Item | Count |
|---|---|
| Papers (`data/papers.jsonl`) | 32 |
| Chunks (`data/chunks.jsonl`) | 52 |
| Entity merges from resolution (`data/merges.jsonl`) | 12 |

## Tests

124 test functions in 10 files under `backend/tests/`, collected as 146 tests. Last run (2026-12-07): 146 passed
in 7.4 s. See
[TESTING.md](TESTING.md).

## Not measured

- answer accuracy, for graph RAG and for plain vector RAG, by hop count
- latency per query and cost per query (the `routing_log` table records both for every question, but no summary has
  been made)
- the one-time cost of ingesting the corpus
- router accuracy (how often the chosen route was the right one)
- behaviour with many concurrent users
- a larger, labelled question set for the LLM judge

## Charts

> **Coming soon.** Space for charts built from measured runs.

| Chart | Shows | Data source |
|---|---|---|
| Accuracy by hop count | graph RAG vs plain vector RAG, by question type | a labelled question set scored by the LLM judge |
| Latency per query | time per route and per pipeline step | `routing_log.latency_ms` |
| Cost per query | gateway cost per question, by route and provider | `routing_log.gateway_cost_usd` |

<!--
Add the images under docs/screenshots/ and list them here:
![Accuracy by hop count](screenshots/chart-accuracy-by-hop.png)
![Latency per query](screenshots/chart-latency.png)
![Cost per query](screenshots/chart-cost.png)
-->

## Screenshots

> **Coming soon.**

| Screenshot | Shows |
|---|---|
| Streamlit chat | an answer with checked citations, its graph facts and passages |
| Explore page | the neighbourhood graph around an entity |
| Ingest job | a `POST /ingest` job log, step by step |

<!--
Add the PNGs under docs/screenshots/ and list them here:
![Answer with citations](screenshots/ui-answer.png)
![Graph view](screenshots/graph-view.png)
![Ingest job log](screenshots/ingest-job.png)
-->

## Demo video

> **Coming soon.** A short walkthrough from a multi-hop question to a cited answer and its graph.
