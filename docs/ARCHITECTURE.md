[← Back to README](../README.md)

# Architecture

How papers become a knowledge graph and a vector index, how a question becomes a cited answer, and the design
decisions behind it.

## System

```
+---------------------+  POST /ask, GET /search, /graph, /entity  +------------------------------+
|  API clients        | ----------------------------------------> |  FastAPI (backend/app/api)   |
|  - Streamlit UI     |  POST /ingest (202 + job), GET /ingest/id |  - optional X-API-Key        |
|    (127.0.0.1:8501) | <---------------------------------------- |  - 127.0.0.1:8002 -> 8000    |
|  - Research         |                                           |  - 503 + Retry-After when    |
|    Assistant        |                                           |    the gateway is down       |
|  - curl, CLI        |                                           +---------------+--------------+
+---------------------+                                                           |
                                                     QueryPipeline (one set of clients and pools)
                                                                                  |
          +------------------------------+------------------------+--------------+-------------+
          |                              |                        |                            |
          v                              v                        v                            v
+--------------------+   +---------------------------+  +---------------------+   +----------------------+
| LLM gateway        |   | Neo4j 5.26                |  | Postgres 16         |   | OpenAI embeddings    |
| (llm-net network)  |   | Paper, Author, Method,    |  | + pgvector          |   | (direct, embeddings  |
| fast:  router,     |   | Dataset, Task, Metric,    |  | - chunks + vectors  |   |  only)               |
|   graph plan,      |   | Chunk nodes; MERGE writes |  | - entity_vectors    |   +----------------------+
|   chitchat         |   | - 8 query templates       |  | - extraction_cache  |
| smart: answer,     |   | - every fact carries the  |  | - routing_log       |
|   repair           |   |   chunk ids it came from  |  | HNSW cosine indexes |
| bulk:  extraction  |   +---------------------------+  +---------------------+
|   jobs (queued,    |                \______ same chunk ids in both stores ______/
|   Idempotency-Key) |
+--------------------+
```

## How ingestion flows

```
 arXiv query
    |
    v
 [1 fetch_arxiv] --> data/papers.jsonl   (title, authors, date, abstract)
    |
    v
 [2 chunking] -----> data/chunks.jsonl   (up to 1000 characters, 150 overlap, ids like 2405.13002:0)
    |
    v
 [3 extractor] ----> for each chunk without a cached extraction:
    |                  gateway job, class "bulk", X-Feature kg-extraction, Idempotency-Key per chunk
    |                  -> forced tool call -> Pydantic validation against the ontology
    |                  -> retry with the error as a hint -> optional escalation (EXTRACT_FALLBACK_CLASS)
    |                  -> clean (confidence >= MIN_EXTRACT_CONF, generic names dropped)
    |                  -> extraction_cache (Postgres)
    v
 [4 resolve] ------> data/merges.jsonl   (one canonical node per entity, aliases kept)
    |
    v
 [5 load] ---------> Neo4j: MERGE papers, authors, entities, relations, chunks, MENTIONS
    |                Postgres: upsert chunk vectors and entity vectors
    v
 [6 verify] -------> 6 cross-store checks (chunk counts match, every chunk has a vector, every
                     evidence id exists, no orphan entities, no chunk without a paper, ...)
```

The `fetch_arxiv` CLI replaces the corpus in `data/` with the papers it fetched, and `ingest/loader.py` runs steps 3 to 6.
`POST /ingest` runs steps 1 to 5 in a background job: it adds the new papers to the existing corpus, extracts every chunk that is not cached yet (so an interrupted ingest resumes), resolves over
the whole corpus, and loads both stores without resetting them.

### The ontology

`ontology.py` fixes what the graph may contain. The model may create only 4 entity types and 8 relation types, each
with fixed endpoints; `Paper` and `Author` come from arXiv metadata only. `ONTOLOGY_VERSION` (now `v3`) is part of
the extraction cache key, so changing the ontology forces re-extraction.

| Relation | From | To | Source |
|---|---|---|---|
| `AUTHORED` | Author | Paper | metadata |
| `PROPOSES`, `USES` | Paper | Method | model |
| `INTRODUCES` | Paper | Dataset | model |
| `IMPROVES_ON` | Method | Method | model |
| `EVALUATED_ON` | Method | Dataset | model |
| `ADDRESSES` | Method | Task | model |
| `FOR_TASK` | Dataset | Task | model |
| `MEASURED_BY` | Method | Metric | model |

### Entity resolution

Each name, most frequent first, is compared only with the canonical names found so far, so merges cannot chain:

| Rule | Result |
|---|---|
| Same normalised name | merge |
| Acronym pair (for example "RAG" and "Retrieval-Augmented Generation") | ask the judge model, whatever the score |
| Embedding similarity 0.95 or higher (`resolve_threshold`) | merge |
| Similarity from 0.80 to 0.95 (`resolve_grey_low`) | ask the judge model (only when `RESOLVE_JUDGE_CLASS` is set) |
| Anything lower, or a failed judge call | new canonical node |

## How a question flows

1. **Route** (`query/router.py`, class `fast`). A forced tool call returns a route (`chitchat`, `vector`, `graph`
   or `both`), a confidence and a search query. Below 0.6 confidence, or on any error, the route becomes `both`.
2. **Chitchat** gets one short reply and no retrieval.
3. **Graph search** (`query/graph_search.py`), for `graph` and `both`:
   - the planner (class `fast`) picks one of 8 templates and names the entities in the question
   - the linker maps each name to a node id: exact name or alias first, then embedding similarity of 0.90 or higher
   - code renders the template (label checked against the ontology, hops clamped to 1 to 3) and runs it with
     parameters
   - if planning fails, no template fits, no name links, or the query returns nothing, a fallback takes the
     neighbourhoods of the entities nearest the whole question (similarity 0.48 or higher)
   - facts are de-duplicated and capped at 60
4. **Vector search** (`query/vector_search.py`), for `vector` and `both`, and as a safety net when a `graph` route
   finds no facts: the top `k` chunks by cosine similarity (HNSW). The question is embedded at most once.
5. **Nothing found:** a fixed reply that says what the assistant can answer. No model call is spent.
6. **Context** (`query/answer.py`): a `GRAPH FACTS:` block (one line per fact with up to 3 evidence ids), then a
   `PASSAGES:` block (`[chunk_id] text`): vector hits first, then up to 10 chunks cited by facts.
7. **Answer** (class `smart`): the system prompt allows only the context, a citation on every claim, and no
   refusals. When the papers do not cover the question, the answer says so and answers the closest one they do.
8. **Citation check:** every cited id must be a passage in the prompt, and an answer with no citations fails. On
   failure, one repair call lists the allowed ids. If it still fails, invalid ids are stripped and `citations_ok` is
   false.
9. **Log:** one `routing_log` row per question: route, template, latency, citation status, and the gateway's
   provider and cost.

### The graph query templates

| Template | Answers |
|---|---|
| `entity_neighborhood` | everything within N hops of one entity ("tell me about X") |
| `improvement_chain` | chains of `IMPROVES_ON` around a method, in both directions |
| `improvers_of_method` | methods that improve on X, the papers proposing them, and what they were evaluated on |
| `methods_on_dataset` | methods evaluated on a dataset, the papers proposing them, and the paper that introduced the dataset |
| `method_evaluations` | datasets a method was evaluated on, the metrics it was measured by, and the tasks it addresses |
| `shared_datasets` | datasets two methods were both evaluated on |
| `methods_for_task_on_dataset` | methods that address a task and were evaluated on a dataset |
| `author_methods` | an author's papers and the methods those papers propose |

## How model calls reach a provider

Every chat call goes through the [gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) and names
a **request class**, never a model. The gateway picks the provider, retries and fails over. Embeddings call OpenAI
directly.

| `X-Feature` | Request class | Used for |
|---|---|---|
| `kg-extraction` | `bulk` | entity and relation extraction, as queued gateway jobs with one `Idempotency-Key` per chunk |
| `entity-resolution` | `RESOLVE_JUDGE_CLASS` | the judge for borderline and acronym entity pairs |
| `query-router` | `fast` | choosing the route |
| `chitchat` | `fast` | replies to non-research messages |
| `graph-plan` | `fast` | choosing a graph template and its entities |
| `answer` | `smart` | the answer and its one repair |

- The extraction `Idempotency-Key` is `{doc_hash}:{chunk_id}:{ONTOLOGY_VERSION}`, with a `:retryN` suffix on retries,
  so a resubmitted chunk returns the same gateway job.
- When the gateway reports every provider degraded, `POST /ask` returns `503` with `Retry-After: 10` instead of a `500`.

## Key design decisions

**Graph and vectors share chunk ids.** Every fact carries the ids of the chunks it was extracted from, and those
chunks are the same rows that vector search returns. A graph fact can therefore be cited with the same passage id as
a vector hit, and the citation check treats both the same way.

**The model never writes Cypher.** It picks a template and names entities. Code links the names, checks labels and
clamps hops. The same plan always runs the same query.

**Output is validated, never trusted.** Extraction, routing and planning use forced tool calls whose arguments are
validated with Pydantic. An invalid extraction is retried with the error as a hint.

**Only text the model saw is citable.** A fact line shows an evidence id only when that chunk's text is also in the
prompt, so the model cannot cite a chunk it has seen only the id of.

**Re-running is free and safe.** Extractions are cached by ontology version, request class, paper title and chunk
text. Graph writes are MERGEs batched with UNWIND, vector writes are upserts, and gateway jobs are idempotent.

**Never refuse.** A refusal gives the user nothing to act on. The answer instead states what the papers do not cover
and answers the nearest question they do.

## What did not work

From comments in the code and the commit history:

**A low entity-link threshold.** With a 0.6 cutoff, "Self-RAG", which was not in the graph, linked to "RAG" at 0.88.
The threshold is now 0.90, and exact names and aliases are tried first. The question-level fallback keeps its own,
lower cutoff (0.48), because a whole question scores lower against an entity name than one name against another.

**Auto-merging at 0.90 similarity.** On the first corpus every auto-merge between 0.90 and 0.92 was wrong, for
example "unsupervised fine-tuning" merged into "supervised fine-tuning". The threshold is now 0.95, and the
0.80 to 0.95 band goes to the judge model.

**Finding acronyms by embedding.** "RAG" and "Retrieval-Augmented Generation" embed far apart (about 0.36), so the
embedding check never matched them. Acronym pairs now go to the judge model whatever their score.

**Too few evidence chunks.** With 6 extra chunks fetched for graph facts, a fact's real evidence was sometimes cut,
and the model cited a neighbouring chunk for it instead. The cap is now 10.

**Showing ids without their text.** An early context listed evidence ids on facts even when that chunk's text was not
in the prompt, so the model could cite a passage it had never read. Facts now show only ids whose text is included.

**`localhost` on Windows.** It tries IPv6 first and hung, because Docker publishes the ports on IPv4 only. Defaults use
`127.0.0.1`.

**Cache keys tied to a model name.** Before the gateway, extraction cache keys used the model name. Moving to request
classes would have re-extracted, and paid for, every chunk. `migrate_legacy_keys` copies old entries to the new keys.

**Groq as the gateway's first-choice provider.** The router and graph planner failed with `tool_use_failed` on every
question (so every route fell back to `both`), one answer was cut off mid-citation, and two questions failed with
`503` under rate limits. With NVIDIA NIM first in the gateway, the same 5 questions ran with no errors and real
routes.

## Stack

| Layer | Technology |
|---|---|
| Knowledge graph | Neo4j 5.26, Python driver |
| Vector store | Postgres 16 with pgvector, HNSW cosine indexes, SQLAlchemy and psycopg |
| Chat model calls | the self-healing LLM gateway over httpx, request classes `fast`, `smart`, `bulk` |
| Embeddings | OpenAI embeddings API |
| Paper source | the `arxiv` Python package |
| API | FastAPI with Uvicorn |
| UI | Streamlit with Graphviz charts |
| Validation and settings | Pydantic, pydantic-settings |
