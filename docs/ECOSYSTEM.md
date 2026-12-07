[← Back to README](../README.md)

# The connected projects

This repo is one of four projects that work as a single system: one keeps every model call running, one researches
the live web, one answers from a knowledge graph of papers, and one measures answer quality.

```
                       ┌─────────────────────────────────────┐
                       │   Self-Healing LLM Gateway          │
                       │   NVIDIA NIM · OpenAI · Gemini      │
                       │   breakers, failover, cost per call │
                       └──────────▲───────────────▲──────────┘
                    every LLM call│               │every chat call
                                  │               │
 ┌────────────────────────────────┴──┐   POST   ┌─┴─────────────────────────────┐
 │ Multi-Agent Research Assistant    │  /ask    │ Graph RAG                     │
 │ live web research, cited reports  ├─────────►│ (this repo)                   │
 │                                   │ optional │ arXiv papers in Neo4j +       │
 └───────────────────────────────────┘ 2nd      │ pgvector, cited answers       │
                                       source   └──────────────┬────────────────┘
                                                               │ exported answers
                                                               ▼
                                                ┌───────────────────────────────┐
                                                │ LLM-as-judge (in progress)    │
                                                │ rubric scoring, human         │
                                                │ calibration in Postgres       │
                                                └───────────────────────────────┘
```

| Project | Job | State | Repo |
|---|---|---|---|
| **Graph RAG** | Answers questions about arXiv papers with a knowledge graph plus vector search | working | this repo |
| **Multi-Agent Research Assistant** | Researches any question on the live web and returns a cited report | working | [Multi-agent-research-assistance](https://github.com/HarshaVardhanRobba/Multi-agent-research-assistance) |
| **Self-Healing LLM Gateway** | Keeps model calls running through provider outages and attributes their cost | working | [Self-healing-LLM-gateway](https://github.com/HarshaVardhanRobba/Self-healing-LLM-gateway) |
| **LLM-as-judge** | Scores answers against a rubric, calibrated against human labels | in progress | [LLM-as-judge](https://github.com/HarshaVardhanRobba/LLM-as-judge) |

## Self-Healing LLM Gateway

An OpenAI-compatible gateway in front of several model providers. It trips a circuit breaker per provider when one
degrades, reroutes traffic, checks for recovery, queues deferrable work as jobs with idempotency keys, and records the
cost of every call by tenant and feature.

**How this repo uses it.** Every chat call goes through it under the `graph-rag` tenant. Each call names a request
class instead of a model and sends its purpose as `X-Feature`:

| Feature | Class | How it is sent |
|---|---|---|
| `kg-extraction` | `bulk` | queued job, one `Idempotency-Key` per chunk |
| `entity-resolution` | `RESOLVE_JUDGE_CLASS` | chat call (only when the judge is on) |
| `query-router`, `graph-plan`, `chitchat` | `fast` | chat call |
| `answer` | `smart` | chat call |

Embeddings are the one exception: they go straight to OpenAI. The gateway's provider and cost for each question are
written to this repo's `routing_log` table.

**Measured together** (`scripts/e2e_ingest.py` in the gateway repo): with every provider broken for 90 s at the start
of an ingest, all 5 extraction jobs queued and drained after recovery, and re-running the same ingest extracted 0
chunks and changed no node counts (0 duplicate nodes, 1 gateway job per `Idempotency-Key`). See
[RESULTS.md](RESULTS.md#ingestion-through-a-full-provider-outage).

## Multi-Agent Research Assistant

Researches a question on the live web with a planner, parallel researchers, a supervisor and a writer, and returns a
report where every claim cites a checked finding.

**How it uses this repo.** It is an optional second evidence source. When its `GRAPHRAG_URL` is set, each researcher
sends its sub-question to this repo's `POST /ask` once, on its first research pass:

| This repo returns | The research assistant uses it as |
|---|---|
| `answer` (first sentence) | the finding's claim |
| the first cited passage's `text` | the finding's quote |
| that passage's `doc_id` | the source link, `https://arxiv.org/abs/<doc_id>` |
| `citations_ok` false, or `redirected` true | rejected: no finding is added |

One cited answer becomes one finding. If this repo is down, slow or returns no usable answer, the research run carries
on without it. When this repo's `API_KEY` is set, the research assistant sends the same value as its `GRAPHRAG_TOKEN`.

## LLM-as-judge

A judge model that scores answers against a written rubric (faithfulness, relevance, completeness and safety), and a
Postgres database for calibrating the judge against human labels. It is in progress.

**How it uses this repo.** It scores this repo's exported answers. `export_rag_outputs.py` runs questions through the
real pipeline and writes one row per question to `rag_outputs_and_errors/rag_outputs*.jsonl`:

| Field | Content |
|---|---|
| `question`, `bucket` | the question and its difficulty bucket |
| `context` | the exact text the answering model saw: the `GRAPH FACTS:` block, then `PASSAGES:` with `[chunk_id]` labels (from `rag_outputs_v2.jsonl` on) |
| `answer` | the answer, with its citations |
| `route`, `repaired` | the router's decision and whether the citation repair ran (from `rag_outputs_v3.jsonl` on) |

`scripts/validate_export.py` checks a file before it goes to the judge: parse errors, empty fields, rows without graph
facts, counts per bucket and route, repairs, duplicates and lengths. See [TESTING.md](TESTING.md#export-validation).
