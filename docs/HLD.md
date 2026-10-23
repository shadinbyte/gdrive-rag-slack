# gdrive-rag-slack: High-Level Design

| | |
|---|---|
| Status | Describes the system as built. Planned changes are listed under [Known gaps](#14-known-gaps-and-roadmap) and are not part of the design yet. |
| Scope | One Slack workspace, one Google Drive folder tree, one backend instance |
| Code | `backend/` (see `backend/README.md` for setup and the API reference) |
| Rationale | [decision-log.md](decision-log.md) explains each choice in plain language |

## 1. Problem and goals

Teams keep policies, runbooks and specs in Google Drive, then ask the same questions in Slack. This system answers those questions inside Slack, with numbered citations that link back to the Drive file. When it cannot find good evidence, it says so and pulls in a human instead of guessing.

**Goals**

- Answers grounded only in indexed Drive content, each claim cited.
- An explicit refusal path: low retrieval confidence skips the LLM and escalates to a named Slack group.
- The index follows Drive edits within minutes, without manual re-indexing.
- Slack is the only user interface.

**Non-goals**

- Multi-tenant hosting (several workspaces or customers on one deployment).
- Per-user document permissions. Everyone in the channel can get answers from everything the service account can read.
- Answering from sources other than Drive.
- Token-by-token streaming into Slack.

## 2. Assumptions and constraints

- Corpus is small to medium: hundreds to low thousands of documents. Section 11 explains where this breaks.
- Google push notifications need a public HTTPS endpoint. `changes.watch` channels expire after at most 7 days and must be renewed.
- Slack expects an HTTP response to an event within about 3 seconds, or it retries the delivery.
- All model calls (generation, embeddings, rerank) go through OpenRouter with one API key.
- The deployment runs one process with one worker. Several design choices depend on this (section 11).

## 3. System context

```mermaid
flowchart LR
    U[Slack users] -->|mention / channel message| S[Slack platform]
    S -->|Events API| SYS[gdrive-rag-slack]
    SYS -->|chat.postMessage / chat.update| S
    D[Google Drive] -->|push notification| SYS
    SYS -->|changes.list, files.get, export| D
    SYS -->|chat, embeddings, rerank| OR[OpenRouter]
    A[Operator] -->|admin API with X-API-Key| SYS
```

| External system | What we use | Failure impact |
|---|---|---|
| Slack | Events API in, Web API out | No questions in, no answers out |
| Google Drive API v3 | Service account, read-only scope; `changes.watch`, `changes.list`, file download/export | Index goes stale; existing answers still work |
| OpenRouter | LLM generation, Voyage embeddings, Voyage rerank | Queries escalate or fail; indexing fails |

## 4. Containers

```mermaid
flowchart TB
    subgraph host[Docker host]
        subgraph be[backend container]
            API[FastAPI on Granian, 1 worker]
            SCH[APScheduler thread pool]
            BM[BM25 index, in memory]
            CH[(Chroma PersistentClient, embedded)]
        end
        R[(Redis)]
        V1[[chroma_data volume]]
        V2[[redis_data volume]]
    end
    API --- BM
    API --- CH
    SCH --- CH
    CH --- V1
    API --- R
    SCH --- R
    R --- V2
```

- **Backend**: one Python 3.14 process. HTTP handling, background jobs and the BM25 index live inside it.
- **Chroma** is embedded (a library writing SQLite and index files to a volume), not a separate server.
- **Redis** holds all small shared state (section 8). Password protected, no host port exposed. Only plain data structures are used, so no Redis modules are required.

## 5. Components

```
backend/app/
  main.py            wiring and lifespan only
  config.py          pydantic-settings, all tunables
  core/              redis client, rate limit, admin auth, Fernet crypto
  knowledge_store/   sole owner of Chroma, index embeddings and BM25
  modules/
    chat/            retrieval, LangGraph pipeline, /query and /retrieve
    documents/       Drive client, ingest, incremental sync, scheduler, admin routes
    slack/           signature check, dedup, event handling, formatting
    health/          liveness and status endpoints
```

**Dependency rule:** `slack -> chat -> knowledge_store <- documents`. `core` and `config` are shared by all.

| Component | Responsibility | Owns |
|---|---|---|
| `knowledge_store` | All reads and writes of indexed chunks. Every write invalidates BM25 and drops cached collection handles, so readers never see a deleted collection. | Chroma collection `gdrive_docs`, BM25 index, index embedding model |
| `chat` | Hybrid retrieval, confidence gate, answer generation | Query embedding model, rerank call, compiled graph |
| `documents` | Drive auth, full index, incremental sync, watch channel lifecycle | Drive sync keys in Redis, scheduler jobs |
| `slack` | Verify, dedupe, run the query, post the answer | Slack client, dedup keys |
| `core` | Cross-cutting concerns | Redis connection, rate-limit counters |

## 6. Key flows

### 6.1 Question from Slack

```mermaid
sequenceDiagram
    participant S as Slack
    participant API as /slack/events
    participant R as Redis
    participant BG as Background task
    participant G as LangGraph
    participant OR as OpenRouter

    S->>API: event (signed)
    API->>API: verify HMAC + timestamp age
    API->>R: SET slack:dedup:{event_id} NX EX
    API-->>S: 200 (within 3s)
    API->>BG: schedule process_slack_event
    BG->>S: placeholder "Looking into it..."
    BG->>G: run_query(query, thread_id, use_sol)
    G->>G: BM25 + vector search
    G->>OR: rerank top 30 candidates
    alt confidence >= threshold
        G->>OR: chat completion with numbered context
        opt generation fails
            G->>G: escalate with error reason
        end
    else below threshold, rerank outage or retrieval error
        G->>G: escalate (no LLM call)
    end
    BG->>S: chat.update with answer + citations or escalation mention
```

Notes:

- The HTTP handler does only verification, dedup and hand-off. Retrieval and generation run in FastAPI's threadpool after the response is sent.
- The graph is stateless: each message is answered on its own. `thread_ts` only labels the request in logs and responses.
- The phrase `use sol` in a message switches that single request to the upgrade model. The choice travels in graph state, never in shared settings.

### 6.2 Retrieval pipeline

| Step | Detail |
|---|---|
| 1. Lexical | BM25 over all chunks, top 15. Lowercase whitespace tokens. |
| 2. Semantic | Chroma cosine search with the query embedding, top 15 |
| 3. Fuse | Reciprocal Rank Fusion, k = 60. Rank-based, so BM25 and cosine scores need no normalization. |
| 4. Trim | Keep 30 fused candidates, cut each to about 500 words to bound rerank cost |
| 5. Rerank | Voyage rerank, top 5 |
| 6. Confidence | Top rerank relevance score x 100 |

Index and query embeddings use different Voyage 4 models (large for documents, standard for queries). This relies on the Voyage 4 family sharing one embedding space. If either model is swapped for one outside that family, a full re-index is required.

### 6.3 Confidence gate

```mermaid
flowchart LR
    START --> retrieve --> confidence_check
    confidence_check -->|>= 65| generate
    confidence_check -->|< 65 or error| escalate
    generate -->|ok| END
    generate -->|error| escalate
    escalate --> END
```

- The threshold (`CONFIDENCE_THRESHOLD`, default 65) uses rerank relevance, which is comparable across queries. Raw cosine or BM25 scores are not.
- Escalation costs nothing in LLM tokens and is the main protection against confident wrong answers.
- Every escalation states its reason: low confidence, or the system error (retrieval failure, rerank outage, generation failure). The team tag comes from `ESCALATION_DEFAULT_TAG`.
- The generation prompt marks retrieved text as data, not instructions, to reduce prompt injection from document content.

### 6.4 Full index

`POST /index` (admin) loads every file under the folder tree through `GoogleDriveReader`, splits with `SentenceSplitter` (chunk 1800, overlap 180), normalizes metadata (`drive_file_id`, `file_name`, `page_number`, `last_modified`, `chunk_index`) and writes to Chroma. With `clear_existing` the collection is dropped and recreated first. Can run in the background with `?run_in_background=true`.

### 6.5 Incremental sync

```mermaid
sequenceDiagram
    participant D as Google Drive
    participant W as /drive/webhook
    participant SCH as Scheduler
    participant SY as sync_changes
    participant R as Redis
    participant KS as Knowledge store

    D->>W: notification (headers only)
    W->>W: verify channel token
    W->>SCH: add_job(id=drive_debounced_sync, +120s)
    Note over SCH: duplicate id raises ConflictingIdError, so a burst becomes one run
    SCH->>SY: run
    SY->>R: read page token and retry set
    SY->>D: changes.list until newStartPageToken
    loop each changed or retried file
        alt removed, trashed or moved out of tree
            SY->>KS: delete_file
        else modifiedTime unchanged and not a retry
            SY->>SY: skip
        else changed in scope
            SY->>KS: replace_file (insert new chunks, then delete old ones)
        end
    end
    SY->>R: save new page token and failed files as the retry set
    SY->>R: record last sync summary
```

- The notification carries no file list. The diff always comes from `changes.list`, so lost or duplicated notifications do no harm.
- The cursor is saved only after all changes are applied. A file that fails to re-index goes into a retry set and is forced through on the next run, even if Drive reports no new change for it. If `changes.list` itself fails, the cursor stays where it was.
- Re-indexing a file inserts the new chunks before deleting the old ones, so a failed load or embed leaves the previous version searchable.
- Scope is decided by comparing a file's parents with the set of folder ids under the root. That set is cached in Redis for 10 minutes and refreshed when a folder itself changes.
- A scheduler job checks the watch channel every 6 hours and renews it when less than 1 day is left (Google caps `changes.watch` at 7 days). It also runs once at startup, which registers the first channel.

## 7. Model choices

| Role | Model | Why |
|---|---|---|
| Generation, default | `openai/gpt-6-luna` | Cost and latency for routine questions |
| Generation, upgrade | `openai/gpt-6.1-sol` | Harder questions, opt-in per message |
| Index embeddings | `voyageai/voyage-4-large` | Quality where it is paid once per chunk |
| Query embeddings | `voyageai/voyage-4` | Cheaper per query, same embedding space |
| Rerank | `voyageai/rerank-2.5` | Calibrated relevance score that drives the confidence gate |

Generation models are reasoning models. Hidden reasoning tokens count against `LLM_MAX_OUTPUT_TOKENS`, and an empty completion is treated as an error.

## 8. Data model

**Chroma** (collection `gdrive_docs`, cosine): one record per chunk, holding text, embedding and metadata `drive_file_id`, `file_name`, `page_number`, `chunk_index`, `last_modified`. `drive_file_id` is the key for delete-then-reinsert.

**Redis keyspace**

| Key | Type | TTL | Purpose |
|---|---|---|---|
| `slack:dedup:{event_id}` | string | 300 s | Drop Slack redeliveries |
| `ratelimit:{class}:{ip}:{window}` | counter | 60 s | Fixed-window rate limit |
| `drive:sync:page_token` | string | none | `changes.list` cursor |
| `drive:sync:channel` | JSON | none | Active watch channel id, resource id, expiry |
| `drive:sync:last_sync` | JSON | none | Last sync outcome for `/health/last-sync` |
| `drive:sync:retry` | set | none | File ids whose last re-index failed |
| `drive:sync:folder_ids:{root}` | JSON | 600 s | Folder tree cache |
| APScheduler keys | hash/zset | none | Only when `SCHEDULER_USE_REDIS_JOBSTORE=true` |

No Redis key grows with the number of questions asked: dedup and rate-limit keys expire, and no conversation state is stored.

**In memory only:** BM25 index (rebuilt lazily from Chroma after any write or restart), Slack bot user id, compiled graph.

## 9. Security

| Threat | Control |
|---|---|
| Forged Slack events | HMAC-SHA256 over the raw body with the signing secret; requests older than 300 s rejected |
| Slack retries causing double answers | `SET NX` dedup on `event_id` |
| Forged Drive notifications | Channel token checked with a constant-time compare. A forged call can only trigger a sync, which reads from Drive anyway. |
| Unauthorized re-index or wipe | `X-API-Key` on `/index`, `/reset`, `/drive/sync`, `/drive/watch/start`, constant-time compare. Startup warns when the key is unset. |
| Abuse and cost spikes | Per-IP fixed-window limits per endpoint class. Behind a proxy the client IP is taken from `X-Forwarded-For` at `TRUSTED_PROXY_HOPS` from the right, so forged entries are ignored. |
| Service account key at rest | Optional Fernet encryption (`SERVICE_ACCOUNT_ENCRYPTED=true`) |
| Data exposure via Drive | Read-only scope. Only the folder tree shared with the service account is visible. |
| Prompt injection inside documents | Context wrapped and labeled as data in the system prompt. This lowers the risk, it does not remove it. |
| Secrets in logs | Redis URL masked before logging |

## 10. Reliability and failure modes

| Failure | Behavior |
|---|---|
| Redis down | Rate limit and dedup fail open (requests go through, possible double answers). Sync cannot read its cursor and fails. |
| OpenRouter generation down | Request escalates with the error as the stated reason |
| Rerank down | Retrieval flags `rerank_failed`, confidence is set to 0, and the request escalates as a system error rather than as low confidence |
| Embeddings down | Retrieval fails, request escalates with an error |
| Drive API down | Sync records `error` in last-sync status and keeps its cursor; answers keep working from the current index |
| One file fails to re-index | Previous chunks stay searchable; file is retried on the next sync; status is `partial` |
| Process restart | Chroma and Redis persist on volumes. BM25 rebuilds on first query. Scheduler re-registers the renewal job. |
| Duplicate or lost Drive notifications | Harmless: debounce plus cursor-based diff |
| Slack retry storm | Dedup plus 3 s ack keeps one answer per event |

## 11. Scalability and limits

The design is deliberately single-instance:

- **BM25 lives in process memory** and is rebuilt from the full Chroma collection after every write. Two replicas would hold different BM25 states, and rebuild cost grows linearly with chunk count.
- **Chroma runs embedded** on a local volume and does not support several writer processes.
- **Concurrency** within the one worker comes from FastAPI's threadpool. Model calls are blocking HTTP calls run off the event loop, so throughput is bounded by threadpool size and OpenRouter latency, not CPU.

**Scaling path, in order of need**

1. Run Chroma in client/server mode, or move to a managed vector store, so the API process becomes stateless.
2. Replace in-process BM25 with a store that does both lexical and vector search (Redis 8 Query Engine, OpenSearch, Qdrant with sparse vectors, or Postgres with pgvector plus full-text). This removes the rebuild-on-write cost and lets replicas share one index.
3. Set `SCHEDULER_USE_REDIS_JOBSTORE=true` so the debounce works across replicas.
4. Move Slack processing from in-process background tasks to a durable queue.

## 12. Deployment

- Docker Compose on one host: `backend` and `redis:8-alpine`, named volumes for Chroma and Redis.
- A reverse proxy with TLS must front the backend, with `TRUSTED_PROXY_HOPS=1`. Slack and Google both need public HTTPS URLs. ngrok is suitable only for development because its URL changes on restart, which breaks both the Slack Request URL and the Drive watch channel.
- Image built with `uv sync --frozen --no-dev` from `uv.lock`. Non-root user. Health check on `/health`.
- CI (GitHub Actions): Redis service container, then `uv sync --frozen`, ruff, mypy, pytest. A test keeps `.env.example` in sync with `config.py`.

## 13. Observability

| Signal | Where |
|---|---|
| Liveness | `GET /health` |
| Index size | `GET /health/collection` |
| Sync status and last errors | `GET /health/last-sync` |
| Per-request decisions | Logs: retrieval counts, confidence vs threshold, chosen action, requested vs served model, finish reason, completion tokens |
| Traces | LangSmith, when `LANGSMITH_TRACING` and the API key are set in the environment |

Missing today: metrics (latency, escalation rate, token spend), request ids across log lines, and alerting.

## 14. Known gaps and roadmap

| # | Gap | Effect | Direction |
|---|---|---|---|
| 1 | Slack events are processed in an in-process background task | If the process dies after acking Slack, the question is lost. Slack does not retry an event it already received a 200 for. | Durable queue (Redis Streams or a job queue) between ack and processing |
| 2 | No answer-quality evaluation | Confidence measures retrieval relevance, not answer correctness | Fixed question set with faithfulness and context-precision scoring |
| 3 | No follow-up understanding | Each message is answered alone; "what about its deadline?" lacks context | Read recent thread messages from Slack (`conversations.replies`) and rewrite the query. No server-side conversation state needed. |
| 4 | No streaming to Slack | Users wait for the full answer | Stream from the generate node, throttle `chat.update` |
| 5 | No metrics or alerting | Escalation rate, latency and spend are only visible in logs | Export counters, alert on sync errors and escalation spikes |
| 6 | Single instance | See section 11 | Scaling path in section 11 |

## 15. Key decisions

| Decision | Alternatives considered | Reason |
|---|---|---|
| Slack as the only UI | Web app | Users already ask questions there; no extra auth or frontend |
| Hybrid BM25 + vector + rerank | Vector only | Exact terms (policy codes, product names) are missed by embeddings alone; rerank gives a usable confidence score |
| RRF for fusion | Weighted score sum | No score normalization needed between BM25 and cosine |
| Escalate instead of answer on low confidence | Always answer with a caveat | A wrong cited answer costs more trust than "I don't know" |
| Push notifications plus cursor diff | Polling on a timer | Near real-time updates; notifications only wake the sync, the cursor guarantees completeness |
| Debounce through a fixed scheduler job id | Custom lock in Redis | Reuses the scheduler's own conflict check; works across replicas with the Redis job store |
| Embedded Chroma and in-process BM25 | Managed vector DB | Zero extra services for a single-tenant demo; scaling path in section 11 |
| Stateless graph, no checkpointer | LangGraph RedisSaver per Slack thread | No feature read the stored state, and it grew without bound. Slack already holds thread history if follow-ups are added. |
| Insert-then-delete per file on re-index | Delete-then-insert | A failed load or embed never removes a file from answers |
| OpenRouter for all models | Direct provider SDKs | One key, one billing account, models switchable by config |
