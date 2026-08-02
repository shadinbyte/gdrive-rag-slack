# 1. System Identity & Architectural Overview

* **Purpose:** A production-ready, Slack-native RAG (Retrieval-Augmented Generation) knowledge base that ingests, indexes, and monitors Google Drive documents to answer queries directly inside Slack with no custom UI.
* **Delivery & Interface:** Slack-native (`/slack/events` receiving `app_mention` and `message.channels`), backed by REST API endpoints for administrative tasks, direct hybrid retrieval, and debug queries (`/query`, `/retrieve`, `/index`, `/reset`, `/drive/sync`).
* **Deployment Model:** Containerized multi-service Docker stack (FastAPI app served by Granian on Python 3.14, plus a Redis 8 alpine container with RediSearch/RedisJSON support). Run a single Granian worker: the BM25 index and APScheduler live in-process.

---

## 2. Model & Embedding Pipeline (via OpenRouter)

* **Default Generation Model:** `openai/gpt-6-luna`
* **Upgraded Generation Model:** `openai/gpt-6.1-sol` (dynamically requested in Slack by including the trigger phrase `"use sol"`).
* **Index Embeddings:** `voyageai/voyage-4-large`
* **Query Embeddings:** `voyageai/voyage-4` (wrapped with `llama-index-embeddings-openai-like` to bypass strict OpenAI model name validation).
* **Reranking:** `voyageai/rerank-2.5`
* **Retrieval Strategy:** Hybrid search combining **BM25 text search** and **Chroma DB vector retrieval**, normalized using **Reciprocal Rank Fusion (RRF)**, and refined via Voyage reranking.

---

## 3. Core Workflow & Guardrails

1. **Ingestion & Indexing:** Service account reads Google Drive folders recursively (`list_folder_ids`), parses documents via `GoogleDriveReader`, chunks them with mapped metadata (`file id`, `file path`, `modified at`), and persists embeddings into Chroma DB.
2. **Confidence Guardrail:** LangGraph orchestrates the state graph (`retrieve → confidence_check → generate | escalate`). If the retrieval score falls below `CONFIDENCE_THRESHOLD` (default: 65.0), generation is bypassed, and the query escalates directly to human mentions configured in `ESCALATION_MENTIONS_JSON`.
3. **Real-time Drive Synchronization:** Listens for Drive push notifications (`/drive/webhook`). Uses APScheduler (`BackgroundScheduler` + `RedisJobStore`) to handle debounced sync jobs and auto-renew `changes.watch` channel registrations before their 7-day cap expires. Includes a `modifiedTime`-diff check to prevent unnecessary reindexing of unchanged files.

---

## 4. Operational Requirements, Security & Storage

* **Databases & State:**
* **Chroma DB:** Vector store for chunk embeddings.
* **Redis 8 (`redis:8-alpine`):** Stores conversation checkpoints (`RedisSaver`), deduplication keys, sync cursors, rate-limit counters, and APScheduler distributed job states.


* **Security & Auth:**
* Admin endpoints (`/index`, `/reset`, `/drive/watch/start`, `/drive/sync`) require the `X-API-Key` header matching `ADMIN_API_KEY`.
* Slack events are validated using HMAC signatures (`SLACK_SIGNING_SECRET`) and replay timestamp checks.
* Google service account credentials can be stored Fernet-encrypted at rest (`SERVICE_ACCOUNT_ENCRYPTED=true`).


* **Rate Limiting:** Fixed-window per-IP rate limiting across endpoint buckets (`query`, `admin`, `slack`), failing open if Redis is unreachable.

---

## 5. Summary API Reference

| Endpoint | Method | Auth / Protection | Purpose |
| --- | --- | --- | --- |
| `/health`, `/health/collection`, `/health/last-sync` | `GET` | Unauthenticated | Liveness, Chroma collection stats, and sync status |
| `/index` | `POST` | `X-API-Key` | Triggers full folder re-indexing |
| `/reset` | `DELETE` | `X-API-Key` | Idempotently wipes Chroma collection and BM25 index |
| `/retrieve` | `POST` | Rate-limited | Runs hybrid retrieval without generating an LLM response |
| `/query` | `POST` | Rate-limited | Executes full LangGraph RAG pipeline |
| `/slack/events` | `POST` | Slack HMAC & Rate-limited | Receives Slack app mentions and messages |
| `/drive/webhook` | `POST` | Channel token | Webhook destination for Google Drive change notifications |
| `/drive/watch/start` | `POST` | `X-API-Key` | Manually starts/registers the Google Drive watch channel |
| `/drive/sync` | `POST` | `X-API-Key` | Manually executes an incremental Drive sync pass |

## 6. Project Structure (feature-based)

```
app/
  main.py            # wiring + lifespan only
  config.py
  core/              # redis client, rate limit, admin auth, Fernet crypto
  knowledge_store/   # the one owner of Chroma + index embeddings + BM25
  modules/
    chat/            # /query, /retrieve: retrieval (RRF + rerank), LangGraph, run_query
    documents/       # /index, /reset, /drive/*: Drive client, ingest, sync, scheduler
    slack/           # /slack/events: signature check, dedup, answer formatting
    health/          # /health*
```

Dependency direction: `slack -> chat -> knowledge_store <- documents`. Every write to the knowledge store invalidates BM25 and recreates the vector handle, so callers never refresh anything by hand.
