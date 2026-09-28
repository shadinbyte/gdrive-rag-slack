## 1. Project Overview & Tech Stack

This is a production-hardened **RAG (Retrieval-Augmented Generation) backend** built with **FastAPI**, **LangGraph**, **Chroma DB**, **Google Drive API**, and **Slack**, orchestrated asynchronously and backed by **Redis**.

* **Core Frameworks:** FastAPI, LangGraph (`RedisSaver` checkpointer), APScheduler (`RedisJobStore`).
* **Retrieval & Embeddings:** Hybrid retrieval (BM25 + vector + rerank), using OpenRouter and Voyage AI models (via `llama-index-embeddings-openai-like` to bypass strict native model validation).
* **Integrations:** Google Drive API v3 (push notifications, recursive subfolder indexing, `modifiedTime`-diff optimization) and Slack API (`POST /slack/events` with HMAC verification, deduplication, and thread fallback).

---

## 2. Implementation Status by Phase

* **Phases 0–2 (Scaffolding & Ingestion):** FastAPI/Docker scaffolding, Google Drive ingestion (`GoogleDriveReader`), and hybrid BM25 + vector + rerank retrieval pipeline.
* **Phase 3 (LangGraph Orchestration & Confidence Guardrail):**
* Flow: `retrieve → confidence_check → generate | escalate`.
* Configurable `CONFIDENCE_THRESHOLD` (default 65.0), model selection (Luna/Sol via per-invocation state overrides), and citation tracking via `POST /query`.


* **Phase 4 (Slack Integration):**
* Features: HMAC signature & timestamp verification, `url_verification` handshake, Redis-based event deduplication, mention stripping, thread fallback, and escalation mapping (`ESCALATION_MENTIONS_JSON`).
* *Deferred:* Phase 4b (token-level Slack streaming).


* **Phase 5 (Google Drive Sync):**
* Real-time push notifications (`changes.watch/getStartPageToken/list`), recursive subfolder crawling (`list_folder_ids`), change sync logic (`sync_changes()`), and APScheduler background recurring renewal (6h interval) with debounced one-off sync jobs.


* **Phase 6 (Hardening & Security):**
* **Admin Auth:** API key enforcement (`X-API-Key`) on `/index`, `/reset`, `/drive/watch/start`, and `/drive/sync`.
* **Rate Limiting:** Redis fixed-window per-IP rate limiter across endpoint classes (`query`, `admin`, `slack`), failing open if Redis is unavailable.
* **Encryption-at-Rest:** Fernet encryption for service account credentials (`SERVICE_ACCOUNT_ENCRYPTED=true`) with CLI verification (`scripts/encrypt_service_account.py`).
* **Sync Optimization:** `modifiedTime`-diff skips reindexing for unchanged files.
* **Distributed Scheduler:** Redis-backed APScheduler jobstore ensuring correct multi-replica behavior.
* **Concurrency:** Validated non-blocking event loop execution under parallel load.

---

## 3. Critical Architectural Fixes & Lessons Learned

Fifteen significant issues were caught and resolved during live integration testing:

1. **Model Override Safety:** Moved model choice from a shared singleton `lru_cache` to per-invocation `GraphState.model_override` to prevent race conditions during concurrent requests.
2. **Redis Checkpointer Initialization:** Replaced non-existent `RedisSaver.from_url()` with direct instantiation (`RedisSaver(redis_url=...)` + `.setup()`).
3. **Async Event Loop Protection:** Wrapped blocking sync calls in `fastapi.concurrency.run_in_threadpool` and ensured Redis/sync dependencies run off the main event loop.
4. **APScheduler Duplicate Job Protection:** Ensured background schedulers are explicitly started before registering jobs (`get_scheduler()`), avoiding silent double-booking.
5. **Idempotent Reset:** Wrapped Chroma collection deletion in `try/except` to prevent 500 errors on fresh deployments.
6. **Voyage Model Embedding Bypass:** Standard `OpenAIEmbedding` enforces a hardcoded enum check that broke non-OpenAI models (`voyageai/voyage-4`). Switched to `OpenAILikeEmbedding` (`llama-index-embeddings-openai-like`).
7. **APScheduler Jobstore Config:** Prevented `AttributeError` by passing the `jobstores` kwarg only when a valid dictionary is present.
8. **Service Account Key Parsing:** Fixed `GoogleDriveReader` failures by passing parsed service account dictionaries (`service_account_key=...`) rather than raw client secret paths.
9. **Reader Metadata Key Mapping:** Mapped `GoogleDriveReader` output keys (`"file id"`, `"file path"`, `"modified at"`) to ensure correct citation generation and prevent false-positive reindexing loops.
10. **Docker Build Pinning:** Migrated `Dockerfile` to use `uv sync --frozen --no-dev` against a locked environment.

---

## 4. Test Coverage & Operational Requirements

* **Test Suite:** 43 comprehensive `pytest` tests covering security, Slack integration, LangGraph orchestration, APScheduler behavior, Drive sync, embeddings, concurrency, and retrieval.
* **Dependencies:** Requires a live **Redis instance** for test execution (`test_drive_sync.py`, `test_slack_service.py`, `test_scheduler.py`).
* **Execution Command:**
```bash
redis-server --daemonize yes
cd backend && uv run pytest tests/ -v

```
*(Note on Windows: Use `redis://127.0.0.1:6379` instead of `localhost` to avoid IPv6 fallback delays).*
