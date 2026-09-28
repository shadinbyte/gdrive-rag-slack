> **Decision log 2026-10-24 (supersedes older text below)**
> - Models: default `openai/gpt-6-luna`, upgrade `openai/gpt-6.1-sol`, trigger phrase `use sol`. All `terra` / `gpt-5.6-*` mentions below are historical.
> - `openai/gpt-6.1-luna` does not exist (rumour only, verified 2026-10-24). Do not use it.
> - `LLM_MODEL_UPGRADE == LLM_MODEL` ("closed" in section 12) is reopened by the owner: the two models are now distinct.
> - Real `.env` must be updated by the owner (Rule #1); only `.env.example` and `config.py` defaults were changed.

# gdrive-rag-slack — Compact Context Summary

> Ei summary-ta self-contained. Je kono LLM eita porle project-er full context pabe. Kono secret/value ekhane nei, shudhu names ar purpose.

---

## 1. Project Overview

- **Ki eta:** Slack bot, ja Google Drive folder-er upor RAG kore proshner uttor dey (cited answers).
- **Stack summary:** FastAPI + LangGraph orchestration, hybrid retrieval (BM25 + Chroma vector, RRF fusion, Voyage rerank), Slack Events, Drive push-notification webhooks (live sync), admin auth, Redis-backed rate limiting.
- **Repo root:** `C:\Users\user\Desktop\Working\gdrive-rag-slack` (Windows host, PowerShell). Backend code `backend/` er moddhe.
- **Purpose:** Freelance/portfolio flagship demo ("AI knowledge assistant inside Slack", SMB niche).
- **Status:** Code-complete (Phase 0–6) ar locally live-verified. **Public deploy hoyni, demo video nei.**

---

## 2. Tech Stack (verified versions)

| Area | Detail |
|---|---|
| Runtime | Python 3.13 (`>=3.12`), uv 0.11.7, Docker 29.7.2, Compose v5.5.0 |
| API | fastapi 0.141.1, uvicorn 0.52.4, pydantic 2.13.5 |
| Orchestration | langgraph 1.2.11, langgraph-checkpoint-redis 0.5.2 |
| RAG | llama-index-core 0.14.24, llama-index-readers-google 0.7.3, llama-index-embeddings-openai-like 0.3.1, llama-index-vector-stores-chroma 0.5.5, chromadb 1.5.9 |
| Infra libs | redis-py 7.4.1, apscheduler 3.11.3, slack-sdk 3.44.0, cryptography 50.0.1, httpx 0.28.1, openai SDK 1.109.1 |
| Dev | pytest 9.1.1, ruff 0.16.5, mypy 2.3.1 |
| Redis | `redis:8-alpine` (RediSearch lagbe `RedisSaver`-er jonno; plain `redis:alpine` hole silently `MemorySaver`-e fallback kore) |

**LLM provider: OpenRouter** (`https://openrouter.ai/api/v1`)
- Chat: `openai/gpt-5.6-luna` (default); `openai/gpt-5.6-terra` ("use terra" likhle). Currently `LLM_MODEL_UPGRADE == LLM_MODEL` (user-er intentional choice, no-op).
- Embeddings: `voyageai/voyage-4-large` (index), `voyageai/voyage-4` (query), 1024 dims.
- Rerank: `voyageai/rerank-2.5`.
- `voyageai` OpenRouter account-er **Allowed Providers**-e add korte hoyechilo (na hole 404). Ekhon resolved.
- Voyage models `/models` list-e dekha jay na (expected); live call diye verified.

---

## 3. Repo Layout

```
.
├── .env, .env.example, .gitignore
├── docker-compose.yml          # backend + redis (redis-er host port mapping nei)
├── service-account.json        # plaintext (SERVICE_ACCOUNT_ENCRYPTED=false)
├── README.md                   # Status section ache
├── IMPLEMENTATION_STATUS.md    # bug log #1-15 + phase history
├── scripts/encrypt_service_account.py
├── .github/workflows/ci.yml
└── backend/
    ├── pyproject.toml, uv.lock, Dockerfile, .dockerignore
    ├── app/
    │   ├── main.py            # routes, lifespan
    │   ├── config.py          # Pydantic Settings
    │   ├── auth.py            # X-API-Key admin check
    │   ├── graph.py           # LangGraph + RedisSaver
    │   ├── retrieval.py       # hybrid retrieval + rerank
    │   ├── drive_service.py   # Drive auth, load/chunk/index, incremental sync
    │   ├── slack_service.py   # events, dedup, escalation mentions
    │   ├── rate_limit.py      # Redis INCR/EXPIRE, fail-open
    │   ├── redis_client.py
    │   └── scheduler.py       # APScheduler: watch renewal, debounced sync
    └── tests/                 # 43 tests
```

---

## 4. Architecture / Request Flow

**Retrieval:** query → BM25 + Chroma vector → RRF fusion → candidate truncate → Voyage rerank (`POST /api/v1/rerank`) → top-k + confidence. `top_n` call parameter hishebe pass hoy (race condition avoid korte).

**Query graph:** `retrieve → confidence_check → generate | escalate`
- Threshold = **65** (rerank score ×100).
- Below → `escalate`, **LLM call hoy na**, Slack mentions (`ESCALATION_MENTIONS_JSON`) e route.
- At/above → `generate`, numbered citations shoho LLM answer.

**Endpoints:**
- `POST /index` (admin) · `POST /retrieve` · `POST /query`
- `POST /slack/events` · `POST /drive/webhook`
- `POST /drive/sync` (admin) · `POST /drive/watch/start` (admin)
- `DELETE /reset` (admin, idempotent)
- `GET /health`, `/health/collection`, `/health/last-sync`

**Auth/Rate limit:** `X-API-Key` (`ADMIN_API_KEY`); Redis rate limit per client per class (`query`/`admin`/`slack`), Redis down hole fail-open.

**Sync:** `scheduler.py` watch channel renew kore + webhook event-e debounced incremental sync. `sync_changes()` Drive `modifiedTime` diff diye unchanged file skip kore (bug #15 fix-er por properly kaj kore).

**Service account:** `GOOGLE_SERVICE_ACCOUNT_JSON` (plaintext/Fernet-encrypted) → parsed dict `_sa_info` cache → `GoogleDriveReader(service_account_key=<dict>)`, Shared Drive hole `drive_id=` shoho.

---

## 5. Configuration (`.env` key names only)

- **Drive:** `GOOGLE_DRIVE_FOLDER_ID`, `GOOGLE_DRIVE_SHARED_DRIVE_ID` (empty = normal folder), `GOOGLE_DRIVE_CHANNEL_TOKEN`, `GOOGLE_SERVICE_ACCOUNT_JSON`, `SERVICE_ACCOUNT_ENCRYPTED`, `FERNET_KEY`, `DRIVE_WEBHOOK_URL` (ekhon ngrok — dev-grade, restart-e mara jay)
- **Slack:** `SLACK_BOT_TOKEN`, `SLACK_SIGNING_SECRET`, `ESCALATION_MENTIONS_JSON` (optional)
- **LLM:** `OPENROUTER_API_KEY`, `LLM_MODEL`, `LLM_MODEL_UPGRADE`, `EMBED_INDEX_MODEL`, `EMBED_QUERY_MODEL`, `RERANK_MODEL`
- **Infra:** `REDIS_URL` (template `redis://:${REDIS_PASSWORD}@redis:6379` — **by design**), `REDIS_PASSWORD`, `ADMIN_API_KEY`, `CHROMA_PERSIST_DIR`, `SCHEDULER_USE_REDIS_JOBSTORE`
- **Observability:** `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (`.env`-e duplicate ache, last wins)

**Known state:** shob critical key set ar valid. OpenRouter usage session-1 sheshe $4.74, no spend cap.

---

## 6. Operating Rules (continue korar jonno hard constraints)

1. **`.env`, secrets, infra config (docker-compose.yml, credentials) explicit instruction chhara modify korbe na.** Generic "sob complete koro" authorization noy.
2. **Git touch korbe na** (no commit/push) — user manually kore.
3. **Secret kokhono print/log korbe na** — shudhu structure/length/presence verify.
4. Real/live verification prefer koro, kintu cost minimal rakho; real Drive watch registration ba paid LLM call hole bole dao.
5. Bug-er root cause **installed package source** theke khuje bar koro, tarpor app bug vs environment quirk decide koro.

---

## 7. Current Status: Deploy-ready (caveats shoho)

**Live-verified (2026-09-07):**
- Drive SA auth ✅ · OpenRouter (5 model) ✅ · Redis 8 + real `RedisSaver` ✅ · Slack `auth_test` ✅ · Admin auth (`/reset` no key → 401) ✅
- Scheduler boot ✅ · Docker Compose build + both containers healthy, 0 log errors ✅
- Full pipeline: `/index` → 3 docs, 23 chunks, 12.6s · `/retrieve` → real `file_name` + `drive_file_id` · `/query` → generate, confidence 87.5, 5 correct citations; generic query 57.4 → escalate ✅ · `/drive/sync` ×2 → `changed_count=0`, cursor persisted ✅ · Chroma `last_modified` = real Drive `modifiedTime` ✅

**RAG evaluation nei.** Ground-truth Q/A set ba RAGAS-style harness repo-te nei. Je score ache (87.5/57.4) shey ta **retrieval-confidence proxy**, answer-quality metric noy. **Kono fake score dio na.** Offer koro: 10–20 question set + RAGAS-style metrics (Faithfulness, Answer Relevancy, Context Precision), cost few dollars.

**Caveats:** shudhu Windows dev host-e verified; ngrok webhook; `service-account.json` plaintext; single-tenant/single-folder/single-workspace.

---

## 8. Bug History (15 ta, shob running code theke paoa)

| # | Bug | Fix |
|---|---|---|
| 1 | `run_query()` shared `lru_cache` Settings mutate kore model switch korto → concurrent race | `GraphState.model_override` per-invocation |
| 2 | `RedisSaver.from_url()` 0.5.2-te nei → silently `MemorySaver` | `RedisSaver(redis_url=...)` + `.setup()` |
| 3 | `async def` route-e blocking sync call (`/query`, `/retrieve`) | `run_in_threadpool` |
| 4 | Unstarted `BackgroundScheduler.add_job()` duplicate id double-book kore | `get_scheduler()` start guarantee kore |
| 5 | `/reset` fresh deploy-te 500 | `delete_collection` try/except (idempotent) |
| 6 | **Critical:** `OpenAIEmbedding` Voyage model reject kore (ValueError) | `OpenAILikeEmbedding` |
| 7 | `BackgroundScheduler(jobstores=None)` AttributeError | Real dict thakle tobei pass |
| 8 | `RedisJobStore` lambda pickle kora jay na | Module-level function |
| 9 | `rate_limit.py` `async def` + blocking Redis; Windows IPv6 ~2.1s delay-e ধরা porlo | Plain `def`; `is_duplicate_event` `run_in_threadpool`-e wrap |
| 10 | Double `.start()` → `SchedulerAlreadyRunningError` → `DRIVE_WEBHOOK_URL` set thakle crash-loop | Redundant `.start()` remove + regression test |
| 11 | `graph.py` raw `REDIS_URL` (password shoho) log korto | `redis://***@redis:6379` mask |
| 12 | Dockerfile `uv.lock` chhara; `.dockerignore` nei | `uv sync --frozen --no-dev`, `/app/.venv`, `.dockerignore` |
| 13 | `.gitignore` pattern vul (`.encrypted` vs `.enc`) | `service-account.json.enc*` |
| 14 | **Critical:** SA JSON `credentials_path` hishebe gelo (OAuth client secrets bhebe) → `/index` fail | `service_account_key=<dict>` (+`drive_id`) + regression test |
| 15 | **Critical:** reader 0.7.3 spaced metadata keys (`"file id"`, `"file path"`, `"modified at"`...) use kore; code `file_id`/`file_name`/`modifiedTime` khujto → `file_name=unknown`, empty id, sync shob reindex | Reader keys first priority; legacy fallback rakha; regression test |

**Recurring pattern:** async code-e blocking sync call (#3, #9). Ruff-er `ASYNC` ruleset cover kore kina verify kora hoyni.

---

## 9. Test Suite

- **43/43 pass**, ruff clean, mypy clean.
- Breakdown: security 7, slack_service 13, graph 2, scheduler 5, drive_sync 8, embeddings 2, concurrency 1, retrieval 4.
- Live Redis lage: `REDIS_URL=redis://127.0.0.1:6379` (**`localhost` na**).
- CI: `redis:8-alpine` service container → `uv sync --frozen --group dev` → ruff → mypy → pytest.

---

## 10. Environment Gotchas

- **Windows `localhost` Redis ~2.1s slow** (IPv6 `::1` age try kore). Always `127.0.0.1` (~0.011s).
- Compose `redis`-er host port mapping nei. Test-er jonno separate container **`rag-test-redis`** (`redis:8-alpine`, `127.0.0.1:6379`) chalu ache — **user-er permission chhara remove korbe na.**
- Shell: PowerShell; `rtk` wrapper ("No hook installed" message ignorable), agent runtime `opencode`, scratch dir `C:\Users\user\AppData\Local\Temp\opencode\`.
- Root-level `chroma_data/` abar dekhle safe to delete (real index named Docker volume-e).

---

## 11. Uncommitted File Changes

- **Session 1:** `rate_limit.py`, `main.py`, `scheduler.py`, `graph.py`, `drive_service.py`, `Dockerfile`, `.dockerignore` (new), `.gitignore`, `tests/test_scheduler.py`, `tests/test_drive_sync.py`
- **Session 2:** `drive_service.py`, `retrieval.py` (comment cleanup), `tests/test_drive_sync.py`, `IMPLEMENTATION_STATUS.md`, `.github/workflows/ci.yml`, `README.md`, handoff doc
- `.env` ba git operation kono session-e hoyni.

---

## 12. Open Items (priority order)

1. 🔴 **Git repo status confirm koro.** Duto session-i `.git/` detect kore ni → 15+ file change-er version control nei hote pare. Na thakle `git init` propose koro.
2. User ei file-gulo commit korbe (§11).
3. *(Optional, low)* Session-2 changes-er reviewer/audit pass.
4. *(Optional, high-value)* Client hunting hole: RAG eval build, real HTTPS-e deploy, ngrok replace, demo video.
5. ⛔ **Closed, user na bolle re-raise korbe na:** `REDIS_PASSWORD` rotation, `LANGSMITH_*` dedup, `LLM_MODEL_UPGRADE` value.

---

## 13. Commercial Opinion (GLM 5.3 Flash session theke)

- Verdict: **top-quartile portfolio material**, kintu local machine-e pore thakle market value zero.
- Pitch: *"Slack-e company docs-er upor proshno koro, cited answer pao, unsure hole human-ke escalate hoy"* (SMB market ~$2,000–$10,000).
- Differentiators: hybrid retrieval + rerank, live Drive sync, rate limit, auth, 43 tests, CI, 15-bug root-cause log.
- **Pre-launch plan:** (1) $10–20/mo VPS-e deploy + 2–3 min video (query → cited answer → Drive doc edit → updated answer); (2) permanent HTTPS webhook; (3) single-tenant deliver, multi-workspace extra scope; (4) 10–20 question eval set.

---

## 14. Slack Setup & Usage Guide (second doc)

Slack-ই ekmatro interface (separate web UI nei).

**Setup steps:**
1. **Index:** admin key diye `POST /index`. Na korle bot shob query-te "No relevant information found" dey.
2. **Slack App (one-time):** Event Subscriptions on, Request URL = `https://<public-url>/slack/events`; bot events: `app_mention`, `message.channels`; scopes: minimum `chat:write`, `app_mentions:read`; `.env`-e `SLACK_BOT_TOKEN` + `SLACK_SIGNING_SECRET`, backend restart.
3. **Invite:** `/invite @bot` dedicated channel-e (e.g. `#company-docs`); busy/general channel avoid koro (ambient message-e reply korte pare).
4. **Behavior:** `@bot <question>` ba dedicated channel-e plain message → `🧠 Looking into it…` placeholder → edit hoye answer + numbered Drive citation links. Low confidence → LLM skip, `ESCALATION_MENTIONS_JSON` tag.
5. **Stronger model:** message-e `use terra` likhle `gpt-5.6-terra` (phrase prompt theke strip hoy; ekhon config-e same model, tai effect nei).

**Immediate checklist:**

| Step | Status | Action |
|---|---|---|
| `.env` | Almost done | Keys verify |
| ngrok | Previously done | Restart, notun URL `.env`-e (`DRIVE_WEBHOOK_URL`) |
| Event Subscriptions | ❌ Pending | Notun ngrok URL + `/slack/events` set |
| Run Index | ❌ Pending | `POST /index` |
| Invite Bot | ❌ Pending | `/invite @bot` |

**Next 5 steps:** ngrok start → Slack Request URL update → backend running rakho → `POST /index` → bot invite kore Slack-e test.

---
