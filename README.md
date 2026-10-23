# gdrive-rag-slack

A Slack bot that answers questions from a Google Drive folder, with numbered citations linking back to the source files. When retrieval confidence is low it does not guess: it skips the LLM and tags a human team instead.

- Hybrid retrieval: BM25 + vector search, fused with Reciprocal Rank Fusion, then reranked.
- Live index: Drive push notifications trigger an incremental, debounced re-index of changed files only.
- Slack-native: no web UI. Admin and debug endpoints are plain REST.

System design, data flows, failure modes and known gaps: [docs/HLD.md](../docs/HLD.md).
Why each technology and design choice was made: [docs/decision-log.md](../docs/decision-log.md).

>"The pipeline is modular enough that I can adapt it to a client's own customer data and ship a working dashboard within 24 hours."


## How it works

```
Slack message -> /slack/events -> verify, dedupe, ack
             -> retrieve (BM25 + Chroma) -> RRF -> rerank -> confidence
             -> confidence >= threshold ? generate cited answer : escalate to team tag
             -> update the Slack placeholder message

Drive edit -> /drive/webhook -> debounced job -> changes.list since cursor
           -> re-index changed files, drop removed ones
```

## Stack

| Layer | Choice |
|---|---|
| API | FastAPI on Granian (one worker) |
| Pipeline | LangGraph (`retrieve -> confidence_check -> generate or escalate`) |
| Vector store | Chroma, embedded, persisted to a volume |
| Lexical search | rank-bm25, in memory, rebuilt lazily after writes |
| State | Redis: Slack dedup, rate limits, Drive sync cursor and retry set |
| Jobs | APScheduler: watch-channel renewal, debounced sync |
| Models | OpenRouter: chat, Voyage embeddings, Voyage rerank |

Exact dependency versions live in `pyproject.toml` and `uv.lock`.

## Project structure

```
backend/
  app/
    main.py            wiring and lifespan only
    config.py          all settings (pydantic-settings)
    core/              redis client, rate limit, admin auth, Fernet crypto
    knowledge_store/   sole owner of Chroma, index embeddings and BM25
    modules/
      chat/            retrieval, LangGraph pipeline, /query, /retrieve
      documents/       Drive client, ingest, sync, scheduler, /index, /reset, /drive/*
      slack/           /slack/events: signature, dedup, answer formatting
      health/          /health*
  tests/               mirrors app/ (tests/chat, tests/documents, ...)
  scripts/             encrypt_service_account.py, load_test_concurrency.py
docs/HLD.md            high-level design
```

Dependency direction: `slack -> chat -> knowledge_store <- documents`. Every write to the knowledge store invalidates BM25 and refreshes the vector handle, so callers never refresh anything by hand.

## Quick start (Docker)

1. Create a Google Cloud service account with the Drive API enabled, download its JSON key to `backend/service-account.json`, and share the target Drive folder with the service account's email (Viewer is enough).
2. Copy the env template and fill in the keys:
   ```bash
   cd backend
   cp .env.example .env
   ```
   Required: `OPENROUTER_API_KEY`, `GOOGLE_DRIVE_FOLDER_ID`, `SLACK_BOT_TOKEN`, `SLACK_SIGNING_SECRET`, `REDIS_PASSWORD`, `ADMIN_API_KEY`.
3. Start the stack:
   ```bash
   docker compose up -d --build
   curl http://localhost:8000/health
   ```
4. Build the index (the bot answers "no relevant information" until you do):
   ```bash
   curl -X POST http://localhost:8000/index \
     -H "X-API-Key: $ADMIN_API_KEY" -H "Content-Type: application/json" \
     -d '{"clear_existing": true}'
   ```

## Slack setup

1. Create a Slack app. Under **Event Subscriptions**, set the Request URL to `https://<public-host>/slack/events`. The backend answers Slack's verification challenge automatically.
2. Subscribe to bot events `app_mention` and `message.channels`.
3. Bot token scopes: `app_mentions:read`, `chat:write`, `channels:history`.
4. Install the app to the workspace, put the bot token and signing secret in `.env`, and restart the backend.
5. Invite the bot to a dedicated channel such as `#company-docs` with `/invite @your-bot`. Avoid busy general channels: with `message.channels` the bot answers every plain message in channels it belongs to.

Usage: mention the bot, or post in its dedicated channel. It posts a placeholder, then edits it into the answer with Drive links. Add `use sol` anywhere in a message to use the upgrade model for that one question. Low-confidence questions get the `ESCALATION_DEFAULT_TAG` team tag, mapped to a real Slack group through `ESCALATION_MENTIONS_JSON`.

## Live Drive sync

Set `DRIVE_WEBHOOK_URL=https://<public-host>/drive/webhook` and `GOOGLE_DRIVE_CHANNEL_TOKEN` to a long random string. On startup the scheduler registers a `changes.watch` channel and renews it before Google's 7-day limit. `POST /drive/sync` runs one sync pass manually.

Both Slack and Google need a stable public HTTPS URL. Use a reverse proxy with TLS (Caddy or Nginx) in production and set `TRUSTED_PROXY_HOPS=1` so rate limiting sees real client addresses. ngrok works for development, but its URL changes on restart, which breaks both integrations until you update them.

## API

| Endpoint | Method | Protection | Purpose |
|---|---|---|---|
| `/health` | GET | none | Liveness |
| `/health/collection` | GET | none | Chroma collection stats |
| `/health/last-sync` | GET | none | Last Drive sync outcome and errors |
| `/index` | POST | `X-API-Key` | Full re-index; `?run_in_background=true` for async |
| `/reset` | DELETE | `X-API-Key` | Wipe Chroma and BM25 (idempotent) |
| `/retrieve` | POST | rate limit | Hybrid retrieval only, no LLM call |
| `/query` | POST | rate limit | Full pipeline; same result Slack would get |
| `/slack/events` | POST | Slack signature, rate limit | Slack Events API |
| `/drive/webhook` | POST | channel token | Drive change notifications |
| `/drive/watch/start` | POST | `X-API-Key` | Register or re-register the watch channel |
| `/drive/sync` | POST | `X-API-Key` | Run one incremental sync pass |

Interactive docs: `http://localhost:8000/docs`.

## Configuration

Every setting is in `app/config.py` and documented in `.env.example`; `tests/test_config.py` fails if the two drift apart. Settings you are most likely to tune:

| Setting | Default | Effect |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | 65 | Rerank score x 100 needed to answer instead of escalating |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1800 / 180 | Chunking; changing them requires a full re-index |
| `EMBED_INDEX_MODEL` / `EMBED_QUERY_MODEL` | Voyage 4 large / standard | Changing either requires a full re-index |
| `DRIVE_SYNC_DEBOUNCE_SECONDS` | 120 | Delay that collapses bursts of Drive notifications into one sync |
| `TRUSTED_PROXY_HOPS` | 0 | Set to the number of reverse proxies in front of the app |

Service account key encryption at rest: run `scripts/encrypt_service_account.py`, then set `SERVICE_ACCOUNT_ENCRYPTED=true` and `FERNET_KEY`.

## Development

```bash
cd backend
uv sync --group dev
redis-server --daemonize yes          # tests need a real Redis
uv run ruff check app/ tests/ scripts/
uv run mypy app/
uv run pytest
```

External APIs (OpenRouter, Drive, Slack) are mocked in tests. On Windows use `REDIS_URL=redis://127.0.0.1:6379`, not `localhost`: IPv6-first resolution adds about two seconds per new connection.

Testing conventions: one test file per app module under the matching `tests/` folder. A new test covers a new behavior or a reproduced bug and is named after it. When a test fails, fix the code or that test rather than adding a replacement file.

## Limitations

Single workspace, single Drive folder tree, single backend instance. See [docs/HLD.md](../docs/HLD.md) for the scaling path and open gaps.
