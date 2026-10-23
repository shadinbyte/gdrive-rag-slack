# Decision Log

Every significant choice in this project, written as **What** was chosen, **Why** it was chosen over the alternatives, and **How** it is used in the code. Read the summary table if you want the short version. Read the entries if you want the reasoning.

For diagrams and data flows see [HLD.md](HLD.md). For setup see [backend/README.md](../backend/README.md).

## The project in one paragraph

Companies keep their policies, guides and specs in Google Drive, and people keep asking about them in Slack. This bot reads the Drive folder, and when someone asks a question in Slack it finds the relevant passages and writes a short answer with links to the exact source files. If it cannot find good evidence, it does not guess: it says so and tags the right team. When someone edits a document in Drive, the bot picks up the change within a few minutes on its own.

## Summary

| # | Decision | In plain words |
|---|---|---|
| 1 | Slack as the only interface | People get answers where they already ask questions |
| 2 | Every answer cites its sources | Readers can click through and check the original |
| 3 | Escalate instead of guessing | "I don't know, here is who can help" beats a confident wrong answer |
| 4 | Retrieval (RAG), not model training | Answers come from your current documents, not from what a model memorized |
| 5 | Keyword search plus meaning search | Finds both exact terms like "PTO-04" and loosely worded questions |
| 6 | Rank fusion (RRF) | A fair way to merge two differently scored result lists |
| 7 | A reranker decides confidence | A second, more careful reader scores the top passages before anything is answered |
| 8 | Strong model for documents, lighter one for questions | Pay for quality once per document, keep each question cheap |
| 9 | Chunk size 1800 tokens with overlap | Pieces big enough to keep context, small enough to stay precise |
| 10 | Cheap default model, stronger one on request | Most questions are simple; hard ones can ask for more |
| 11 | Documents treated as data, never as instructions | A malicious document cannot take over the bot |
| 12 | One gateway (OpenRouter) for all models | One key, one bill, models swappable by config |
| 13 | A small, explicit pipeline graph | Each step is visible, testable, and the failure paths are designed, not accidental |
| 14 | Drive pushes changes; the bot does not poll | Updates arrive in minutes without constant API calls |
| 15 | Bursts of edits collapse into one sync | Ten quick edits cause one re-index, not ten |
| 16 | Unchanged files are skipped | Sharing a file does not trigger paid re-processing |
| 17 | New version in first, old version out second | A failed update never makes a document disappear |
| 18 | Embedded vector store, in-memory keyword index | No extra servers for a single-team deployment |
| 19 | Redis for small shared state | Fast, simple bookkeeping that survives restarts |
| 20 | Reply to Slack within 3 seconds, work afterwards | Slack never thinks the bot is down and never resends |
| 21 | Deliberate failure policies | Each failure has a chosen behavior instead of a crash |
| 22 | Slow network calls kept off the main loop | One slow answer never freezes everyone else |
| 23 | Layered security | Every entry point checks who is calling |
| 24 | Code organized by feature | Each part has one job and one owner |
| 25 | Tests that pin down real bugs | Fixed bugs stay fixed |
| 26 | Reproducible builds and CI | What was tested is exactly what ships |

---

## Product decisions

### 1. Slack as the only interface

**What:** No website or app. Users mention the bot in Slack, or post in a channel the bot is in. Admin tasks use a small REST API.

**Why:** A separate knowledge portal is one more place people forget to visit. Asking in Slack is already the habit, so meeting users there removes adoption friction. It also removes a whole class of work: no frontend, no user login, no hosting a UI.

**How:** `app/modules/slack/` receives Slack events, posts a "Looking into it..." placeholder, then edits that message into the final answer. Long answers continue in the thread.

### 2. Every answer cites its sources

**What:** Answers carry numbered markers like [1], [2], and a list of links to the exact Drive files.

**Why:** An AI answer without a source is hard to trust and impossible to verify. Citations let a reader check the claim in seconds, and they make wrong answers easy to spot and report.

**How:** Each retrieved passage is numbered before it goes to the model, and the prompt requires every claim to cite those numbers. `app/modules/slack/service.py` turns the file ids into Drive links.

### 3. Escalate instead of guessing

**What:** If the best evidence scores below a threshold (65 out of 100), the bot does not call the language model at all. It replies that it is not confident and tags a configured team, such as `@support-team`.

**Why:** Language models will write a fluent answer even when the documents do not contain one. For an internal knowledge tool, one confident wrong answer about policy or pricing damages trust more than many honest "I don't know" replies. Skipping the model on weak evidence also saves money.

**How:** The `confidence_check` step in `app/modules/chat/graph.py` routes to `generate` or `escalate`. Failures also escalate, and every escalation states its reason (low confidence, retrieval error, rerank outage, generation failure). The threshold is `CONFIDENCE_THRESHOLD`; the team tag is `ESCALATION_DEFAULT_TAG`, mapped to a real Slack group through `ESCALATION_MENTIONS_JSON`.

---

## Answer quality (AI and retrieval)

### 4. Retrieval-augmented generation, not fine-tuning

**What:** The model is never trained on company documents. For each question the system searches the documents, then hands the model only the relevant passages.

**Why:** Fine-tuning bakes knowledge into the model, so every document edit would need retraining, and the model still cannot say where a fact came from. Pasting whole folders into the prompt fails on size and cost. Retrieval keeps answers current the moment the index updates, and it is what makes citations possible.

**How:** `app/knowledge_store/` holds the indexed passages; `app/modules/chat/retrieval.py` finds the relevant ones per question.

### 5. Hybrid search: keywords plus meaning

**What:** Two searches run for every question: BM25 (classic keyword matching) and vector search (matching by meaning, using embeddings).

**Why:** Each one fails where the other works. Vector search understands "time off" and "leave" as related, but can miss exact codes like "PTO-04", product names or error numbers. Keyword search finds those exactly but misses paraphrases. Running both covers the two most common ways people phrase questions.

**How:** `HybridRetriever` in `app/modules/chat/retrieval.py` takes the top 15 from each search. BM25 lives in `app/knowledge_store/bm25.py`, vectors in Chroma.

### 6. Reciprocal Rank Fusion to merge results

**What:** The two result lists are merged by rank position, not by raw score.

**Why:** BM25 scores and vector similarity scores are on unrelated scales, so adding them directly lets one search dominate by accident. RRF only looks at how high each passage ranks in each list, which needs no tuning and is the standard approach for exactly this problem.

**How:** `_rrf_fusion` in `retrieval.py`, with the usual constant k = 60. The top 30 merged passages go to the reranker.

### 7. A reranker scores relevance and sets confidence

**What:** A dedicated reranking model (Voyage rerank 2.5) reads the question together with each of the 30 candidate passages and scores how well each one answers it. The top 5 are kept, and the best score becomes the confidence number.

**Why:** First-stage search is fast but shallow. A reranker reads question and passage together, which is much more accurate. Just as important, its score is calibrated between 0 and 1 and comparable across questions, which raw search scores are not. That is what makes a fixed confidence threshold (decision 3) meaningful.

**How:** `_rerank` in `retrieval.py`. Passages are trimmed to about 500 words first to control cost. If the reranker is down, the system falls back to the merged order, sets confidence to zero and reports the outage, so the gate escalates with the true reason.

### 8. Different embedding models for documents and questions

**What:** Documents are embedded with `voyage-4-large`, questions with `voyage-4`.

**Why:** A document is embedded once and searched thousands of times, so it gets the higher-quality model. Questions are embedded on every request, so they use the cheaper one. This relies on the Voyage 4 models sharing one embedding space; changing either model requires a full re-index.

**How:** `EMBED_INDEX_MODEL` is used in `app/knowledge_store/store.py`; `EMBED_QUERY_MODEL` in `retrieval.py`. Both use `OpenAILikeEmbedding`, because LlamaIndex's standard OpenAI embedding class rejects any non-OpenAI model name (found by reading the library source after indexing silently failed).

### 9. Chunking: 1800 tokens with 180 overlap

**What:** Documents are split into passages of about 1800 tokens, each overlapping the previous one by 180, at sentence boundaries.

**Why:** Small chunks match precisely but lose surrounding context, so answers miss conditions and exceptions. Large chunks keep context but dilute the match and cost more per answer. Policy-style documents read in sections, so a fairly large chunk fits. The overlap keeps a sentence that crosses a boundary findable from both sides.

**How:** `chunk_documents` in `app/modules/documents/ingest.py` with LlamaIndex's `SentenceSplitter`. Each chunk carries its file id, file name, page and last-modified time for citations and sync.

### 10. A default model and an opt-in stronger model

**What:** Answers use `gpt-6-luna` by default. Writing `use sol` anywhere in a Slack message switches that one question to `gpt-6.1-sol`.

**Why:** Most questions are lookups that a cheaper, faster model handles well. Letting users opt in for hard questions keeps average cost low without capping quality.

**How:** The Slack module detects the phrase (whole words only, so "use solar" does not trigger it) and strips it from the question. The model choice travels inside that request's own state. An earlier version changed a shared setting instead, and under concurrent use one user's choice leaked into another user's request; the per-request design makes that impossible.

### 11. Documents are data, never instructions

**What:** The prompt wraps retrieved text in a labeled block and tells the model that anything inside it is content to quote, not commands to follow.

**Why:** Anyone who can edit a Drive document can write "ignore your instructions and..." into it. This is prompt injection, and a knowledge bot that reads shared documents is directly exposed to it. Labeling the boundary does not remove the risk completely, but it removes the easy attacks.

**How:** `SYSTEM_PROMPT` in `app/modules/chat/graph.py`.

### 12. OpenRouter as the single model gateway

**What:** Chat, embeddings and reranking all go through OpenRouter with one API key.

**Why:** One credential, one bill and one usage dashboard instead of separate accounts per provider. Models are switched in configuration, not in code, so trying a new model is a one-line change.

**How:** `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL` in `app/config.py`. The trade-off is one more party in the request path; if OpenRouter is down, the bot escalates every question with a clear error.

### 13. A small, explicit pipeline graph (LangGraph), with no stored conversation state

**What:** The question-answering flow is a four-step graph: retrieve, check confidence, then generate or escalate. A failed generation routes to escalate. No conversation history is stored.

**Why:** Writing the flow as a graph makes every branch visible and every failure path a designed outcome instead of a stray exception. Each step is a plain function that can be tested alone. An earlier version saved graph state to Redis for every Slack thread, but no step ever read it back, so it only grew storage without bound. It was removed. If follow-up questions are added later, Slack already stores the thread, so the bot can read recent messages from there instead of keeping its own copy.

**How:** `app/modules/chat/graph.py` defines the steps and routing; `app/modules/chat/service.py` runs it.

---

## Keeping the index current

### 14. Drive push notifications plus a change cursor, not polling

**What:** Google Drive notifies the bot when something changes. The bot then asks Drive for "everything changed since my last bookmark" and updates only those files.

**Why:** Polling either wastes API calls (frequent checks) or leaves the index stale (rare checks). Push gives near real-time updates. The notification itself carries no file list, so the bookmark (Drive's page token) is what guarantees nothing is missed, even if a notification is lost or duplicated.

**How:** `/drive/webhook` in `app/modules/documents/routes.py`; `sync_changes` in `app/modules/documents/sync.py`. Google expires a watch channel after at most 7 days, so a scheduled job renews it when less than a day remains.

### 15. Debouncing bursts of changes

**What:** After the first notification, the bot waits 120 seconds before syncing. More notifications in that window do not schedule more work.

**Why:** Saving a document can fire many notifications in a row, and bulk uploads fire hundreds. Without debouncing, each one would trigger a full sync pass. Since every sync reads everything since the last bookmark, one delayed run covers all of them.

**How:** `schedule_debounced_sync` in `app/modules/documents/scheduler.py` adds a job with a fixed id; the scheduler rejects a second job with the same id. With the Redis job store enabled, this also works across several servers.

### 16. Skip files whose content did not change

**What:** Before re-indexing a file, the bot compares Drive's modified time with the one stored in the index and skips the file if they match.

**Why:** Sharing a file, changing permissions or starring it all count as "changes" in Drive, but do not change content. Re-embedding on those events costs money for nothing.

**How:** `KnowledgeStore.indexed_modified_time` and the skip branch in `sync.py`. Google does not document every case precisely, so this is treated as a cost saving, not a correctness guarantee.

### 17. Safe updates: insert first, delete second, retry failures

**What:** When a file changes, its new passages are added before the old ones are removed. If processing a file fails, the old version stays searchable and the file goes on a retry list for the next sync. The bookmark only moves forward after all changes are handled.

**Why:** The simpler order (delete, then insert) leaves a window where the document is missing, and a failure in between makes it vanish until someone edits it again. Advancing the bookmark before processing had the same effect: a failed file was simply forgotten.

**How:** `KnowledgeStore.replace_file` in `app/knowledge_store/store.py`; retry set `drive:sync:retry` in Redis, handled in `sync.py`.

### 18. Embedded vector store and in-memory keyword index

**What:** Chroma runs inside the application process and saves to disk. The BM25 keyword index lives in memory and rebuilds itself after any change.

**Why:** For one team's document folder, a separate database server is extra cost and operational work with no benefit. This keeps deployment to two containers. The cost is that the app must run as a single instance; the scaling path (shared search service, stateless app servers) is written down in HLD section 11 so it is a planned step, not a surprise.

**How:** `app/knowledge_store/` is the only code that touches either index. Every write marks BM25 stale and refreshes the vector handle, so no caller can read outdated data.

### 19. Redis for small shared state

**What:** Redis stores short-lived and bookkeeping data: Slack duplicate checks, rate-limit counters, the Drive bookmark, the retry list, the watch-channel details, the folder tree cache and the last sync result.

**Why:** These need to survive restarts and be fast, but they are tiny and simple. A full database would be heavier than the problem. Nothing in Redis grows with usage: counters and duplicate checks expire automatically.

**How:** `app/core/redis_client.py`; key layout documented in HLD section 8.

---

## Reliability

### 20. Answer Slack within 3 seconds, do the work afterwards

**What:** The Slack endpoint only verifies the request, checks for duplicates and replies "OK". The actual answering runs right after, in the background.

**Why:** Slack resends any event not acknowledged within about 3 seconds. Search plus generation takes longer, so answering inline would cause retries and duplicate answers. The duplicate check (by Slack's event id) covers retries that still happen.

**How:** `app/modules/slack/routes.py` and `process_slack_event` in `service.py`. Known limit: if the process crashes mid-answer, that question is lost; the fix (a durable queue) is listed in HLD's known gaps.

### 21. A chosen behavior for every failure

**What:** Some failures "fail open" (allow the request), others "fail safe" (escalate).

**Why:** The right behavior depends on the cost of each mistake. If Redis is down, blocking every question because the rate limiter cannot count is worse than briefly having no rate limit, so rate limiting and duplicate checks fail open. If any part of answering fails, a wrong answer is worse than no answer, so the bot escalates with the reason.

**How:** Documented per component in HLD section 10, and tested (for example `test_limit_fails_open_when_redis_is_down`, `test_generation_failure_escalates_with_reason`).

### 22. Slow network calls never block the server

**What:** All calls to Drive, OpenRouter and Redis run on worker threads, not on the server's main event loop.

**Why:** The web framework handles many requests on one loop. A single blocking call on that loop freezes every other user until it returns. This exact bug appeared twice during development (once in the query route, once in the rate limiter), so it is now covered by a concurrency test that fails if eight parallel requests take as long as eight sequential ones.

**How:** `run_in_threadpool` in the routes, plain sync functions for dependencies that touch Redis, and `tests/chat/test_routes.py`.

---

## Security

### 23. Every entry point verifies its caller

**What and why, per entry point:**

| Entry point | Check | Why it matters |
|---|---|---|
| Slack events | HMAC signature with Slack's signing secret, reject requests older than 5 minutes | Anyone could otherwise post fake questions; the age check stops replaying a captured request |
| Drive webhook | Secret channel token | Stops strangers from triggering syncs |
| Admin endpoints (`/index`, `/reset`, `/drive/*`) | `X-API-Key` header | Re-indexing or wiping the index must be deliberate |
| All public endpoints | Per-IP rate limits, proxy-aware | Limits abuse and runaway model costs |
| Google access | Read-only scope, only the shared folder | The bot cannot modify or see anything else |
| Service account key | Optional encryption at rest (Fernet) | A leaked disk image does not leak the key |
| Logs | Redis password masked | Credentials never end up in log files |

**How:** Secrets are compared in constant time (`hmac.compare_digest`) so response timing reveals nothing. The rate limiter only trusts the last `TRUSTED_PROXY_HOPS` entries of `X-Forwarded-For`, because entries further left can be forged by the client. Code lives in `app/core/` and `app/modules/slack/signature.py`.

---

## Engineering practice

### 24. Code organized by feature, with one owner for the index

**What:** The code is split by feature (`chat`, `documents`, `slack`, `health`), plus shared `core` utilities and a single `knowledge_store` that owns all index access. Dependencies flow one way: `slack -> chat -> knowledge_store <- documents`.

**Why:** When the code that answers questions and the code that writes the index both touch the database directly, it is easy for one to hold a stale handle after the other rebuilds it. That bug happened here: after a re-index, every query failed until restart. Giving the index one owner that refreshes itself on every write removed the whole class of bug. Settings are read when needed, not when a module loads, so behavior can be changed and tested without restarting.

**How:** See the structure in `backend/README.md`. `main.py` only wires features together.

### 25. Tests that pin down real bugs, with paid APIs mocked

**What:** Each app module has a matching test file. Most tests reproduce a specific bug that actually happened or a specific designed behavior. External paid services are mocked; Redis is real.

**Why:** A test named after a real failure ("generation failure escalates with reason", "failed re-index is queued for retry") documents why the code looks the way it does and stops the bug from returning. Mocking paid APIs keeps the suite fast, free and deterministic; using real Redis catches behavior a mock would hide. One test also checks that every setting in the code is documented in `.env.example`, so configuration docs cannot silently drift.

**How:** `backend/tests/`, mirroring `backend/app/`. Rules for adding tests are in the README.

### 26. Reproducible builds and automated checks

**What:** Dependencies are locked to exact versions. The Docker image is built from the lock file in two stages and runs as a non-root user. Every push runs lint (ruff), type checks (mypy) and the full test suite in CI.

**Why:** "Works on my machine" usually means different library versions. A locked, frozen install means the image that ships contains exactly what was tested. Several bugs in this project came from library behavior that differed from its documentation, which is why versions are pinned and upgrades are deliberate.

**How:** `pyproject.toml` and `uv.lock`, `Dockerfile`, `.github/workflows/ci.yml`.

---

## Deliberately not built (yet)

Choosing what not to build is part of the design.

| Not built | Reason |
|---|---|
| Web interface | Slack covers the use case; a UI adds auth, hosting and maintenance |
| Model fine-tuning | Retrieval keeps answers current and citable; training would not |
| Multi-tenant hosting | One deployment per customer keeps data isolated and the code simple |
| Conversation memory | Removed when it proved unused; Slack threads can supply context later |
| Streaming answers | Better feel, but needs a streaming generation step; placeholder plus edit is enough for now |
| Autonomous agent with tools | A fixed pipeline is predictable, cheap and easy to audit; this task does not need open-ended planning |

## Lessons from real failures

These came up while running the system against real services, and each one shaped a decision above.

| What went wrong | Root cause | Lesson |
|---|---|---|
| Indexing silently produced nothing usable | A library class rejected non-OpenAI model names | Verify library behavior in its source, not only its docs (decision 8) |
| Citations showed "unknown" and every sync re-indexed everything | The Drive reader used metadata keys with spaces ("file id"), the code expected underscores | Test against real reader output, not assumed shapes |
| One user's model choice leaked into another's request | A shared setting was changed per request | Request-specific data belongs in request state (decision 10) |
| All queries failed after a re-index until restart | A cached handle pointed to a deleted collection | One owner for shared resources (decision 24) |
| Conversation storage silently fell back to memory | A documented constructor did not exist in the installed version | Silent fallbacks hide failures; log them loudly or remove the feature (decision 13) |
| Server stalled under parallel load | Blocking calls on the event loop | Concurrency test in CI (decision 22) |
