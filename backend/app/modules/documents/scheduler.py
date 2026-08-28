"""APScheduler jobs for Drive watch renewal and debounced incremental sync (Phase 5).

Uses BackgroundScheduler (thread-based), not AsyncIOScheduler: everything
these jobs do (Drive API calls, Chroma writes, embedding calls) is blocking
I/O, and running it on APScheduler's own worker threads keeps it off
FastAPI's event loop without extra plumbing - consistent with how
the rest of the documents module already treats this work as synchronous.

Compatible with APScheduler >= 3.10.0 (verified against 3.11.3).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

from apscheduler.jobstores.base import ConflictingIdError
from apscheduler.schedulers.background import BackgroundScheduler

from app.config import get_settings
from app.knowledge_store import get_knowledge_store
from app.modules.documents.drive_client import get_drive_client
from app.modules.documents.sync import sync_changes

logger = logging.getLogger(__name__)
settings = get_settings()

WATCH_RENEWAL_JOB_ID = "drive_watch_renewal"
DEBOUNCED_SYNC_JOB_ID = "drive_debounced_sync"

_scheduler: BackgroundScheduler | None = None


def _redis_jobstore_kwargs(redis_url: str) -> dict:
    """Parse a redis:// URL into RedisJobStore's constructor kwargs (host/port/db/password)."""
    parsed = urlparse(redis_url)
    kwargs: dict = {"host": parsed.hostname or "localhost", "port": parsed.port or 6379}
    if parsed.password:
        kwargs["password"] = parsed.password
    path = (parsed.path or "").lstrip("/")
    kwargs["db"] = int(path) if path else 0
    return kwargs


def get_scheduler() -> BackgroundScheduler:
    """
    Always returns a running scheduler. This matters correctness-wise, not
    just for convenience: verified against APScheduler 3.11.3 directly - an
    unstarted BackgroundScheduler's add_job() does NOT raise
    ConflictingIdError for a duplicate job id, it silently queues a second
    "tentative" job with the same id. The debounce logic in
    schedule_debounced_sync() depends entirely on that conflict actually
    being raised, so a scheduler that might still be unstarted when a
    webhook fires would silently stop debouncing instead of failing loudly.

    If settings.scheduler_use_redis_jobstore is set, the job store lives in
    Redis instead of in-process memory, so the same ConflictingIdError
    debounce signal is shared across every backend replica, not just one
    process - verified by running two independent BackgroundScheduler
    instances against the same Redis and confirming the second add_job()
    for the same job id raises ConflictingIdError.
    """
    global _scheduler
    if _scheduler is None:
        scheduler_kwargs: dict = {"timezone": "UTC"}
        if settings.scheduler_use_redis_jobstore:
            from apscheduler.jobstores.redis import RedisJobStore
            # BackgroundScheduler(jobstores=None) is NOT equivalent to omitting
            # the kwarg - verified directly: passing None raises AttributeError
            # deep in APScheduler's _configure() (`None.items()`). Only include
            # the kwarg at all when there's a real jobstores dict to pass.
            scheduler_kwargs["jobstores"] = {
                "default": RedisJobStore(**_redis_jobstore_kwargs(settings.redis_url))
            }
            logger.info("APScheduler using RedisJobStore (debounce is multi-replica-safe)")
        _scheduler = BackgroundScheduler(**scheduler_kwargs)
    if not _scheduler.running:
        _scheduler.start()
    return _scheduler


def _run_incremental_sync() -> None:
    """Job body for a debounced sync run. Runs on an APScheduler worker thread."""
    try:
        # The knowledge store invalidates BM25 itself on every write, so no
        # explicit refresh is needed here.
        summary = sync_changes(get_drive_client(), get_knowledge_store())
        logger.info("Incremental Drive sync complete: %s", summary)
    except Exception:
        logger.exception("Incremental Drive sync failed")


def _check_watch_renewal() -> None:
    try:
        renewed = get_drive_client().renew_watch_if_needed(
            webhook_url=settings.drive_webhook_url,
            renew_within_seconds=settings.drive_watch_renew_before_seconds,
        )
        if renewed:
            logger.info("Drive watch channel renewed")
    except Exception:
        logger.exception("Drive watch channel renewal check failed")


def schedule_debounced_sync(delay_seconds: int | None = None) -> bool:
    """
    Schedule a one-off sync run `delay_seconds` from now, unless one is
    already pending.

    This IS the debounce: APScheduler's add_job() raises ConflictingIdError
    if a job with this fixed ID already exists, so repeated Drive webhook
    deliveries within the window collapse into the single run that was
    already scheduled - which, when it fires, pulls everything accumulated
    since the last changes.list() cursor, not just what triggered the
    original call. Returns True if this call scheduled a new run, False if
    a debounce window was already open.
    """
    delay_seconds = delay_seconds if delay_seconds is not None else settings.drive_sync_debounce_seconds
    scheduler = get_scheduler()
    run_at = datetime.now(UTC) + timedelta(seconds=delay_seconds)
    try:
        scheduler.add_job(
            _run_incremental_sync,
            trigger="date",
            run_date=run_at,
            id=DEBOUNCED_SYNC_JOB_ID,
            replace_existing=False,
        )
        return True
    except ConflictingIdError:
        return False


def start() -> None:
    """Call once from FastAPI's lifespan startup to register the recurring renewal job."""
    scheduler = get_scheduler()  # already running by the time this returns
    if scheduler.get_job(WATCH_RENEWAL_JOB_ID) is not None:
        return
    scheduler.add_job(
        _check_watch_renewal,
        trigger="interval",
        hours=settings.drive_watch_renewal_check_interval_hours,
        id=WATCH_RENEWAL_JOB_ID,
        replace_existing=True,
        next_run_time=datetime.now(UTC),  # also check once immediately on boot
    )
    # NOTE: no explicit .start() here - get_scheduler() already guarantees a
    # running scheduler, and calling .start() on a running BackgroundScheduler
    # raises SchedulerAlreadyRunningError, which crashed FastAPI's lifespan on
    # every boot with DRIVE_WEBHOOK_URL set (reproduced in the docker compose
    # stack: crash-loop until this line was removed).
    logger.info(
        "APScheduler started (watch renewal check every %sh)",
        settings.drive_watch_renewal_check_interval_hours,
    )


def shutdown() -> None:
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("APScheduler stopped")
