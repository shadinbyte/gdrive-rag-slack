from datetime import UTC, datetime, timedelta

import pytest

from app.modules.documents import scheduler


@pytest.fixture(autouse=True)
def _reset_scheduler():
    """Each test gets a clean scheduler singleton, shut down afterward."""
    scheduler._scheduler = None
    yield
    if scheduler._scheduler is not None and scheduler._scheduler.running:
        scheduler._scheduler.shutdown(wait=False)
    scheduler._scheduler = None


def test_get_scheduler_is_always_running():
    """
    Regression test: an unstarted APScheduler BackgroundScheduler does NOT
    raise ConflictingIdError on a duplicate job id - it silently double-books.
    Verified directly against APScheduler 3.11.3. get_scheduler() must
    guarantee .start() has been called before returning.
    """
    s = scheduler.get_scheduler()
    assert s.running is True


def test_start_registers_renewal_job_and_is_idempotent():
    """
    Regression test: start() used to call scheduler.start() explicitly after
    get_scheduler() had already started it, raising SchedulerAlreadyRunningError
    and crashing FastAPI's lifespan on every boot with DRIVE_WEBHOOK_URL set
    (reproduced in the docker compose stack: crash-loop until the redundant
    .start() was removed). start() must work on a fresh scheduler and be safe
    to call repeatedly.
    """
    scheduler.start()
    s = scheduler.get_scheduler()
    assert s.running is True
    assert s.get_job(scheduler.WATCH_RENEWAL_JOB_ID) is not None, (
        "renewal job must be registered by start()"
    )

    # Second call (lifespan re-entry / repeated boot in one process) must not raise
    scheduler.start()
    jobs = [j for j in s.get_jobs() if j.id == scheduler.WATCH_RENEWAL_JOB_ID]
    assert len(jobs) == 1, "start() must not double-book the renewal job"


def test_debounce_collapses_repeated_calls():
    first = scheduler.schedule_debounced_sync(delay_seconds=60)
    second = scheduler.schedule_debounced_sync(delay_seconds=60)

    assert first is True, "first call should schedule a new run"
    assert second is False, "second call within the window should be a no-op"

    jobs = [j for j in scheduler.get_scheduler().get_jobs() if j.id == scheduler.DEBOUNCED_SYNC_JOB_ID]
    assert len(jobs) == 1, "debounce must never result in more than one pending job"


def test_debounce_allows_new_run_after_previous_completes():
    scheduler.schedule_debounced_sync(delay_seconds=60)
    # Simulate the debounced job having already fired and been removed
    scheduler.get_scheduler().remove_job(scheduler.DEBOUNCED_SYNC_JOB_ID)

    third = scheduler.schedule_debounced_sync(delay_seconds=60)
    assert third is True, "once the previous debounce window's job is gone, a new one should be schedulable"


def test_redis_jobstore_kwargs_parses_url_correctly():
    assert scheduler._redis_jobstore_kwargs("redis://redis:6379") == {"host": "redis", "port": 6379, "db": 0}
    assert scheduler._redis_jobstore_kwargs("redis://localhost:6379/2") == {
        "host": "localhost", "port": 6379, "db": 2,
    }
    assert scheduler._redis_jobstore_kwargs("redis://:secret@myhost:6380/1") == {
        "host": "myhost", "port": 6380, "db": 1, "password": "secret",
    }


def _noop_job() -> None:
    """Module-level (picklable) no-op used by RedisJobStore tests - lambdas can't be pickled."""


def test_debounce_works_across_two_independent_scheduler_instances_via_redis_jobstore():
    """
    Simulates two backend replicas: two independent BackgroundScheduler
    processes, each with its own RedisJobStore pointed at the same Redis.
    The debounce mechanism (ConflictingIdError on a duplicate job id) must
    hold across them, not just within one process - this is what makes the
    debounce correct for a horizontally-scaled deployment.
    """
    from apscheduler.jobstores.base import ConflictingIdError
    from apscheduler.jobstores.redis import RedisJobStore
    from apscheduler.schedulers.background import BackgroundScheduler

    store_kwargs = {"host": "localhost", "port": 6379, "db": 1}
    replica_a = BackgroundScheduler(timezone="UTC", jobstores={"default": RedisJobStore(**store_kwargs)})
    replica_b = BackgroundScheduler(timezone="UTC", jobstores={"default": RedisJobStore(**store_kwargs)})
    replica_a.start()
    replica_b.start()

    try:
        run_at = datetime.now(UTC) + timedelta(seconds=120)
        replica_a.add_job(_noop_job, trigger="date", run_date=run_at, id="shared-job", replace_existing=False)

        raised = False
        try:
            replica_b.add_job(_noop_job, trigger="date", run_date=run_at, id="shared-job", replace_existing=False)
        except ConflictingIdError:
            raised = True

        assert raised, "replica B must see replica A's job through the shared Redis job store"
    finally:
        replica_a.shutdown(wait=False)
        replica_b.shutdown(wait=False)
        import redis as redis_lib
        redis_lib.Redis(db=1).flushdb()
