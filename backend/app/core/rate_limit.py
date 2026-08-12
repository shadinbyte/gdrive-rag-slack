"""Redis-backed rate limiting (Phase 6).

Not a general-purpose limiter - scoped exactly to what this app needs:
per-client-IP, per-endpoint-class limits, backed by the same Redis instance
already used for Slack dedup and Drive sync state. Fixed-window rather than
sliding-window or token-bucket: simpler, and the burst-at-window-boundary
imprecision it's known for doesn't matter here (this is abuse protection,
not billing).

Fails OPEN if Redis is unreachable: a rate-limiter outage should not take
down request handling for every other reason.
"""

from __future__ import annotations

import logging
import time

from fastapi import HTTPException, Request

from app.config import get_settings
from app.core.redis_client import get_redis_client

logger = logging.getLogger(__name__)


def rate_limit(key_prefix: str, max_requests: int, window_seconds: int = 60):
    """
    Returns a FastAPI dependency enforcing `max_requests` per
    `window_seconds` per client IP, namespaced by `key_prefix` so /query
    and the admin endpoints don't share a bucket.
    """

    # Deliberately a plain sync function, NOT async: it makes blocking
    # redis.Redis calls, and FastAPI runs sync dependencies in its threadpool.
    # As an async def, those blocking calls would run on the event loop and
    # serialize every concurrent request whenever a Redis connection is slow
    # to establish (reproduced on Windows: each new 'localhost' connection
    # stalled the loop ~0.3s+ during IPv6-first fallback, serializing the
    # concurrency load test). Same bug class as main.py's run_query/retrieve
    # threadpool offloads - see IMPLEMENTATION_STATUS.md bug #3.
    def _dependency(request: Request) -> None:
        settings = get_settings()
        if not settings.rate_limit_enabled:
            return

        identifier = request.client.host if request.client else "unknown"
        window = int(time.time() // window_seconds)
        key = f"ratelimit:{key_prefix}:{identifier}:{window}"

        try:
            r = get_redis_client()
            # redis-py's command-mixin stubs are shared between the sync and
            # async clients, so incr()/get() etc. are typed to return
            # Union[Awaitable[Any], Any] regardless of which client is used.
            # get_redis_client() always returns the synchronous redis.Redis
            # (confirmed: redis.Redis.from_url(...) in redis_client.py), so
            # this is always a plain int at runtime - verified against
            # redis-py 7.4.1's actual get()/incr() behavior.
            count: int = r.incr(key)
            if count == 1:
                r.expire(key, window_seconds)
        except Exception as e:
            logger.warning("Rate limiter unavailable (%s) - allowing request through", e)
            return

        if count > max_requests:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({max_requests} requests per {window_seconds}s). Try again shortly.",
            )

    return _dependency
