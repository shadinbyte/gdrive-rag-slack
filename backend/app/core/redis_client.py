"""Shared Redis client singleton.

Used for Slack dedup, rate limiting, Drive sync state and the folder cache.
Callers decide their own failure posture; most of them fail open so a Redis
hiccup never blocks a user-facing answer or a webhook ack.
"""

from __future__ import annotations

import redis

from app.config import get_settings

_client: redis.Redis | None = None


def get_redis_client() -> redis.Redis:
    global _client
    if _client is None:
        settings = get_settings()
        _client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    return _client
