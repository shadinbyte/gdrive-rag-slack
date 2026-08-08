"""Shared plain Redis client singleton.

Separate from LangGraph's RedisSaver (graph.py): different keyspace, and a
different failure posture. Dedup checks, Drive sync state, and debounce
locks should all fail OPEN (never block a user-facing answer or a webhook
ack just because Redis hiccuped), while checkpoint state failing open
silently would lose conversation history without anyone noticing - that
one is handled separately in graph.py.

Lives in its own module (not inside slack_service.py) so that
drive_service.py and scheduler.py can use it too without creating an
import cycle: slack_service -> graph -> retrieval -> drive_service already
exists, so drive_service importing from slack_service would cycle back.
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
