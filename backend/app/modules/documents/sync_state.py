"""Redis-backed sync state for Drive change tracking.

Kept in Redis (not in-process memory) so a container restart doesn't lose the
changes.list() cursor or force a full re-scan, and so watch-channel
bookkeeping survives redeploys.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from app.core.redis_client import get_redis_client

logger = logging.getLogger(__name__)

CHANNEL_KEY = "drive:sync:channel"        # JSON: {id, resource_id, expiration_ms}
PAGE_TOKEN_KEY = "drive:sync:page_token"  # changes.list() cursor
LAST_SYNC_KEY = "drive:sync:last_sync"    # JSON: last sync outcome, for /health/last-sync
RETRY_KEY = "drive:sync:retry"            # set: file ids whose last re-index failed


def record_last_sync(**fields: Any) -> None:
    try:
        payload = {"timestamp": datetime.now(UTC).isoformat(), **fields}
        get_redis_client().set(LAST_SYNC_KEY, json.dumps(payload))
    except Exception as e:
        logger.warning("Could not record last-sync status: %s", e)


def get_last_sync_status() -> dict[str, Any]:
    try:
        raw = get_redis_client().get(LAST_SYNC_KEY)
        return json.loads(raw) if raw else {"status": "never_run"}  # redis-py stub gap, see core/rate_limit.py
    except Exception as e:
        return {"status": "unknown", "error": str(e)}
