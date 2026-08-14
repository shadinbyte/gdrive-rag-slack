"""Admin authentication for privileged endpoints (Phase 6).

A single shared API key rather than a user model: this backend has no
concept of individual accounts, and every caller of /index, /reset,
/drive/watch/start, /drive/sync is assumed to be an operator running a
one-off maintenance action - not an end user. End users only ever reach
this system indirectly, through Slack, which is authenticated separately
(Slack request signatures in security.py).
"""

from __future__ import annotations

import hmac
import logging

from fastapi import Header, HTTPException

from app.config import get_settings

logger = logging.getLogger(__name__)


async def require_admin_key(x_api_key: str | None = Header(default=None)) -> None:
    """
    FastAPI dependency. Raises 401 unless X-API-Key matches ADMIN_API_KEY.

    If ADMIN_API_KEY is unset, auth is intentionally disabled (local dev
    behind a private network) - the risk is surfaced loudly as a startup
    log warning (see main.py lifespan) rather than failing every request,
    so a forgotten .env value doesn't silently lock an operator out either.
    """
    settings = get_settings()
    if not settings.admin_api_key:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")
