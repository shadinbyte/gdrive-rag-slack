"""Slack request signature verification (v0) with replay protection."""

from __future__ import annotations

import hashlib
import hmac
import logging
import time

from app.config import get_settings

logger = logging.getLogger(__name__)


def verify_slack_signature(
    body: bytes,
    timestamp: str,
    signature: str,
    signing_secret: str,
) -> bool:
    """Verify Slack request signature (v0)."""
    if not signing_secret or not signature:
        return False
    basestring = f"v0:{timestamp}:{body.decode('utf-8')}"
    computed = (
        "v0="
        + hmac.new(
            signing_secret.encode(),
            basestring.encode(),
            hashlib.sha256,
        ).hexdigest()
    )
    return hmac.compare_digest(computed, signature)


def verify_request(body: bytes, timestamp: str | None, signature: str | None) -> bool:
    """
    Verify Slack's request signature and reject stale timestamps
    (replay-attack protection, per Slack's own recommendation).
    """
    settings = get_settings()
    if not timestamp or not signature:
        return False

    try:
        age = abs(time.time() - float(timestamp))
    except ValueError:
        return False
    if age > settings.slack_request_max_age_seconds:
        logger.warning("Slack request timestamp too old (%.0fs) - rejecting", age)
        return False

    return verify_slack_signature(
        body=body,
        timestamp=timestamp,
        signature=signature,
        signing_secret=settings.slack_signing_secret,
    )
