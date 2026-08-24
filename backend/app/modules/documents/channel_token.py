"""Google Drive push-notification channel token verification."""

from __future__ import annotations

import hmac


def verify_drive_channel_token(received_token: str | None, expected_token: str) -> bool:
    """Verify Google Drive push notification channel token."""
    if not expected_token:
        return False
    if received_token is None:
        return False
    return hmac.compare_digest(received_token, expected_token)
