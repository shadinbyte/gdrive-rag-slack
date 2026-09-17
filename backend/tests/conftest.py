"""Shared pytest fixtures.

Sets required env vars before any app module is imported, since
app.config.get_settings() is evaluated at import time in several modules.
"""

import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ.setdefault("SLACK_SIGNING_SECRET", "test-secret")
os.environ.setdefault("SLACK_BOT_TOKEN", "xoxb-test")
os.environ.setdefault("GOOGLE_SERVICE_ACCOUNT_JSON", "/tmp/does-not-exist.json")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """get_settings() is lru_cache'd; clear it between tests that tweak env vars."""
    from app.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
