"""Shared pytest fixtures.

Env vars are set before any app module is imported. Settings are read at call
time everywhere, so a test can override one with monkeypatch.setenv.
"""

import os

import pytest

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ.setdefault("SLACK_SIGNING_SECRET", "test-secret")
os.environ.setdefault("SLACK_BOT_TOKEN", "xoxb-test")
os.environ.setdefault("GOOGLE_SERVICE_ACCOUNT_JSON", "/tmp/does-not-exist.json")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379")


@pytest.fixture(autouse=True)
def _clear_cached_singletons():
    from app.config import get_settings
    from app.modules.chat.graph import _llm_client

    get_settings.cache_clear()
    _llm_client.cache_clear()
    yield
    get_settings.cache_clear()
    _llm_client.cache_clear()
