"""Keeps .env.example in sync with app/config.py, so the documented settings never drift."""

import re
from pathlib import Path

from app.config import Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"

# Read by docker-compose or third-party libraries, not by Settings
EXTERNAL_KEYS = {"REDIS_PASSWORD", "LANGSMITH_TRACING", "LANGSMITH_ENDPOINT", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"}


def _documented_keys() -> set[str]:
    # Commented-out lines ("# KEY=") count: they document an optional override.
    pattern = re.compile(r"^#?\s*([A-Z][A-Z0-9_]*)=", re.MULTILINE)
    return set(pattern.findall(ENV_EXAMPLE.read_text()))


def test_every_setting_is_documented_in_env_example():
    fields = {name.upper() for name in Settings.model_fields}
    missing = fields - _documented_keys()
    assert not missing, f"add to .env.example: {sorted(missing)}"


def test_env_example_has_no_unknown_keys():
    fields = {name.upper() for name in Settings.model_fields}
    unknown = _documented_keys() - fields - EXTERNAL_KEYS
    assert not unknown, f"not read by Settings, remove from .env.example: {sorted(unknown)}"
