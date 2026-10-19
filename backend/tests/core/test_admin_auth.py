from unittest.mock import patch

import httpx
import pytest

from app.main import app


async def _reset(headers: dict[str, str]) -> int:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        with patch("app.modules.documents.routes.get_knowledge_store"):
            response = await client.delete("/reset", headers=headers)
    return response.status_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "status"),
    [({}, 401), ({"X-API-Key": "wrong"}, 401), ({"X-API-Key": "admin-secret"}, 200)],
)
async def test_admin_endpoint_requires_matching_key(monkeypatch, headers, status):
    monkeypatch.setenv("ADMIN_API_KEY", "admin-secret")
    assert await _reset(headers) == status


@pytest.mark.asyncio
async def test_admin_auth_is_disabled_when_key_unset(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "")
    assert await _reset({}) == 200
