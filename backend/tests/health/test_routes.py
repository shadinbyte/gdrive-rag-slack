from unittest.mock import patch

import httpx
import pytest

from app.core.redis_client import get_redis_client
from app.main import app
from app.modules.documents.sync_state import LAST_SYNC_KEY, record_last_sync


@pytest.fixture(autouse=True)
def _clean_last_sync():
    get_redis_client().delete(LAST_SYNC_KEY)
    yield
    get_redis_client().delete(LAST_SYNC_KEY)


async def _get(path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(path)


@pytest.mark.asyncio
async def test_health_is_ok():
    response = await _get("/health")
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_last_sync_reports_recorded_outcome():
    assert (await _get("/health/last-sync")).json() == {"status": "never_run"}

    record_last_sync(status="ok", changed_count=3)
    body = (await _get("/health/last-sync")).json()
    assert body["status"] == "ok"
    assert body["changed_count"] == 3


@pytest.mark.asyncio
async def test_collection_stats_come_from_store():
    with patch("app.modules.health.routes.get_knowledge_store") as get_store:
        get_store.return_value.stats.return_value = {"name": "gdrive_docs", "count": 23}
        response = await _get("/health/collection")
    assert response.json()["count"] == 23
