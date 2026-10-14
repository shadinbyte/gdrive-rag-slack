"""Health and status endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.knowledge_store import get_knowledge_store
from app.modules.documents import get_last_sync_status

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/collection")
async def collection_stats() -> dict[str, Any]:
    return get_knowledge_store().stats()


@router.get("/health/last-sync")
async def last_sync_status() -> dict[str, Any]:
    """Last incremental Drive sync outcome - useful for alerting if syncs stop happening."""
    return get_last_sync_status()
