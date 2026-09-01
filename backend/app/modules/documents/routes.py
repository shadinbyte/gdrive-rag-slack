"""Documents endpoints: indexing, reset, and Google Drive push-sync."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.core.admin_auth import require_admin_key
from app.core.rate_limit import rate_limit
from app.knowledge_store import get_knowledge_store
from app.modules.documents import scheduler
from app.modules.documents.channel_token import verify_drive_channel_token
from app.modules.documents.drive_client import get_drive_client
from app.modules.documents.ingest import full_index
from app.modules.documents.schemas import IndexRequest, IndexResponse
from app.modules.documents.sync import sync_changes

logger = logging.getLogger(__name__)
router = APIRouter()

_admin_rate_limit = rate_limit("admin", get_settings().rate_limit_admin_per_minute)


@router.post(
    "/index",
    response_model=IndexResponse,
    dependencies=[Depends(require_admin_key), Depends(_admin_rate_limit)],
)
async def trigger_index(
    body: IndexRequest,
    background_tasks: BackgroundTasks,
    run_in_background: bool = Query(default=False),
) -> Any:
    settings = get_settings()
    folder_id = body.folder_id or settings.google_drive_folder_id
    if not folder_id:
        raise HTTPException(
            status_code=400,
            detail="folder_id is required (body or GOOGLE_DRIVE_FOLDER_ID)",
        )

    client = get_drive_client()
    store = get_knowledge_store()

    if run_in_background:
        def _run():
            try:
                result = full_index(client, store, folder_id=folder_id, clear_existing=body.clear_existing)
                logger.info("Background index finished: %s", result)
            except Exception as e:
                logger.exception("Background index failed: %s", e)

        background_tasks.add_task(_run)
        return {
            "status": "accepted",
            "documents_loaded": 0,
            "chunks_indexed": 0,
            "elapsed_seconds": 0.0,
            "folder_id": folder_id,
            "timestamp": "",
            "message": "Indexing started in background.",
        }

    try:
        return full_index(client, store, folder_id=folder_id, clear_existing=body.clear_existing)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Indexing failed")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}") from e


@router.delete("/reset", dependencies=[Depends(require_admin_key), Depends(_admin_rate_limit)])
async def reset_index() -> dict[str, str]:
    try:
        get_knowledge_store().reset()
        return {"status": "ok", "message": "Collection cleared + BM25 reset"}
    except Exception as e:
        logger.exception("Reset failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/drive/webhook")
async def drive_webhook(request: Request) -> Response:
    """
    Google Drive push-notification receiver.

    Google POSTs here with no body - everything relevant is in headers.
    The very first delivery after registering a channel is always a "sync"
    message (channel setup confirmation, not a real change) and must be
    acked without triggering a sync. Every other state means "something in
    scope may have changed" - the actual diff is discovered by sync_changes()
    via changes.list(), not from anything in this request.
    """
    channel_token = request.headers.get("X-Goog-Channel-Token")
    resource_state = request.headers.get("X-Goog-Resource-State", "")

    if not verify_drive_channel_token(channel_token, get_settings().google_drive_channel_token):
        raise HTTPException(status_code=401, detail="Invalid Drive channel token")

    if resource_state == "sync":
        logger.info("Drive watch channel sync handshake received")
        return Response(status_code=200)

    scheduled = scheduler.schedule_debounced_sync()
    logger.info(
        "Drive webhook: resource_state=%s -> %s",
        resource_state,
        "scheduled new sync" if scheduled else "debounce window already open",
    )
    return Response(status_code=200)


@router.post("/drive/watch/start", dependencies=[Depends(require_admin_key), Depends(_admin_rate_limit)])
async def start_drive_watch() -> dict[str, Any]:
    """
    Manually (re)register the changes.watch() channel. Normally unnecessary -
    the scheduler checks and registers/renews this automatically on startup
    and every drive_watch_renewal_check_interval_hours - but useful right
    after first deploying, or after changing drive_webhook_url.
    """
    try:
        channel_info = await run_in_threadpool(get_drive_client().start_watch)
        return {"status": "ok", "channel": channel_info}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Failed to start Drive watch channel")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/drive/sync", dependencies=[Depends(require_admin_key), Depends(_admin_rate_limit)])
async def trigger_manual_sync() -> dict[str, Any]:
    """Manually run one incremental sync pass, bypassing the webhook/debounce path entirely."""
    try:
        summary = await run_in_threadpool(sync_changes, get_drive_client(), get_knowledge_store())
        return {"status": "ok", **summary}
    except Exception as e:
        logger.exception("Manual Drive sync failed")
        raise HTTPException(status_code=500, detail=str(e)) from e
