"""Slack Events API endpoint."""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.core.rate_limit import rate_limit
from app.modules.slack import service
from app.modules.slack.signature import verify_request

logger = logging.getLogger(__name__)
router = APIRouter()

_slack_rate_limit = rate_limit("slack", get_settings().rate_limit_slack_per_minute)


@router.post("/slack/events", dependencies=[Depends(_slack_rate_limit)])
async def slack_events(request: Request, background_tasks: BackgroundTasks) -> Any:
    """
    Slack Events API receiver.

    Must return within Slack's ~3s window or Slack retries the delivery, so
    this only verifies, dedupes, and hands off - all real work (retrieve ->
    rerank -> generate) happens in a background task after we've responded.
    """
    body = await request.body()

    if not verify_request(
        body=body,
        timestamp=request.headers.get("X-Slack-Request-Timestamp"),
        signature=request.headers.get("X-Slack-Signature"),
    ):
        raise HTTPException(status_code=401, detail="Invalid Slack signature")

    payload = json.loads(body)

    # One-time handshake when the Events API subscription is (re)configured
    if payload.get("type") == "url_verification":
        return {"challenge": payload.get("challenge")}

    if payload.get("type") == "event_callback":
        # is_duplicate_event does a blocking redis SET NX - run it in the
        # threadpool like every other blocking call in this async route,
        # so a slow Redis connection can't stall the event loop (and with
        # it every concurrent request).
        if await run_in_threadpool(service.is_duplicate_event, payload.get("event_id")):
            logger.info("Dropping duplicate Slack event_id=%s", payload.get("event_id"))
            return Response(status_code=200)

        event = payload.get("event") or {}
        background_tasks.add_task(service.process_slack_event, event, service.get_bot_user_id())

    return Response(status_code=200)
