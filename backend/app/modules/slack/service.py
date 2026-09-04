"""Slack Events API integration (Phase 4).

Flow:
  Slack -> POST /slack/events -> verify signature -> ack in <3s
        -> FastAPI background task -> LangGraph run_query()
        -> chat.postMessage / chat.update with citations, or escalation tag

Compatible with slack-sdk >= 3.43.0, redis >= 5.2.0.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

from app.config import get_settings
from app.core.redis_client import get_redis_client
from app.modules.chat.service import run_query

logger = logging.getLogger(__name__)
settings = get_settings()

# Slack retries a delivery if we don't return within ~3s, and again for the
# next couple of failures. Event types we actually act on; everything else
# is acked and dropped.
HANDLED_EVENT_TYPES = {"app_mention", "message"}

SOL_TRIGGER = "use sol"
# Word boundaries so "use solar panels" or "use solutions" never flips the model.
_SOL_TRIGGER_RE = re.compile(rf"\b{re.escape(SOL_TRIGGER)}\b", re.IGNORECASE)


# Lazy singletons

_slack_client: WebClient | None = None


def get_slack_client() -> WebClient:
    global _slack_client
    if _slack_client is None:
        _slack_client = WebClient(token=settings.slack_bot_token)
    return _slack_client


_bot_user_id: str | None = None


def get_bot_user_id() -> str | None:
    return _bot_user_id


def resolve_bot_identity() -> None:
    """Look up our own Slack user id once at startup, so @mentions can be stripped."""
    global _bot_user_id
    if not settings.slack_bot_token:
        return
    try:
        auth = get_slack_client().auth_test()
        _bot_user_id = auth.get("user_id")
        logger.info("Slack bot identity resolved: %s", _bot_user_id)
    except Exception as e:
        logger.warning("Could not resolve Slack bot identity: %s", e)


# Dedup

def is_duplicate_event(event_id: str | None) -> bool:
    """
    Slack redelivers events on ack timeout or non-2xx responses, always with
    the same event_id. SET NX EX gives us an atomic "have I seen this"
    check. If Redis is unreachable we fail OPEN (process the event, possibly
    twice) rather than silently dropping real user questions.
    """
    if not event_id:
        return False
    try:
        client = get_redis_client()
        was_set = client.set(
            f"slack:dedup:{event_id}",
            "1",
            nx=True,
            ex=settings.slack_event_dedup_ttl_seconds,
        )
        return not was_set
    except Exception as e:
        logger.warning("Redis dedup check failed (%s) - processing event anyway", e)
        return False


# Escalation mention mapping

def _load_escalation_mentions() -> dict[str, str]:
    if not settings.escalation_mentions_json:
        return {}
    try:
        parsed = json.loads(settings.escalation_mentions_json)
        return {str(k): str(v) for k, v in parsed.items()}
    except (json.JSONDecodeError, AttributeError) as e:
        logger.warning("Invalid ESCALATION_MENTIONS_JSON, ignoring: %s", e)
        return {}


_ESCALATION_MENTIONS = _load_escalation_mentions()


def resolve_mention(team_tag: str) -> str:
    """Map '@hr-team' to a real Slack mention if configured, else pass through."""
    return _ESCALATION_MENTIONS.get(team_tag, team_tag)


# Formatting

def _drive_link(drive_file_id: str | None) -> str | None:
    if not drive_file_id:
        return None
    return f"https://drive.google.com/file/d/{drive_file_id}/view"


def format_citations(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return ""
    lines = []
    for c in citations:
        name = c.get("file_name") or "unknown source"
        page = c.get("page_number")
        link = _drive_link(c.get("drive_file_id"))
        label = f"{name}" + (f" (p.{page})" if page else "")
        lines.append(f"[{c.get('index')}] <{link}|{label}>" if link else f"[{c.get('index')}] {label}")
    return "\n".join(lines)


def format_answer(result: dict[str, Any]) -> str:
    """Build the Slack mrkdwn message body for a generate or escalate result."""
    if result.get("action") == "escalate":
        escalate_to = resolve_mention(result.get("escalate_to") or "@support-team")
        return f"{result.get('answer', '')}\n\ncc {escalate_to}"

    answer = result.get("answer", "").strip()
    citations_block = format_citations(result.get("citations") or [])
    if citations_block:
        return f"{answer}\n\n*Sources:*\n{citations_block}"
    return answer


def split_for_slack(text: str) -> tuple[str, str | None]:
    """
    Enforce the 2500-char trim point from the design doc. Returns
    (head, overflow). overflow is None when no split was needed.
    """
    limit = settings.slack_answer_char_limit
    if len(text) <= limit:
        return text, None
    cut = text.rfind("\n", 0, limit - 40)
    if cut < limit // 2:
        cut = limit - 40
    head = text[:cut].rstrip() + "\n\n_(continued in thread \u2193)_"
    overflow = text[cut:].lstrip()
    return head, overflow


# Event handling

def _should_handle(event: dict[str, Any]) -> bool:
    """Filter out bot echoes, message edits/deletes, and other noise."""
    if event.get("bot_id"):
        return False
    if event.get("subtype"):  # message_changed, message_deleted, channel_join, ...
        return False
    if event.get("type") not in HANDLED_EVENT_TYPES:
        return False
    if not (event.get("text") or "").strip():
        return False
    return True


def _extract_query(event: dict[str, Any], bot_user_id: str | None) -> tuple[str, bool]:
    """Strip the @bot mention and detect the 'use sol' trigger phrase."""
    text = event.get("text") or ""
    if bot_user_id:
        text = text.replace(f"<@{bot_user_id}>", "").strip()

    use_sol = _SOL_TRIGGER_RE.search(text) is not None
    if use_sol:
        # Remove the trigger phrase (case-insensitive) so it doesn't pollute the query
        text = _SOL_TRIGGER_RE.sub("", text, count=1).strip(" ,.:;-")

    return text, use_sol


def process_slack_event(event: dict[str, Any], bot_user_id: str | None = None) -> None:
    """
    Runs as a FastAPI background task, after /slack/events has already
    returned 200 to Slack. Any exception here is logged, not surfaced to
    Slack (there is nothing left to respond to).
    """
    if not _should_handle(event):
        return

    channel = event.get("channel")
    thread_ts = event.get("thread_ts") or event.get("ts")
    if not channel or not thread_ts:
        logger.warning(
            "Slack event missing channel or ts, dropping: type=%s", event.get("type")
        )
        return
    query, use_sol = _extract_query(event, bot_user_id)
    if not query:
        return

    client = get_slack_client()

    # Post an immediate placeholder so the channel sees activity right away -
    # a full retrieve -> rerank -> generate pass can take several seconds,
    # well past what feels responsive with no acknowledgment at all.
    try:
        placeholder = client.chat_postMessage(
            channel=channel,
            thread_ts=thread_ts,
            text="\U0001f9e0 Looking into it\u2026",
        )
    except SlackApiError as e:
        logger.exception("Failed to post placeholder message: %s", e)
        return

    try:
        result = run_query(query=query, thread_id=thread_ts, use_sol=use_sol)
    except Exception:
        logger.exception("run_query failed for thread %s", thread_ts)
        result = {
            "action": "escalate",
            "answer": "Something went wrong answering this one.",
            "escalate_to": "@support-team",
            "citations": [],
        }

    body = format_answer(result)
    head, overflow = split_for_slack(body)

    try:
        client.chat_update(channel=channel, ts=placeholder["ts"], text=head)
        if overflow:
            client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=overflow)
    except SlackApiError as e:
        logger.exception("Failed to update/post final Slack message: %s", e)


# NOTE (documented scope decision, not an oversight):
# The design doc calls for throttled chat.update calls every ~1-1.5s to
# give a token-streaming feel. That requires generate_node in graph.py to
# become a streaming generator (LangGraph custom stream mode) instead of
# returning a single dict update, which is a graph-shape change, not a
# Slack-layer one. Implemented here: single placeholder -> single final
# update. Tracked as Phase 4b in IMPLEMENTATION_STATUS.md.
