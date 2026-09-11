"""Chat runtime: checkpointer, compiled graph singleton and the run_query entrypoint
used by both the REST API and the Slack module."""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from app.config import get_settings
from app.modules.chat.graph import GraphState, build_graph

logger = logging.getLogger(__name__)
settings = get_settings()

_graph = None
_checkpointer: BaseCheckpointSaver | None = None


def get_checkpointer() -> BaseCheckpointSaver:
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    try:
        from langgraph.checkpoint.redis import RedisSaver
        # RedisSaver has no from_url() classmethod (verified against the
        # actual 0.5.2 API, not assumed) - from_conn_string() exists but is
        # a @contextmanager meant for scoped `with` usage, which would close
        # the connection on exit. For an app-lifetime singleton, construct
        # directly and keep it open until process shutdown.
        _checkpointer = RedisSaver(redis_url=settings.redis_url)
        _checkpointer.setup()
        # Mask credentials - redis_url contains the Redis password, which must
        # not end up in container/application logs verbatim.
        _parts = settings.redis_url.split("@", 1)
        _safe_url = f"***@{_parts[1]}" if len(_parts) == 2 else _parts[0]
        logger.info("Using RedisSaver checkpointer (redis://%s)", _safe_url)
    except Exception as e:
        # Falling back here means multi-turn thread memory won't survive a
        # restart and won't be shared across replicas - it does NOT affect
        # single-turn answer correctness. The most common cause is Redis
        # missing RediSearch/RedisJSON (plain `redis:alpine` instead of
        # `redis:8-alpine` - see docker-compose.yml and Known Risks in the
        # proposal doc). Confirmed by reproducing against a bare Redis 7
        # instance: setup() fails on `FT.INFO` with exactly this message.
        logger.warning(
            "Could not initialize RedisSaver (%s). Falling back to MemorySaver "
            "- check Redis has RediSearch/RedisJSON (use redis:8-alpine).", e
        )
        _checkpointer = MemorySaver()

    return _checkpointer


def get_graph():
    global _graph
    if _graph is None:
        checkpointer = get_checkpointer()
        _graph = build_graph(checkpointer=checkpointer)
    return _graph


def run_query(
    query: str,
    thread_id: str = "default",
    *,
    use_sol: bool = False,
) -> dict[str, Any]:
    """
    Convenience entrypoint used by FastAPI and Slack.

    Thread-safe: the Luna/Sol choice is carried in per-invocation graph
    state (model_override), never written to the shared Settings singleton.
    """
    graph = get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: GraphState = {
        "query": query,
        "thread_id": thread_id,
        "model_override": settings.llm_model_upgrade if use_sol else None,
        "retrieved_nodes": [],
        "confidence": 0.0,
        "top_score": 0.0,
        "retrieval_meta": {},
        "action": "",
        "answer": "",
        "citations": [],
        "escalate_to": "",
        "error": None,
    }
    final_state = graph.invoke(initial_state, config=config)

    return {
        "query": final_state.get("query"),
        "thread_id": final_state.get("thread_id"),
        "action": final_state.get("action"),
        "confidence": final_state.get("confidence"),
        "answer": final_state.get("answer"),
        "citations": final_state.get("citations") or [],
        "escalate_to": final_state.get("escalate_to") or "",
        "error": final_state.get("error"),
        "retrieval_meta": final_state.get("retrieval_meta") or {},
    }
