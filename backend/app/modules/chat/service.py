"""Chat runtime: the compiled graph and the run_query entrypoint used by both
the REST API and the Slack module."""

from __future__ import annotations

from typing import Any

from langgraph.graph.state import CompiledStateGraph

from app.config import get_settings
from app.modules.chat.graph import GraphState, build_graph

_graph: CompiledStateGraph | None = None


def get_graph() -> CompiledStateGraph:
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_query(
    query: str,
    thread_id: str = "default",
    *,
    use_sol: bool = False,
) -> dict[str, Any]:
    """
    Answer one question. thread_id only labels the request (Slack thread ts);
    no state is kept between calls.

    Thread-safe: the Luna/Sol choice is carried in per-invocation graph
    state (model_override), never written to the shared Settings singleton.
    """
    initial_state: GraphState = {
        "query": query,
        "thread_id": thread_id,
        "model_override": get_settings().llm_model_upgrade if use_sol else None,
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
    final_state = get_graph().invoke(initial_state)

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
