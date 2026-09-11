"""Chat endpoints: raw retrieval and the full LangGraph query pipeline."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.config import get_settings
from app.core.rate_limit import rate_limit
from app.modules.chat.retrieval import retrieve
from app.modules.chat.schemas import (
    Citation,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    RetrieveRequest,
    RetrieveResponse,
)
from app.modules.chat.service import run_query

logger = logging.getLogger(__name__)
router = APIRouter()

_query_rate_limit = rate_limit("query", get_settings().rate_limit_query_per_minute)


@router.post("/retrieve", response_model=RetrieveResponse, dependencies=[Depends(_query_rate_limit)])
async def retrieve_endpoint(body: RetrieveRequest) -> RetrieveResponse:
    try:
        # retrieve() makes blocking HTTP calls (embedding + rerank); running
        # it inline would stall every other request on this worker for the
        # full round trip. run_in_threadpool keeps the event loop free.
        result = await run_in_threadpool(retrieve, body.query, top_k=body.top_k)
    except Exception as e:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=str(e)) from e

    chunks = []
    for nws in result.nodes:
        meta = nws.node.metadata or {}
        text = nws.node.get_content()
        chunks.append(
            RetrievedChunk(
                text=text[:800] + ("..." if len(text) > 800 else ""),
                score=float(nws.score or 0.0),
                file_name=meta.get("file_name"),
                drive_file_id=meta.get("drive_file_id"),
                page_number=meta.get("page_number"),
                chunk_index=meta.get("chunk_index"),
            )
        )

    return RetrieveResponse(
        query=result.query,
        confidence=result.confidence,
        top_score=result.top_score,
        chunks=chunks,
        metadata=result.metadata,
    )


# Full Query (Phase 3) – LangGraph


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(_query_rate_limit)])
async def query_endpoint(body: QueryRequest) -> QueryResponse:
    """
    Full RAG pipeline via LangGraph:
    retrieve → confidence_check → generate | escalate
    """
    try:
        # graph.invoke() is synchronous and does blocking HTTP calls
        # (retrieval, rerank, generation). Offload to the threadpool so one
        # slow query doesn't stall every other concurrent Slack thread.
        result = await run_in_threadpool(
            run_query,
            query=body.query,
            thread_id=body.thread_id,
            use_sol=body.use_sol,
        )
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e)) from e

    citations = [
        Citation(
            index=c.get("index", 0),
            file_name=c.get("file_name"),
            page_number=c.get("page_number"),
            drive_file_id=c.get("drive_file_id"),
            score=c.get("score"),
        )
        for c in (result.get("citations") or [])
    ]

    return QueryResponse(
        query=result.get("query") or body.query,
        thread_id=result.get("thread_id") or body.thread_id,
        action=result.get("action") or "escalate",
        confidence=float(result.get("confidence") or 0.0),
        answer=result.get("answer") or "",
        citations=citations,
        escalate_to=result.get("escalate_to") or "",
        error=result.get("error"),
        retrieval_meta=result.get("retrieval_meta") or {},
    )


# Slack (Phase 4)
