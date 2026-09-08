"""Request/response models for the chat endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(BaseModel):
    text: str
    score: float
    file_name: str | None = None
    drive_file_id: str | None = None
    page_number: int | None = None
    chunk_index: int | None = None


class RetrieveResponse(BaseModel):
    query: str
    confidence: float
    top_score: float
    chunks: list[RetrievedChunk]
    metadata: dict[str, Any] = {}


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    thread_id: str = Field(default="default", description="Slack thread_ts or any conversation id")
    use_sol: bool = Field(default=False, description="Use GPT-6.1 Sol instead of GPT-6 Luna")


class Citation(BaseModel):
    index: int
    file_name: str | None = None
    page_number: int | None = None
    drive_file_id: str | None = None
    score: float | None = None


class QueryResponse(BaseModel):
    query: str
    thread_id: str
    action: str                    # "generate" | "escalate"
    confidence: float
    answer: str
    citations: list[Citation] = []
    escalate_to: str = ""
    error: str | None = None
    retrieval_meta: dict[str, Any] = {}
