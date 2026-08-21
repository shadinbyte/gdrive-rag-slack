"""Request/response models for the documents endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    folder_id: str | None = Field(default=None)
    clear_existing: bool = Field(default=True)


class IndexResponse(BaseModel):
    status: str
    documents_loaded: int
    chunks_indexed: int
    elapsed_seconds: float
    folder_id: str | None = None
    timestamp: str
