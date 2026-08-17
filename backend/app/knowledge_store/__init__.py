"""Shared knowledge store (Chroma + embeddings + BM25) used by documents and chat."""

from app.knowledge_store.store import KnowledgeStore, get_knowledge_store

__all__ = ["KnowledgeStore", "get_knowledge_store"]
