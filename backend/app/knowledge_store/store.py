"""Knowledge store: the one place that owns Chroma, the index embedding model
and the BM25 index.

Both features that touch the indexed chunks go through this class:
the documents module writes (add / delete / reset) and the chat module reads
(vector store handle, BM25 search). Every write invalidates BM25 and drops any
cached handle to a collection that was just recreated, so readers can never
hold a stale reference.

Compatible with chromadb >= 1.5 and llama-index-core >= 0.14.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.config import get_settings
from app.knowledge_store.bm25 import Bm25Index, Chunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "gdrive_docs"
_COLLECTION_METADATA = {"hnsw:space": "cosine"}


class KnowledgeStore:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: chromadb.ClientAPI | None = None
        self._vector_store: ChromaVectorStore | None = None
        self._embed_model: OpenAILikeEmbedding | None = None
        self._lock = threading.RLock()
        self.bm25 = Bm25Index(self._load_chunks)

    # Chroma handles

    def get_client(self) -> chromadb.ClientAPI:
        with self._lock:
            if self._client is not None:
                return self._client
            persist_dir = Path(self.settings.chroma_persist_dir)
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            return self._client

    def close(self) -> None:
        """Release Chroma resources (important on chromadb >= 1.5 to avoid SQLite locks)."""
        with self._lock:
            if self._client is not None:
                try:
                    # chromadb's ClientAPI type stub omits close() even though
                    # the concrete PersistentClient implementation has it and
                    # it works correctly - verified directly against chromadb
                    # 1.5.9 at runtime.
                    self._client.close()  # type: ignore[attr-defined]
                except Exception as e:
                    logger.warning("Error closing Chroma client: %s", e)
                finally:
                    self._client = None
                    self._vector_store = None

    def _get_or_create_collection(self) -> Any:
        return self.get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            metadata=_COLLECTION_METADATA,
        )

    def _get_collection_if_exists(self) -> Any | None:
        try:
            return self.get_client().get_collection(COLLECTION_NAME)
        except Exception:
            return None

    def vector_store(self) -> ChromaVectorStore:
        """Vector store bound to the *current* collection. Never cache the result
        across writes: build a VectorStoreIndex from it per query."""
        with self._lock:
            if self._vector_store is None:
                self._vector_store = ChromaVectorStore(chroma_collection=self._get_or_create_collection())
            return self._vector_store

    def get_embed_model(self) -> OpenAILikeEmbedding:
        """
        OpenRouter-compatible embedding model for indexing (voyage-4-large).

        Uses OpenAILikeEmbedding, not OpenAIEmbedding: OpenAIEmbedding
        unconditionally does OpenAIEmbeddingModelType(model), which raises
        ValueError for any model string outside its hardcoded enum of real
        OpenAI model names ("voyageai/voyage-4-large" always failed this,
        silently breaking indexing for every OpenRouter-routed embedding
        model). OpenAILikeEmbedding does no such validation.
        """
        with self._lock:
            if self._embed_model is None:
                self._embed_model = OpenAILikeEmbedding(
                    model_name=self.settings.embed_index_model,
                    api_key=self.settings.openrouter_api_key,
                    api_base=self.settings.openrouter_base_url,
                    embed_batch_size=32,
                )
            return self._embed_model

    # Writes (every one of these invalidates BM25)

    def add_nodes(self, nodes: list[TextNode], *, clear_existing: bool = False) -> int:
        if not nodes:
            logger.warning("No nodes to index")
            return 0

        # Deliberately not setting LlamaSettings.embed_model (the global
        # singleton): the embed model is passed explicitly below.
        if clear_existing:
            self._recreate_collection()

        index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store(),
            embed_model=self.get_embed_model(),
        )
        try:
            index.insert_nodes(nodes)
        finally:
            self.bm25.invalidate()
        logger.info("Successfully indexed %d nodes", len(nodes))
        return len(nodes)

    def delete_file(self, drive_file_id: str) -> int:
        """
        Delete every indexed chunk belonging to one Drive file. No-op if the
        file was never indexed. Called before re-inserting updated content
        (avoids duplicate/stale chunks) and when a file is removed, trashed,
        or moved out of the watched folder tree.
        """
        collection = self._get_collection_if_exists()
        if collection is None:
            return 0
        ids = collection.get(where={"drive_file_id": drive_file_id}).get("ids", [])
        if ids:
            collection.delete(ids=ids)
            self.bm25.invalidate()
        return len(ids)

    def replace_file(self, drive_file_id: str, nodes: list[TextNode]) -> int:
        """
        Swap one file's chunks: insert the new ones first, then delete the old
        ones by id. If the insert fails the old chunks stay searchable, and
        there is no window where the file is missing from answers.
        """
        collection = self._get_collection_if_exists()
        old_ids: list[str] = []
        if collection is not None:
            old_ids = collection.get(where={"drive_file_id": drive_file_id}).get("ids", [])

        self.add_nodes(nodes)

        if old_ids:
            self._get_or_create_collection().delete(ids=old_ids)
            self.bm25.invalidate()
        return len(nodes)

    def reset(self) -> None:
        """Drop every chunk. Idempotent: a fresh deployment has nothing to delete."""
        self._recreate_collection()

    def _recreate_collection(self) -> None:
        with self._lock:
            client = self.get_client()
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            self._vector_store = None
            self._get_or_create_collection()
            self.bm25.invalidate()

    # Reads

    def indexed_modified_time(self, drive_file_id: str) -> str | None:
        """Return the last_modified value stored on this file's indexed chunks, if any."""
        collection = self._get_collection_if_exists()
        if collection is None:
            return None
        existing = collection.get(where={"drive_file_id": drive_file_id}, limit=1)
        metadatas = existing.get("metadatas") or []
        if not metadatas:
            return None
        value = metadatas[0].get("last_modified")
        return str(value) if value is not None else None

    def stats(self) -> dict[str, Any]:
        try:
            collection = self.get_client().get_collection(COLLECTION_NAME)
            return {
                "name": collection.name,
                "count": collection.count(),
                "metadata": collection.metadata,
            }
        except Exception as e:
            return {"error": str(e), "count": 0}

    def _load_chunks(self) -> list[Chunk]:
        collection = self._get_collection_if_exists()
        if collection is None:
            logger.warning("No Chroma collection yet")
            return []
        result = collection.get(include=["documents", "metadatas"])
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        ids = result.get("ids") or []
        return [
            (node_id, text, dict(meta or {}))
            for text, meta, node_id in zip(documents, metadatas, ids, strict=False)
        ]


_store: KnowledgeStore | None = None
_store_lock = threading.Lock()


def get_knowledge_store() -> KnowledgeStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = KnowledgeStore()
        return _store
