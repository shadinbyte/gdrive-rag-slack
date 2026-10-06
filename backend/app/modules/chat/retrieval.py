"""Hybrid retrieval pipeline.

BM25 + Vector (Chroma) → RRF fusion → Voyage Rerank 2.5 → top-k + confidence.
Uses LlamaIndex primitives only (no Workflows engine).
Compatible with llama-index-core >= 0.14.24, chromadb >= 1.5.9.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import httpx
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

from app.config import get_settings
from app.knowledge_store import KnowledgeStore, get_knowledge_store

logger = logging.getLogger(__name__)


class RerankError(Exception):
    """Rerank call failed or returned nothing usable."""


@dataclass
class RetrievalResult:
    """Final retrieval output ready for generation or escalation."""

    nodes: list[NodeWithScore]
    confidence: float  # 0-100 scale (Voyage relevance_score * 100 of top chunk)
    top_score: float
    query: str
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridRetriever:
    """
    Hybrid retriever:
      1. BM25 top-N
      2. Vector top-N (voyage-4 query embedding)
      3. RRF fusion (k=60)
      4. Truncate candidates to ~500 tokens
      5. Voyage Rerank 2.5 → top 3-5
      6. Confidence = top relevance_score * 100
    """

    def __init__(
        self,
        bm25_top_k: int = 15,
        vector_top_k: int = 15,
        rrf_k: int = 60,
        rerank_top_n: int = 5,
        max_rerank_tokens: int = 500,
        store: KnowledgeStore | None = None,
    ) -> None:
        self.settings = get_settings()
        self._store = store
        self.bm25_top_k = bm25_top_k
        self.vector_top_k = vector_top_k
        self.rrf_k = rrf_k
        self.rerank_top_n = rerank_top_n
        self.max_rerank_tokens = max_rerank_tokens

        self._query_embed_model: OpenAILikeEmbedding | None = None

    # Lazy loaders

    @property
    def store(self) -> KnowledgeStore:
        return self._store if self._store is not None else get_knowledge_store()

    def _get_query_embed_model(self) -> OpenAILikeEmbedding:
        """
        Same fix as KnowledgeStore.get_embed_model(): OpenAIEmbedding's
        constructor unconditionally validates `model` against a hardcoded
        enum of real OpenAI model names and raises ValueError for anything
        else - confirmed by reading get_engine() in
        llama-index-embeddings-openai's source. "voyageai/voyage-4" always
        failed that check, meaning query-time retrieval could never actually
        call the embedding endpoint. OpenAILikeEmbedding does no such
        validation and is the documented approach for OpenAI-compatible
        endpoints with custom model names.
        """
        if self._query_embed_model is not None:
            return self._query_embed_model
        self._query_embed_model = OpenAILikeEmbedding(
            model_name=self.settings.embed_query_model,  # voyage-4
            api_key=self.settings.openrouter_api_key,
            api_base=self.settings.openrouter_base_url,
        )
        return self._query_embed_model

    # Individual retrievers

    def _bm25_retrieve(self, query: str) -> list[NodeWithScore]:
        return self.store.bm25.search(query, self.bm25_top_k)

    def _vector_retrieve(self, query: str) -> list[NodeWithScore]:
        # Built per call from the store's *current* vector store: caching the
        # VectorStoreIndex here kept a handle to a deleted Chroma collection
        # after POST /index (clear_existing) or DELETE /reset, and every later
        # query failed with "Collection does not exist" until a restart.
        index = VectorStoreIndex.from_vector_store(
            vector_store=self.store.vector_store(),
            embed_model=self._get_query_embed_model(),
        )
        return index.as_retriever(similarity_top_k=self.vector_top_k).retrieve(query)

    # RRF Fusion

    def _rrf_fusion(
        self,
        bm25_results: list[NodeWithScore],
        vector_results: list[NodeWithScore],
    ) -> list[NodeWithScore]:
        """Reciprocal Rank Fusion (k=60)."""
        scores: dict[str, float] = {}
        node_map: dict[str, TextNode] = {}

        def add_results(results: list[NodeWithScore]) -> None:
            for rank, nws in enumerate(results, start=1):
                node_id = nws.node.node_id or nws.node.id_
                if node_id is None:
                    continue
                node_map[node_id] = nws.node  # type: ignore
                scores[node_id] = scores.get(node_id, 0.0) + 1.0 / (self.rrf_k + rank)

        add_results(bm25_results)
        add_results(vector_results)

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            NodeWithScore(node=node_map[nid], score=score)
            for nid, score in fused
        ]

    # Truncation for reranker cost control

    def _truncate_text(self, text: str, max_tokens: int = 500) -> str:
        """Rough token estimate (whitespace) and truncate."""
        tokens = text.split()
        if len(tokens) <= max_tokens:
            return text
        return " ".join(tokens[:max_tokens]) + " ..."

    # Voyage Rerank 2.5 via OpenRouter

    def _rerank(
        self,
        query: str,
        candidates: list[NodeWithScore],
        top_n: int,
    ) -> list[NodeWithScore]:
        """
        Call Voyage Rerank 2.5 through OpenRouter and return candidates sorted
        by relevance_score. Raises RerankError on any failure; the caller
        decides the fallback.

        top_n is a parameter, never read from self, so concurrent calls with
        different values cannot interfere.
        """
        if not candidates:
            return []

        documents = [
            self._truncate_text(nws.node.get_content(), self.max_rerank_tokens)
            for nws in candidates
        ]
        payload = {
            "model": self.settings.rerank_model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "HTTP-Referer": "https://github.com/gdrive-rag-slack",
            "X-Title": "gdrive-rag-slack",
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{self.settings.openrouter_base_url}/rerank", json=payload, headers=headers
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as e:
            raise RerankError(str(e)) from e

        # Expected shape: {"results": [{"index": int, "relevance_score": float}, ...]}
        results = data.get("results") or data.get("data") or []
        reranked: list[NodeWithScore] = []
        for item in results:
            idx = item.get("index")
            if idx is None or idx >= len(candidates):
                continue
            score = float(item.get("relevance_score") or item.get("score") or 0.0)
            reranked.append(NodeWithScore(node=candidates[idx].node, score=score))
        if not reranked:
            raise RerankError("empty rerank response")

        reranked.sort(key=lambda x: x.score or 0.0, reverse=True)
        return reranked

    # Public API

    def retrieve(self, query: str, top_n: int | None = None) -> RetrievalResult:
        """
        Full hybrid pipeline.
        Returns RetrievalResult with top nodes and confidence (0-100).

        top_n overrides self.rerank_top_n for this call only. It is passed
        straight through to _rerank() as a local variable, never written
        onto self, so concurrent calls with different top_n values cannot
        interfere with each other.
        """
        if not query or not query.strip():
            return RetrievalResult(
                nodes=[], confidence=0.0, top_score=0.0, query=query
            )

        effective_top_n = top_n if top_n is not None else self.rerank_top_n

        # 1 + 2. Parallel-style retrieval (sequential for simplicity; can be threaded later)
        bm25_results = self._bm25_retrieve(query)
        vector_results = self._vector_retrieve(query)

        logger.info(
            "BM25=%d, Vector=%d results for query=%.50s...",
            len(bm25_results),
            len(vector_results),
            query,
        )

        # 3. RRF
        fused = self._rrf_fusion(bm25_results, vector_results)
        # Keep a reasonable candidate pool for the reranker (max ~30)
        candidates = fused[:30]

        # 4 + 5. Truncate + Rerank
        rerank_failed = False
        try:
            reranked = self._rerank(query, candidates, effective_top_n)
        except RerankError as e:
            # RRF scores are not relevance scores, so confidence is zeroed and
            # the failure is flagged for the graph to report as an error.
            logger.warning("Rerank failed (%s). Falling back to RRF order.", e)
            rerank_failed = True
            reranked = candidates[:effective_top_n]

        # 6. Confidence (Voyage relevance_score is 0-1)
        top_score = 0.0 if rerank_failed or not reranked else float(reranked[0].score or 0.0)
        confidence = top_score * 100.0

        return RetrievalResult(
            nodes=reranked,
            confidence=confidence,
            top_score=top_score,
            query=query,
            metadata={
                "bm25_count": len(bm25_results),
                "vector_count": len(vector_results),
                "fused_count": len(fused),
                "reranked_count": len(reranked),
                "rerank_failed": rerank_failed,
            },
        )


# Singleton
_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def retrieve(query: str, top_k: int = 5) -> RetrievalResult:
    """
    Convenience function for external callers.

    top_k is passed as a per-call argument to HybridRetriever.retrieve(),
    never written onto the shared singleton. This fixes a race condition
    where two concurrent calls with different top_k values could corrupt
    each other's rerank top_n mid-flight - the same class of bug already
    fixed for model selection in graph.py.
    """
    retriever = get_retriever()
    return retriever.retrieve(query, top_n=top_k)
