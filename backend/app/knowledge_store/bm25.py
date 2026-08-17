"""In-memory BM25 index over the chunks held in the knowledge store.

rank-bm25 has no incremental API, so any write to the store invalidates the
index and the next search rebuilds it from the store. Callers never need to
remember to refresh it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from llama_index.core.schema import NodeWithScore, TextNode
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# One stored chunk: (chunk id, text, metadata)
Chunk = tuple[str, str, dict]


class Bm25Index:
    def __init__(self, load_chunks: Callable[[], list[Chunk]]) -> None:
        self._load_chunks = load_chunks
        self._lock = threading.Lock()
        self._ready = False
        self._bm25: BM25Okapi | None = None
        self._nodes: list[TextNode] = []

    def invalidate(self) -> None:
        """Mark the index stale; the next search rebuilds it."""
        with self._lock:
            self._ready = False

    def rebuild(self) -> None:
        """Force a rebuild now (normally unnecessary, search rebuilds lazily)."""
        self.invalidate()
        self._snapshot()

    def _snapshot(self) -> tuple[BM25Okapi | None, list[TextNode]]:
        # Build under the lock and hand back a consistent (index, nodes) pair,
        # so a search never sees an index from one build and nodes from another.
        with self._lock:
            if not self._ready:
                self._build()
            return self._bm25, self._nodes

    def _build(self) -> None:
        nodes: list[TextNode] = []
        corpus_tokens: list[list[str]] = []
        for node_id, text, meta in self._load_chunks():
            if not text:
                continue
            nodes.append(TextNode(text=text, id_=node_id, metadata=meta or {}))
            # Simple whitespace tokenization for BM25
            corpus_tokens.append(text.lower().split())

        self._nodes = nodes
        self._bm25 = BM25Okapi(corpus_tokens) if nodes else None
        self._ready = True
        if nodes:
            logger.info("BM25 index built with %d documents", len(nodes))

    def search(self, query: str, top_k: int) -> list[NodeWithScore]:
        bm25, nodes = self._snapshot()
        if bm25 is None or not nodes:
            return []

        scores = bm25.get_scores(query.lower().split())
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: list[NodeWithScore] = []
        for idx in ranked:
            score = float(scores[idx])
            if score <= 0:
                continue
            results.append(NodeWithScore(node=nodes[idx], score=score))
        return results
