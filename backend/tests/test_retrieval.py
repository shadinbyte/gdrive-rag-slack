"""
Regression tests for the rerank top_n race condition (audit.md section 5.2).

Before the fix, HybridRetriever.retrieve() and the module-level retrieve()
helper mutated the shared retriever singleton's self.rerank_top_n attribute
in place, then restored it in a finally block. Under concurrent /retrieve
traffic (FastAPI runs sync endpoints in a threadpool), two overlapping calls
with different top_k values could stomp each other's rerank_top_n mid-flight,
because _rerank() read self.rerank_top_n only after the BM25 + vector I/O had
already introduced a race window.

The fix threads top_n through as a plain function argument end to end
(HybridRetriever.retrieve(query, top_n=...) -> _rerank(query, candidates,
top_n)), so no concurrent call ever touches another call's state. This
mirrors the fix already applied to the model-choice bug in graph.py
(model travels through GraphState, not a mutated Settings singleton).
"""

import threading
import time
from unittest.mock import patch

from app.modules.chat.retrieval import HybridRetriever, retrieve


def _retriever_with_mocked_io() -> HybridRetriever:
    """A HybridRetriever with BM25/vector I/O stubbed out, so tests never
    touch Chroma or the network. _rerank is the one method under test."""
    r = HybridRetriever()
    r._bm25_retrieve = lambda query: []  # type: ignore[method-assign]
    r._vector_retrieve = lambda query: []  # type: ignore[method-assign]
    return r


def test_rerank_receives_the_top_n_passed_to_retrieve_not_instance_default():
    """_rerank() must be called with the top_n the caller asked for, never
    with self.rerank_top_n, even though the instance default is different."""
    retriever = _retriever_with_mocked_io()
    retriever.rerank_top_n = 5  # instance default, deliberately different

    captured: dict[str, int] = {}

    def fake_rerank(self, query, candidates, top_n):
        captured["top_n"] = top_n
        return []

    with patch.object(HybridRetriever, "_rerank", fake_rerank):
        retriever.retrieve("some question", top_n=3)

    assert captured["top_n"] == 3
    # The instance default must be untouched - nothing was ever written to it.
    assert retriever.rerank_top_n == 5


def test_module_level_retrieve_does_not_mutate_singleton_state():
    """The convenience retrieve(query, top_k) function must not leave any
    trace on the shared singleton after it returns."""
    with patch("app.modules.chat.retrieval.get_retriever") as mock_get_retriever:
        retriever = _retriever_with_mocked_io()
        retriever.rerank_top_n = 5
        mock_get_retriever.return_value = retriever

        captured: dict[str, int] = {}

        def fake_rerank(self, query, candidates, top_n):
            captured["top_n"] = top_n
            return []

        with patch.object(HybridRetriever, "_rerank", fake_rerank):
            retrieve("some question", top_k=10)

        assert captured["top_n"] == 10
        assert retriever.rerank_top_n == 5  # never mutated


def test_concurrent_retrieve_calls_do_not_corrupt_each_others_top_n():
    """
    The core regression test. Two threads call retrieve() on the SAME
    shared retriever instance with different top_k values, with an
    artificial delay standing in for the real BM25 + vector + rerank
    network round trip. Before the fix, this reliably produced
    cross-contamination (see audit.md 5.2's reproduction output). After
    the fix, each call must observe only its own top_n, and the shared
    instance default must be unchanged once both calls complete.
    """
    retriever = _retriever_with_mocked_io()
    retriever.rerank_top_n = 5  # instance default, should survive untouched

    observed: list[tuple[str, int]] = []
    lock = threading.Lock()

    def fake_rerank(self, query, candidates, top_n):
        # Simulate the network latency window during which the old code's
        # shared-state mutation used to get clobbered by the other thread.
        time.sleep(0.05)
        with lock:
            observed.append((query, top_n))
        return []

    def call(top_k: int, query: str):
        retriever.retrieve(query, top_n=top_k)

    # Patch once, around both threads. Entering/exiting unittest.mock.patch
    # concurrently from multiple threads on the same class attribute is not
    # itself thread-safe (each context manager saves/restores "the original"
    # independently, so interleaved enter/exit across threads can leave the
    # attribute monkey-patched after both blocks claim to have exited) - that
    # is a test-harness hazard, not the production race this test targets.
    with patch.object(HybridRetriever, "_rerank", fake_rerank):
        t1 = threading.Thread(target=call, args=(3, "query-wants-3"))
        t2 = threading.Thread(target=call, args=(10, "query-wants-10"))
        t1.start()
        time.sleep(0.01)  # stagger start, matching the original reproduction
        t2.start()
        t1.join()
        t2.join()

    observed_by_query = dict(observed)
    assert observed_by_query["query-wants-3"] == 3
    assert observed_by_query["query-wants-10"] == 10
    # The critical assertion: the shared instance default must be exactly
    # what it was before either call started, with no leakage either way.
    assert retriever.rerank_top_n == 5


def test_rerank_falls_back_to_top_n_slice_on_http_failure():
    """The degraded-mode fallback (rerank call fails -> return RRF order)
    must also respect the explicit top_n argument, not self.rerank_top_n."""
    retriever = _retriever_with_mocked_io()
    retriever.rerank_top_n = 99  # deliberately wrong, to prove it's unused

    from llama_index.core.schema import NodeWithScore, TextNode

    candidates = [
        NodeWithScore(node=TextNode(text=f"doc {i}", id_=str(i)), score=1.0)
        for i in range(5)
    ]

    with patch("httpx.Client") as mock_client_cls:
        mock_client_cls.return_value.__enter__.return_value.post.side_effect = (
            Exception("network down")
        )
        result = retriever._rerank("query", candidates, top_n=2)

    assert len(result) == 2


def test_rewriting_the_store_never_leaves_retriever_with_stale_handles(tmp_path, monkeypatch):
    """
    Regression: the retriever cached its VectorStoreIndex, so after POST /index
    (clear_existing) or DELETE /reset it kept a handle to a deleted Chroma
    collection ("Collection does not exist") until restart. BM25 must also see
    the rewritten content without anyone calling a rebuild.
    """
    from llama_index.core.embeddings import MockEmbedding
    from llama_index.core.schema import TextNode

    from app.config import get_settings
    from app.knowledge_store import KnowledgeStore

    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))
    get_settings.cache_clear()
    embed = MockEmbedding(embed_dim=8)
    store = KnowledgeStore()
    store.get_embed_model = lambda: embed  # type: ignore[method-assign]
    retriever = HybridRetriever(store=store)
    retriever._get_query_embed_model = lambda: embed  # type: ignore[method-assign]

    # rank-bm25 gives every term a non-positive IDF on a 1-chunk corpus, so use filler chunks
    filler = [
        TextNode(text="shipping uses courier partners", metadata={"drive_file_id": "b"}),
        TextNode(text="support hours are weekdays", metadata={"drive_file_id": "c"}),
    ]
    store.add_nodes([TextNode(text="refunds take five days", metadata={"drive_file_id": "a"}), *filler])
    assert retriever._vector_retrieve("refund")
    assert retriever._bm25_retrieve("five")

    store.add_nodes(
        [TextNode(text="refunds take three days", metadata={"drive_file_id": "a"}), *filler], clear_existing=True
    )
    try:
        vector_hits = retriever._vector_retrieve("refund")
        assert "refunds take three days" in [n.node.get_content() for n in vector_hits]
        assert "refunds take five days" not in [n.node.get_content() for n in vector_hits]
        assert retriever._bm25_retrieve("five") == []
        assert retriever._bm25_retrieve("three")
    finally:
        store.close()
