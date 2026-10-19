import threading
import time
from unittest.mock import patch

from llama_index.core.schema import NodeWithScore, TextNode

from app.modules.chat.retrieval import HybridRetriever, retrieve


def _retriever(bm25_hits: int = 0) -> HybridRetriever:
    """Retriever with BM25 and vector I/O stubbed out."""
    hits = [NodeWithScore(node=TextNode(text=f"doc {i}", id_=f"n{i}"), score=1.0) for i in range(bm25_hits)]
    r = HybridRetriever()
    r._bm25_retrieve = lambda query: hits  # type: ignore[method-assign]
    r._vector_retrieve = lambda query: []  # type: ignore[method-assign]
    return r


def test_query_embed_model_accepts_voyage_model_name():
    """Regression: OpenAIEmbedding rejects non-OpenAI model names; OpenAILikeEmbedding must be used."""
    r = HybridRetriever()
    model = r._get_query_embed_model()
    assert type(model).__name__ == "OpenAILikeEmbedding"
    assert model.model_name == r.settings.embed_query_model


def test_module_level_retrieve_does_not_mutate_singleton():
    retriever = _retriever()
    retriever.rerank_top_n = 5
    with patch("app.modules.chat.retrieval.get_retriever", return_value=retriever), \
         patch.object(HybridRetriever, "_rerank", lambda self, q, c, top_n: []):
        retrieve("question", top_k=10)
    assert retriever.rerank_top_n == 5


def test_concurrent_calls_keep_their_own_top_n():
    """Regression: top_n used to be written onto the shared retriever and leaked between threads."""
    retriever = _retriever()
    retriever.rerank_top_n = 5
    observed: dict[str, int] = {}

    def slow_rerank(self, query, candidates, top_n):
        time.sleep(0.05)
        observed[query] = top_n
        return []

    with patch.object(HybridRetriever, "_rerank", slow_rerank):
        threads = [
            threading.Thread(target=retriever.retrieve, args=("wants-3",), kwargs={"top_n": 3}),
            threading.Thread(target=retriever.retrieve, args=("wants-10",), kwargs={"top_n": 10}),
        ]
        for t in threads:
            t.start()
            time.sleep(0.01)
        for t in threads:
            t.join()

    assert observed == {"wants-3": 3, "wants-10": 10}
    assert retriever.rerank_top_n == 5


def test_rerank_failure_falls_back_and_flags_it():
    retriever = _retriever(bm25_hits=5)
    with patch("httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.side_effect = Exception("network down")
        result = retriever.retrieve("query", top_n=2)

    assert len(result.nodes) == 2
    assert result.metadata["rerank_failed"] is True
    assert result.confidence == 0.0


def test_rerank_success_sets_confidence_from_top_score():
    retriever = _retriever(bm25_hits=3)
    with patch("httpx.Client") as client_cls:
        response = client_cls.return_value.__enter__.return_value.post.return_value
        response.json.return_value = {"results": [{"index": 2, "relevance_score": 0.8},
                                                  {"index": 0, "relevance_score": 0.4}]}
        result = retriever.retrieve("query", top_n=2)

    assert [n.node.get_content() for n in result.nodes] == ["doc 2", "doc 0"]
    assert result.confidence == 80.0
    assert result.metadata["rerank_failed"] is False
