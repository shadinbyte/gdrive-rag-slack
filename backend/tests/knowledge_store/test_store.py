from unittest.mock import patch

import pytest
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import TextNode

from app.knowledge_store import KnowledgeStore
from app.modules.chat.retrieval import HybridRetriever

# rank-bm25 gives every term a non-positive IDF on a one-chunk corpus, so tests keep filler chunks
FILLER = [
    TextNode(text="shipping uses courier partners", metadata={"drive_file_id": "b"}),
    TextNode(text="support hours are weekdays", metadata={"drive_file_id": "c"}),
]


def _chunk(text: str, file_id: str = "a") -> TextNode:
    return TextNode(text=text, metadata={"drive_file_id": file_id})


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path))
    s = KnowledgeStore()
    s.get_embed_model = lambda: MockEmbedding(embed_dim=8)  # type: ignore[method-assign]
    yield s
    s.close()


def _texts(store: KnowledgeStore) -> set[str]:
    return {text for _, text, _ in store._load_chunks()}


def test_index_embed_model_accepts_voyage_model_name():
    """Regression: OpenAIEmbedding rejects non-OpenAI model names; OpenAILikeEmbedding must be used."""
    s = KnowledgeStore()
    model = s.get_embed_model()
    assert type(model).__name__ == "OpenAILikeEmbedding"
    assert model.model_name == s.settings.embed_index_model


def test_rewriting_the_store_never_leaves_retriever_with_stale_handles(store):
    """
    Regression: the retriever cached its VectorStoreIndex, so after a full re-index
    or /reset every query failed with "Collection does not exist" until restart.
    """
    embed = MockEmbedding(embed_dim=8)
    retriever = HybridRetriever(store=store)
    retriever._get_query_embed_model = lambda: embed  # type: ignore[method-assign]

    store.add_nodes([_chunk("refunds take five days"), *FILLER])
    assert retriever._bm25_retrieve("five")

    store.add_nodes([_chunk("refunds take three days"), *FILLER], clear_existing=True)
    vector_texts = [n.node.get_content() for n in retriever._vector_retrieve("refund")]
    assert "refunds take three days" in vector_texts
    assert "refunds take five days" not in vector_texts
    assert retriever._bm25_retrieve("five") == []
    assert retriever._bm25_retrieve("three")


def test_replace_file_swaps_only_that_files_chunks(store):
    store.add_nodes([_chunk("old policy text"), *FILLER])

    store.replace_file("a", [_chunk("new policy text")])

    assert _texts(store) == {"new policy text", *(n.text for n in FILLER)}
    assert store.bm25.search("new", 5)
    assert store.bm25.search("old", 5) == []


def test_replace_file_keeps_old_chunks_when_insert_fails(store):
    """Insert-then-delete: a failed embed must not leave the file missing from answers."""
    store.add_nodes([_chunk("old policy text"), *FILLER])

    with patch.object(store, "add_nodes", side_effect=RuntimeError("embedding API down")), \
         pytest.raises(RuntimeError):
        store.replace_file("a", [_chunk("new policy text")])

    assert "old policy text" in _texts(store)


def test_reset_is_idempotent(store):
    store.reset()
    store.reset()
    assert store.stats()["count"] == 0
