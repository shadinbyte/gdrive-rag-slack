from app.knowledge_store import KnowledgeStore
from app.modules.chat.retrieval import HybridRetriever


def test_index_embed_model_accepts_voyage_model_name():
    """
    Regression test: OpenAIEmbedding.__init__ unconditionally validates
    `model` against a hardcoded enum of real OpenAI model names
    (get_engine() -> OpenAIEmbeddingModelType(model)) and raises ValueError
    for anything else - confirmed by reading the installed
    llama-index-embeddings-openai source. "voyageai/voyage-4-large" always
    failed that check, meaning indexing could never actually call the
    embedding endpoint despite the app starting up without error. Fixed by
    switching to OpenAILikeEmbedding, which does no such validation.
    """
    store = KnowledgeStore()
    model = store.get_embed_model()
    assert model.model_name == store.settings.embed_index_model
    # constructing it must not raise - that was the entire bug
    assert type(model).__name__ == "OpenAILikeEmbedding"


def test_query_embed_model_accepts_voyage_model_name():
    retriever = HybridRetriever()
    model = retriever._get_query_embed_model()
    assert model.model_name == retriever.settings.embed_query_model
    assert type(model).__name__ == "OpenAILikeEmbedding"
