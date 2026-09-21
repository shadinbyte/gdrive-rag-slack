from unittest.mock import patch

from app.config import get_settings
from app.modules.chat.graph import GraphState, generate_node


def _base_state(**overrides) -> GraphState:
    state: GraphState = {
        "query": "what is the refund policy?",
        "thread_id": "t1",
        "model_override": None,
        "retrieved_nodes": [
            {
                "text": "Refunds are processed within 5 business days.",
                "score": 0.9,
                "metadata": {"file_name": "policy.pdf", "page_number": 1, "drive_file_id": "abc"},
            }
        ],
        "confidence": 90.0,
        "top_score": 0.9,
        "retrieval_meta": {},
        "action": "generate",
        "answer": "",
        "citations": [],
        "escalate_to": "",
        "error": None,
    }
    state.update(overrides)
    return state


def _mock_openai_client(mock_openai_cls):
    instance = mock_openai_cls.return_value
    instance.chat.completions.create.return_value.choices = [
        type("Choice", (), {"message": type("Msg", (), {"content": "Refunds in 5 days [1]"})()})()
    ]
    return instance


def test_generate_node_uses_default_model_when_no_override():
    settings = get_settings()
    with patch("app.modules.chat.graph.OpenAI") as mock_openai_cls:
        instance = _mock_openai_client(mock_openai_cls)
        generate_node(_base_state(model_override=None))
        used_model = instance.chat.completions.create.call_args.kwargs["model"]
        assert used_model == settings.llm_model


def test_generate_node_uses_override_without_mutating_global_settings():
    """
    Regression test for the fixed concurrency bug: the Luna/Sol choice
    must travel through per-request state, never through a mutation of the
    shared, lru_cache'd Settings singleton (which every concurrent request
    reads from).
    """
    settings = get_settings()
    original_model = settings.llm_model

    with patch("app.modules.chat.graph.OpenAI") as mock_openai_cls:
        instance = _mock_openai_client(mock_openai_cls)
        generate_node(_base_state(model_override=settings.llm_model_upgrade))
        used_model = instance.chat.completions.create.call_args.kwargs["model"]

    assert used_model == settings.llm_model_upgrade
    # The critical assertion: the global singleton must be untouched afterward,
    # so a concurrent request with no override still gets the default model.
    assert settings.llm_model == original_model


def test_generate_node_sends_reasoning_params_and_no_sampling_params():
    # GPT-6 reasoning models reject temperature (Sol) and need a budget that
    # covers hidden reasoning tokens, so the request must carry neither
    # temperature nor the old 1024 cap.
    settings = get_settings()
    with patch("app.modules.chat.graph.OpenAI") as mock_openai_cls:
        instance = _mock_openai_client(mock_openai_cls)
        generate_node(_base_state())
        kwargs = instance.chat.completions.create.call_args.kwargs
    assert "temperature" not in kwargs
    assert kwargs["max_tokens"] == settings.llm_max_output_tokens
    assert kwargs["extra_body"] == {"reasoning": {"effort": settings.llm_reasoning_effort}}


def test_generate_node_escalates_on_empty_completion():
    with patch("app.modules.chat.graph.OpenAI") as mock_openai_cls:
        instance = mock_openai_cls.return_value
        instance.chat.completions.create.return_value.choices = [
            type(
                "Choice",
                (),
                {"finish_reason": "length", "message": type("Msg", (), {"content": ""})()},
            )()
        ]
        result = generate_node(_base_state())
    assert result["action"] == "escalate"
    assert "empty completion" in result["error"]
    assert "length" in result["error"]
