from unittest.mock import patch

from llama_index.core.schema import NodeWithScore, TextNode

from app.config import get_settings
from app.modules.chat.graph import GraphState, generate_node
from app.modules.chat.retrieval import RetrievalResult
from app.modules.chat.service import run_query


def _state(**overrides) -> GraphState:
    state: GraphState = {
        "query": "what is the refund policy?",
        "thread_id": "t1",
        "model_override": None,
        "retrieved_nodes": [
            {"text": "Refunds are processed within 5 business days.", "score": 0.9,
             "file_name": "policy.pdf", "page_number": 1, "drive_file_id": "abc"}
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


def _completion(content: str, finish_reason: str = "stop"):
    message = type("Msg", (), {"content": content})()
    return [type("Choice", (), {"message": message, "finish_reason": finish_reason})()]


def _retrieval(confidence: float, **metadata) -> RetrievalResult:
    node = NodeWithScore(
        node=TextNode(text="Refunds take 5 days.", metadata={"file_name": "policy.pdf", "drive_file_id": "abc"}),
        score=confidence / 100,
    )
    return RetrievalResult(nodes=[node], confidence=confidence, top_score=confidence / 100,
                           query="q", metadata=metadata)


def _run(retrieval: RetrievalResult, *, llm_error: Exception | None = None, answer: str = "Five days [1]"):
    with patch("app.modules.chat.graph.get_retriever") as get_retriever, \
         patch("app.modules.chat.graph.OpenAI") as openai_cls:
        get_retriever.return_value.retrieve.return_value = retrieval
        create = openai_cls.return_value.chat.completions.create
        if llm_error:
            create.side_effect = llm_error
        else:
            create.return_value.choices = _completion(answer)
        return run_query("refund policy?", thread_id="t1"), create


def test_generate_uses_override_model_without_mutating_settings():
    """Regression: the Luna/Sol switch used to mutate the shared Settings singleton and race."""
    settings = get_settings()
    with patch("app.modules.chat.graph.OpenAI") as openai_cls:
        create = openai_cls.return_value.chat.completions.create
        create.return_value.choices = _completion("ok")
        generate_node(_state(model_override=settings.llm_model_upgrade))
        generate_node(_state())
    models = [c.kwargs["model"] for c in create.call_args_list]
    assert models == [settings.llm_model_upgrade, settings.llm_model]
    assert get_settings().llm_model == settings.llm_model


def test_generate_sends_reasoning_params_and_no_sampling_params():
    settings = get_settings()
    with patch("app.modules.chat.graph.OpenAI") as openai_cls:
        create = openai_cls.return_value.chat.completions.create
        create.return_value.choices = _completion("ok")
        generate_node(_state())
    kwargs = create.call_args.kwargs
    assert "temperature" not in kwargs
    assert kwargs["max_tokens"] == settings.llm_max_output_tokens
    assert kwargs["extra_body"] == {"reasoning": {"effort": settings.llm_reasoning_effort}}


def test_empty_completion_is_an_error():
    with patch("app.modules.chat.graph.OpenAI") as openai_cls:
        openai_cls.return_value.chat.completions.create.return_value.choices = _completion("", "length")
        result = generate_node(_state())
    assert "empty completion" in result["error"]
    assert "length" in result["error"]


def test_confident_retrieval_generates_cited_answer():
    result, _ = _run(_retrieval(90.0))
    assert result["action"] == "generate"
    assert result["answer"] == "Five days [1]"
    assert result["citations"][0]["drive_file_id"] == "abc"


def test_low_confidence_escalates_without_llm_call():
    result, create = _run(_retrieval(30.0))
    assert result["action"] == "escalate"
    assert "Low confidence" in result["answer"]
    create.assert_not_called()


def test_generation_failure_escalates_with_reason():
    """Regression: a failed generation ended the graph at generate, so Slack got a bare cc mention."""
    result, _ = _run(_retrieval(90.0), llm_error=RuntimeError("upstream 502"))
    assert result["action"] == "escalate"
    assert "upstream 502" in result["answer"]
    assert result["escalate_to"] == get_settings().escalation_default_tag
    assert result["citations"] == []


def test_rerank_outage_escalates_as_system_error():
    """Regression: a rerank outage was reported as 'low confidence', hiding the real cause."""
    result, create = _run(_retrieval(0.0, rerank_failed=True))
    assert result["action"] == "escalate"
    assert "Rerank service unavailable" in result["answer"]
    create.assert_not_called()
