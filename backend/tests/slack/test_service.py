from unittest.mock import MagicMock, patch

import pytest

from app.config import get_settings
from app.core.redis_client import get_redis_client
from app.modules.slack import service as slack_service


@pytest.fixture(autouse=True)
def _clean_redis_keys():
    r = get_redis_client()
    yield
    for key in r.scan_iter("slack:dedup:*"):
        r.delete(key)


def test_dedup_flags_second_delivery_of_same_event():
    event_id = "evt_pytest_1"
    get_redis_client().delete(f"slack:dedup:{event_id}")

    assert slack_service.is_duplicate_event(event_id) is False
    assert slack_service.is_duplicate_event(event_id) is True


def test_dedup_distinguishes_different_events():
    get_redis_client().delete("slack:dedup:evt_a", "slack:dedup:evt_b")
    assert slack_service.is_duplicate_event("evt_a") is False
    assert slack_service.is_duplicate_event("evt_b") is False


def test_extract_query_strips_mention_and_sol_trigger():
    event = {"text": "<@BOT1> what is our refund policy? use sol"}
    query, use_sol = slack_service._extract_query(event, bot_user_id="BOT1")
    assert query == "what is our refund policy?"
    assert use_sol is True


@pytest.mark.parametrize(
    "text",
    [
        "<@BOT1> how do we use solar panel credits?",
        "<@BOT1> can we use solutions from the vendor list?",
        "<@BOT1> please use solid references only",
    ],
)
def test_extract_query_sol_trigger_needs_word_boundary(text):
    # Regression: plain substring matching flipped to the expensive model on
    # unrelated words that merely start with "sol".
    query, use_sol = slack_service._extract_query({"text": text}, bot_user_id="BOT1")
    assert use_sol is False
    assert "use sol" in query.lower()


def test_extract_query_sol_trigger_is_case_insensitive_and_stripped():
    event = {"text": "<@BOT1> Summarise the SLA. Use Sol."}
    query, use_sol = slack_service._extract_query(event, bot_user_id="BOT1")
    assert use_sol is True
    assert query == "Summarise the SLA"


def test_extract_query_without_sol_trigger():
    event = {"text": "<@BOT1> what is our refund policy?"}
    query, use_sol = slack_service._extract_query(event, bot_user_id="BOT1")
    assert query == "what is our refund policy?"
    assert use_sol is False


def test_should_handle_filters_bot_echoes_and_subtypes():
    assert slack_service._should_handle({"type": "app_mention", "text": "hi", "bot_id": "B1"}) is False
    assert slack_service._should_handle({"type": "message", "text": "hi", "subtype": "message_changed"}) is False
    assert slack_service._should_handle({"type": "message", "text": ""}) is False
    assert slack_service._should_handle({"type": "app_mention", "text": "hi"}) is True


def test_resolve_mention_uses_mapping_and_falls_back_to_plain_tag(monkeypatch):
    monkeypatch.setenv("ESCALATION_MENTIONS_JSON", '{"@support-team": "<!subteam^S123>"}')
    assert slack_service.resolve_mention("@support-team") == "<!subteam^S123>"
    assert slack_service.resolve_mention("@unmapped-team") == "@unmapped-team"


def test_format_citations_includes_drive_link_and_page():
    citations = [{"index": 1, "file_name": "Policy.pdf", "page_number": 3, "drive_file_id": "xyz"}]
    formatted = slack_service.format_citations(citations)
    assert "Policy.pdf (p.3)" in formatted
    assert "https://drive.google.com/file/d/xyz/view" in formatted


def test_split_for_slack_under_limit_returns_unsplit():
    text = "short answer"
    head, overflow = slack_service.split_for_slack(text)
    assert head == text
    assert overflow is None


def test_split_for_slack_over_limit_splits_with_marker():
    long_text = "word " * 1000
    head, overflow = slack_service.split_for_slack(long_text)
    settings = get_settings()
    assert len(head) <= settings.slack_answer_char_limit + 40
    assert overflow
    assert "continued in thread" in head


def test_process_slack_event_generate_action_posts_and_updates():
    fake_result = {
        "action": "generate",
        "answer": "Refunds are processed within 5 business days.",
        "citations": [{"index": 1, "file_name": "Refund Policy.pdf", "page_number": 2, "drive_file_id": "abc123"}],
        "escalate_to": "",
    }
    with patch("app.modules.slack.service.run_query", return_value=fake_result) as mock_run_query, \
         patch.object(slack_service, "get_slack_client") as mock_client_factory:
        mock_client = MagicMock()
        mock_client.chat_postMessage.return_value = {"ts": "999.111"}
        mock_client_factory.return_value = mock_client

        slack_service.process_slack_event(
            {"type": "app_mention", "text": "<@BOT123> what is the refund policy?", "channel": "C1", "ts": "555.1"},
            bot_user_id="BOT123",
        )

        mock_run_query.assert_called_once()
        kwargs = mock_run_query.call_args.kwargs
        assert kwargs["query"] == "what is the refund policy?"
        assert kwargs["use_sol"] is False

        mock_client.chat_postMessage.assert_called_once()
        mock_client.chat_update.assert_called_once()
        update_text = mock_client.chat_update.call_args.kwargs["text"]
        assert "Refunds are processed" in update_text
        assert "Refund Policy.pdf" in update_text


def test_process_slack_event_escalate_action_includes_mention():
    fake_result = {
        "action": "escalate",
        "answer": "Not confident enough to answer.",
        "escalate_to": "@support-team",
        "citations": [],
    }
    with patch("app.modules.slack.service.run_query", return_value=fake_result), \
         patch.object(slack_service, "get_slack_client") as mock_client_factory:
        mock_client = MagicMock()
        mock_client.chat_postMessage.return_value = {"ts": "1.1"}
        mock_client_factory.return_value = mock_client

        slack_service.process_slack_event(
            {"type": "app_mention", "text": "<@BOT123> unanswerable question", "channel": "C1", "ts": "1.1"},
            bot_user_id="BOT123",
        )

        update_text = mock_client.chat_update.call_args.kwargs["text"]
        assert "@support-team" in update_text


def test_process_slack_event_skips_bot_echo():
    with patch("app.modules.slack.service.run_query") as mock_run_query:
        slack_service.process_slack_event(
            {"type": "message", "text": "I am the bot talking", "bot_id": "B1", "channel": "C1", "ts": "1.1"},
            bot_user_id="BOT123",
        )
        mock_run_query.assert_not_called()
