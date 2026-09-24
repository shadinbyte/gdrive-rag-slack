import hashlib
import hmac
import time

from app.modules.documents.channel_token import verify_drive_channel_token
from app.modules.slack.signature import verify_slack_signature


def _sign(secret: str, timestamp: str, body: bytes) -> str:
    basestring = f"v0:{timestamp}:{body.decode('utf-8')}"
    return "v0=" + hmac.new(secret.encode(), basestring.encode(), hashlib.sha256).hexdigest()


def test_valid_slack_signature_accepted():
    secret = "test-secret"
    body = b'{"type":"event_callback"}'
    ts = str(int(time.time()))
    sig = _sign(secret, ts, body)

    assert verify_slack_signature(body=body, timestamp=ts, signature=sig, signing_secret=secret) is True


def test_tampered_body_rejected():
    secret = "test-secret"
    ts = str(int(time.time()))
    sig = _sign(secret, ts, b'{"type":"event_callback"}')

    # signature was computed for a different body
    assert verify_slack_signature(
        body=b'{"type":"tampered"}', timestamp=ts, signature=sig, signing_secret=secret
    ) is False


def test_wrong_secret_rejected():
    ts = str(int(time.time()))
    body = b'{"type":"event_callback"}'
    sig = _sign("correct-secret", ts, body)

    assert verify_slack_signature(
        body=body, timestamp=ts, signature=sig, signing_secret="wrong-secret"
    ) is False


def test_missing_signature_or_secret_rejected():
    assert verify_slack_signature(body=b"x", timestamp="1", signature="", signing_secret="s") is False
    assert verify_slack_signature(body=b"x", timestamp="1", signature="v0=abc", signing_secret="") is False


def test_drive_channel_token_matches():
    assert verify_drive_channel_token("expected-token", "expected-token") is True


def test_drive_channel_token_mismatch():
    assert verify_drive_channel_token("wrong-token", "expected-token") is False


def test_drive_channel_token_missing():
    assert verify_drive_channel_token(None, "expected-token") is False
    assert verify_drive_channel_token("anything", "") is False
