import hashlib
import hmac
import time

from app.modules.slack.signature import verify_request, verify_slack_signature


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


def test_verify_request_rejects_stale_timestamp():
    body = b'{"type":"event_callback"}'
    old_ts = str(int(time.time()) - 3600)

    assert verify_request(body=body, timestamp=old_ts, signature=_sign("test-secret", old_ts, body)) is False


def test_verify_request_accepts_fresh_signed_request():
    body = b'{"type":"event_callback"}'
    ts = str(int(time.time()))

    assert verify_request(body=body, timestamp=ts, signature=_sign("test-secret", ts, body)) is True
