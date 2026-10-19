import pytest

from app.modules.documents.channel_token import verify_drive_channel_token


@pytest.mark.parametrize(
    ("received", "expected", "ok"),
    [
        ("expected-token", "expected-token", True),
        ("wrong-token", "expected-token", False),
        (None, "expected-token", False),
        ("anything", "", False),
    ],
)
def test_drive_channel_token(received, expected, ok):
    assert verify_drive_channel_token(received, expected) is ok
