import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app.core.rate_limit import client_ip, rate_limit
from app.core.redis_client import get_redis_client


def _request(peer: str = "10.0.0.2", forwarded_for: str | None = None) -> Request:
    headers = [(b"x-forwarded-for", forwarded_for.encode())] if forwarded_for else []
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


@pytest.fixture(autouse=True)
def _clean_keys():
    yield
    r = get_redis_client()
    for key in r.scan_iter("ratelimit:pytest:*"):
        r.delete(key)


def test_client_ip_uses_peer_address_without_trusted_proxy():
    assert client_ip(_request(forwarded_for="1.2.3.4"), trusted_proxy_hops=0) == "10.0.0.2"


def test_client_ip_ignores_forged_entries_behind_one_proxy():
    # The client sent "6.6.6.6" itself; the proxy appended the real address last.
    request = _request(forwarded_for="6.6.6.6, 203.0.113.7")
    assert client_ip(request, trusted_proxy_hops=1) == "203.0.113.7"


def test_client_ip_falls_back_to_peer_when_header_missing():
    assert client_ip(_request(), trusted_proxy_hops=1) == "10.0.0.2"


def test_limit_blocks_after_max_requests():
    dependency = rate_limit("pytest", lambda s: 2)
    request = _request(peer="198.51.100.9")

    dependency(request)
    dependency(request)
    with pytest.raises(HTTPException) as exc:
        dependency(request)
    assert exc.value.status_code == 429


def test_limit_fails_open_when_redis_is_down(monkeypatch):
    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr("app.core.rate_limit.get_redis_client", broken)
    dependency = rate_limit("pytest", lambda s: 0)
    dependency(_request())
