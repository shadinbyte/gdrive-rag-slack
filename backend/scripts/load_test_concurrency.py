"""
Concurrency load test: proves the run_in_threadpool fix in /query actually
prevents one slow request from blocking others on the same event loop.

Standalone version of tests/test_concurrency.py for manual runs with a
configurable request count/delay - not part of the pytest suite.

Usage:
    uv run python scripts/load_test_concurrency.py [num_requests] [delay_seconds]
"""

import asyncio
import os
import sys
import time
from unittest.mock import patch

os.environ.setdefault("OPENROUTER_API_KEY", "test")
os.environ.setdefault("SLACK_SIGNING_SECRET", "test")
os.environ.setdefault("GOOGLE_SERVICE_ACCOUNT_JSON", "/tmp/does-not-exist.json")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")  # isolate concurrency from rate limiting

import httpx

CONCURRENT_REQUESTS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SIMULATED_DELAY_SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5


def _fake_slow_run_query(**kwargs):
    time.sleep(SIMULATED_DELAY_SECONDS)  # blocking sleep - stands in for a real retrieve+rerank+generate call
    return {"action": "generate", "answer": "ok", "citations": [], "escalate_to": ""}


async def main() -> None:
    from app.main import app

    with patch("app.main.run_query", side_effect=_fake_slow_run_query):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            start = time.perf_counter()
            responses = await asyncio.gather(
                *[client.post("/query", json={"query": f"q{i}"}) for i in range(CONCURRENT_REQUESTS)]
            )
            elapsed = time.perf_counter() - start

    assert all(r.status_code == 200 for r in responses), [r.status_code for r in responses]

    sequential_time = CONCURRENT_REQUESTS * SIMULATED_DELAY_SECONDS
    print(f"{CONCURRENT_REQUESTS} concurrent requests x {SIMULATED_DELAY_SECONDS}s each")
    print(f"  Sequential (if event loop were blocked): ~{sequential_time:.1f}s")
    print(f"  Actual elapsed:                          {elapsed:.2f}s")

    if elapsed < sequential_time / 2:
        print("PASS: requests ran in parallel - run_in_threadpool is working correctly.")
    else:
        print("FAIL: requests appear to have serialized - the event loop may be getting blocked.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
