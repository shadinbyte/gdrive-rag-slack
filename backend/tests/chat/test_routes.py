"""
Concurrency regression test: proves /query offloads its blocking work
(retrieve -> rerank -> generate, all synchronous HTTP calls) to a thread
pool instead of running it inline on the event loop.

Without run_in_threadpool, N concurrent requests each taking T seconds
would serialize to N*T seconds total (every other request stalls behind
whichever one is currently running). With it, they run in parallel and
total wall-clock time stays close to T regardless of N.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import httpx
import pytest

from app.main import app

SIMULATED_DELAY_SECONDS = 0.3
CONCURRENT_REQUESTS = 8


def _fake_slow_run_query(**kwargs):
    time.sleep(SIMULATED_DELAY_SECONDS)  # blocking sleep, standing in for a real blocking HTTP call
    return {"action": "generate", "answer": "ok", "citations": [], "escalate_to": ""}


@pytest.mark.asyncio
async def test_query_endpoint_does_not_block_event_loop_under_concurrency():
    with patch("app.modules.chat.routes.run_query", side_effect=_fake_slow_run_query):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            start = time.perf_counter()
            responses = await asyncio.gather(
                *[client.post("/query", json={"query": f"q{i}"}) for i in range(CONCURRENT_REQUESTS)]
            )
            elapsed = time.perf_counter() - start

    assert all(r.status_code == 200 for r in responses)

    sequential_time = CONCURRENT_REQUESTS * SIMULATED_DELAY_SECONDS
    # Generous threshold (half of fully-sequential time): true parallelism
    # lands near SIMULATED_DELAY_SECONDS regardless of CONCURRENT_REQUESTS;
    # a regression to blocking would land near sequential_time.
    assert elapsed < sequential_time / 2, (
        f"{CONCURRENT_REQUESTS} concurrent requests took {elapsed:.2f}s "
        f"(sequential would be ~{sequential_time:.2f}s) - /query may be "
        "blocking the event loop again; check run_in_threadpool is still wrapping run_query."
    )
