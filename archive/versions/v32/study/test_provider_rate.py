import asyncio
import json

import httpx2
import pytest

from scripts import final_study_transport as transport


def test_retries_and_other_roles_share_pace_and_retry_after(tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr(transport, "perf_counter", lambda: clock[0])
    original_sleep = asyncio.sleep

    async def sleep(delay):
        clock[0] += delay
        await original_sleep(0)

    monkeypatch.setattr(transport.asyncio, "sleep", sleep)
    starts = []

    def answer(request):
        starts.append(clock[0])
        if len(starts) == 1:
            return httpx2.Response(429, headers={"retry-after": "45"}, json={})
        return httpx2.Response(200, json={})

    async def run():
        ledger = transport.UsageLedger(tmp_path / "usage.json", {"luna": (None, None)})
        backend = transport.JournalTransport("luna", httpx2.MockTransport(answer), ledger, 4, 7.5)
        async with httpx2.AsyncClient(transport=backend) as client:
            for i, phase in enumerate(("classification", "repair")):
                folder = tmp_path / str(i)
                folder.mkdir()
                ctx = transport.CURRENT.set({"id": phase, "directory": folder, "ordinal": 0,
                                             "phase": phase, "provider_wait_seconds": 0.})
                try:
                    assert (await client.post("https://example.test/v1/messages", json={})).status_code == 200
                finally:
                    transport.CURRENT.reset(ctx)
    asyncio.run(run())
    assert starts == [0., 45., 52.5]


def test_project_spend_limit_stops_without_a_retry(tmp_path):
    async def run():
        def answer(request):
            return httpx2.Response(429, json={"error": {"code": "project_spend_limit_exceeded"}})

        ledger = transport.UsageLedger(tmp_path / "usage.json", {"luna": (None, None)})
        backend = transport.JournalTransport("luna", httpx2.MockTransport(answer), ledger, 4)
        ctx = transport.CURRENT.set({"id": "test", "directory": tmp_path, "ordinal": 0,
                                     "phase": "classification", "provider_wait_seconds": 0.})
        try:
            async with httpx2.AsyncClient(transport=backend) as client:
                with pytest.raises(transport.ProviderStop):
                    await client.post("https://example.test/v1/chat/completions", json={})
        finally:
            transport.CURRENT.reset(ctx)
        assert ledger.attempts == 1
        assert json.loads((tmp_path / "001-1.response.json").read_text())["status_code"] == 429
    asyncio.run(run())
