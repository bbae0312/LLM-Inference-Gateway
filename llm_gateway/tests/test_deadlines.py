"""Exercise request budgets independently of an Ollama server."""

import asyncio
import unittest
from unittest.mock import patch

import httpx

from llm_gateway.app import create_app
from llm_gateway.limits import Admission, RequestBudget, RequestExpired
from llm_gateway.router import MockProvider, ProviderResult, Router, StreamChunk


class BlockedProvider:
    name = "blocked"

    def __init__(self):
        self.started = asyncio.Event()
        self.closed = 0

    async def generate(self, prompt):
        if prompt == "fast":
            return ProviderResult("ok", self.name)
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.closed += 1

    async def stream(self, prompt):
        yield StreamChunk("first", self.name, True)
        await self.generate(prompt)


def client(*providers, timeout=0.1, queue_timeout=5):
    router = Router(providers, attempt_timeout=5)
    app = create_app(router, concurrency=1, queue_timeout=queue_timeout,
                     request_timeout=timeout)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                             base_url="http://gateway")


class DeadlineTests(unittest.IsolatedAsyncioTestCase):
    def test_invalid_timeout(self):
        for value in (0, -1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                create_app(request_timeout=value)

    async def test_deadline_is_absolute_across_waits(self):
        budget = RequestBudget(5)
        deadline = budget.deadline
        async with budget.enforce():
            await asyncio.sleep(0)
        self.assertEqual(budget.deadline, deadline)
        with patch.object(budget.loop, "time", return_value=deadline):
            with self.assertRaises(RequestExpired):
                async with budget.enforce():
                    self.fail("expired budget started another operation")

    async def test_stalled_fallback_is_cancelled_and_slot_reused(self):
        stalled = BlockedProvider()
        async with client(MockProvider("down", unavailable=True), stalled) as api:
            response = await api.post("/generate", json={"prompt": "slow"})
            self.assertEqual(response.status_code, 504)
            self.assertEqual(stalled.closed, 1)
            response = await api.post("/generate", json={"prompt": "fast"})
            self.assertEqual(response.status_code, 200)
            m = (await api.get("/metrics")).json()
            self.assertEqual(m["config"]["request_timeout_seconds"], 0.1)
            self.assertEqual((m["deadline_exceeded"], m["succeeded"]), (1, 1))
            self.assertEqual((m["active"], m["waiting"], m["cancelled"]), (0, 0, 0))

    async def test_partial_stream_ends_with_one_error_and_no_fallback(self):
        stalled = BlockedProvider()
        async with client(stalled, MockProvider("backup")) as api:
            response = await api.post("/generate/stream", json={"prompt": "slow"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual([line for line in response.text.splitlines()
                              if line.startswith("event:")], ["event: token", "event: error"])
            self.assertIn('"code": 504', response.text)
            self.assertNotIn("backup", response.text)
            self.assertEqual(stalled.closed, 1)
            m = (await api.get("/metrics")).json()
            self.assertEqual((m["succeeded"], m["deadline_exceeded"], m["active"]), (0, 1, 0))
            follow_up = await api.post("/generate", json={"prompt": "fast"})
            self.assertEqual(follow_up.status_code, 200)
            self.assertEqual(follow_up.json()["provider"], "blocked")

    async def test_queue_uses_the_earlier_timeout(self):
        for request, queue, code in ((0.03, 5, 504), (5, 0.03, 429)):
            gate = Admission(1, 1, queue)
            with self.subTest(code=code), patch("llm_gateway.app.Admission", return_value=gate):
                async with gate.acquire(), client(MockProvider("test"), timeout=request) as api:
                    response = await api.post("/generate", json={"prompt": "queued"})
                    self.assertEqual(response.status_code, code)
                    self.assertEqual(gate.waiting, 0)
                    m = (await api.get("/metrics")).json()
                    self.assertEqual(m["overloaded"], int(code == 429))
                    self.assertEqual(m["deadline_exceeded"], int(code == 504))

    async def test_external_cancellation_is_distinct(self):
        stalled = BlockedProvider()
        async with client(stalled, timeout=5) as api:
            task = asyncio.create_task(api.post("/generate", json={"prompt": "slow"}))
            await asyncio.wait_for(stalled.started.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            m = (await api.get("/metrics")).json()
            self.assertEqual((m["cancelled"], m["deadline_exceeded"], m["active"]), (1, 0, 0))
