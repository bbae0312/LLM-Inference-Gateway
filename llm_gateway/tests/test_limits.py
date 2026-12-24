import asyncio
import unittest

import httpx

from llm_gateway.app import create_app
from llm_gateway.limits import Admission, Overloaded
from llm_gateway.router import ProviderResult, Router


class HeldProvider:
    name = "held"

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.active = 0
        self.peak = 0

    async def generate(self, prompt):
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.started.set()
        try:
            await self.release.wait()
            return ProviderResult("done", self.name)
        finally:
            self.active -= 1


class LimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_bounded_queue_and_metrics(self):
        provider = HeldProvider()
        app = create_app(Router((provider,), attempt_timeout=5), concurrency=1, queue_size=1,
                         queue_timeout=3)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            async def generate():
                return await client.post("/generate", json={"prompt": "test"})

            first = asyncio.create_task(generate())
            try:
                await asyncio.wait_for(provider.started.wait(), 1)
                second = asyncio.create_task(generate())
                try:
                    async with asyncio.timeout(1):
                        while (await client.get("/metrics")).json()["waiting"] != 1:
                            await asyncio.sleep(0)
                    third = await generate()
                    self.assertEqual(third.status_code, 429)
                finally:
                    provider.release.set()
                    result = await second
                    self.assertEqual(result.status_code, 200)
                self.assertEqual((await first).status_code, 200)
                m = (await client.get("/metrics")).json()
                self.assertEqual((m["requests"], m["succeeded"], m["overloaded"]), (3, 2, 1))
                self.assertEqual((m["active"], m["waiting"], provider.peak), (0, 0, 1))
            finally:
                provider.release.set()
                await first

    async def test_queue_timeout(self):
        admission = Admission(1, 1, 0.01)
        async with admission.acquire():
            with self.assertRaises(Overloaded):
                async with admission.acquire():
                    self.fail("overloaded request acquired a slot")
        self.assertEqual(admission.waiting, 0)
        async with admission.acquire():
            self.assertEqual(admission.active, 1)
        self.assertEqual(admission.active, 0)

    async def test_cancelled_waiter_does_not_leak_capacity(self):
        admission = Admission(1, 1, 1)

        async def queued():
            async with admission.acquire():
                self.fail("cancelled waiter acquired")

        async with admission.acquire():
            task = asyncio.create_task(queued())
            await asyncio.sleep(0)
            self.assertEqual(admission.waiting, 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(admission.waiting, 0)
        async with admission.acquire():
            self.assertEqual(admission.active, 1)


if __name__ == "__main__":
    unittest.main()
