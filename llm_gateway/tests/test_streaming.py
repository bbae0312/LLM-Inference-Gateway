import asyncio
import json
import unittest
from contextlib import aclosing

import httpx

from llm_gateway.app import create_app
from llm_gateway.router import (
    Router,
    MockProvider,
    StreamChunk,
    ProviderUnavailable,
    ProviderRejected,
    AllProvidersUnavailable,
)


class ScriptedProvider:
    def __init__(self, name, steps):
        self.name = name
        self.steps = steps
        self.calls = 0
        self.closed = 0

    async def stream(self, prompt):
        self.calls += 1
        try:
            for step in self.steps:
                if isinstance(step, Exception):
                    raise step

                if isinstance(step, float):
                    await asyncio.sleep(step)
                    continue

                yield StreamChunk(
                    text=step,
                    provider=self.name,
                    simulated=True,
                )

            yield StreamChunk(
                text="",
                provider=self.name,
                simulated=True,
                done=True,
            )
        finally:
            self.closed += 1


async def collect(router):
    async with aclosing(router.stream("test")) as stream:
        return [chunk async for chunk in stream]


class StreamingTests(unittest.IsolatedAsyncioTestCase):

    async def test_successful_stream(self):
        provider = ScriptedProvider("primary", ["Hello", " world"])
        chunks = await collect(Router((provider,)))

        self.assertEqual(
            "".join(c.text for c in chunks),
            "Hello world",
        )
        self.assertTrue(chunks[-1].done)
        self.assertEqual(provider.closed, 1)

    async def test_fallback_before_output(self):
        primary = ScriptedProvider(
            "primary", [ProviderUnavailable()]
        )
        backup = ScriptedProvider("backup", ["Recovered"])

        chunks = await collect(Router((primary, backup)))

        self.assertEqual(chunks[0].provider, "backup")
        self.assertEqual(primary.closed, 1)
        self.assertEqual(backup.closed, 1)

    async def test_no_fallback_after_output(self):
        primary = ScriptedProvider(
            "primary", ["Partial", ProviderUnavailable()]
        )
        backup = ScriptedProvider("backup", ["Backup"])

        router = Router((primary, backup))

        async with aclosing(router.stream("test")) as stream:
            first = await anext(stream)
            self.assertEqual(first.text, "Partial")

            with self.assertRaises(AllProvidersUnavailable):
                await anext(stream)

        self.assertEqual(backup.calls, 0)
        self.assertEqual(primary.closed, 1)

    async def test_timeout_before_output(self):
        primary = ScriptedProvider("primary", [1.0])
        backup = ScriptedProvider("backup", ["Recovered"])

        router = Router(
            (primary, backup), attempt_timeout=0.05
        )

        chunks = await collect(router)

        self.assertEqual(chunks[0].provider, "backup")
        self.assertEqual(primary.closed, 1)

    async def test_timeout_after_output(self):
        primary = ScriptedProvider("primary", ["Partial", 1.0])
        backup = ScriptedProvider("backup", ["Backup"])

        router = Router(
            (primary, backup), attempt_timeout=0.05
        )

        with self.assertRaises(AllProvidersUnavailable):
            await collect(router)

        self.assertEqual(backup.calls, 0)
        self.assertEqual(primary.closed, 1)

    async def test_rejection_does_not_fallback(self):
        primary = ScriptedProvider(
            "primary", [ProviderRejected()]
        )
        backup = ScriptedProvider("backup", ["Backup"])

        with self.assertRaises(ProviderRejected):
            await collect(Router((primary, backup)))

        self.assertEqual(backup.calls, 0)

    async def test_close_releases_provider(self):
        provider = ScriptedProvider("primary", ["First", 1.0])

        async with aclosing(
            Router((provider,)).stream("test")
        ) as stream:
            await anext(stream)

        self.assertEqual(provider.closed, 1)

    async def test_cancelled_stream_releases_provider(self):
        provider = ScriptedProvider("primary", [10.0])
        router = Router((provider,), attempt_timeout=20)

        task = asyncio.create_task(collect(router))

        async with asyncio.timeout(1):
            while provider.calls == 0:
                await asyncio.sleep(0)

        task.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(provider.closed, 1)

    async def test_sse_endpoint(self):
        app = create_app(Router((MockProvider("mock"),)))

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway",
        ) as client:
            response = await client.post(
                "/generate/stream",
                json={"prompt": "test"},
            )

            self.assertEqual(response.status_code, 200)
            self.assertIn("text/event-stream",
                          response.headers["content-type"])
            self.assertIn("event: token", response.text)
            self.assertIn("event: done", response.text)

            metrics = (await client.get("/metrics")).json()

            self.assertEqual(metrics["succeeded"], 1)
            self.assertEqual(metrics["active"], 0)
            self.assertEqual(metrics["waiting"], 0)

    async def test_sse_unavailable(self):
        provider = ScriptedProvider(
            "primary", [ProviderUnavailable()]
        )
        app = create_app(Router((provider,)))

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway",
        ) as client:
            response = await client.post(
                "/generate/stream",
                json={"prompt": "test"},
            )

            self.assertIn("event: error", response.text)
            self.assertNotIn("event: done", response.text)

            metrics = (await client.get("/metrics")).json()

            self.assertEqual(metrics["unavailable"], 1)
            self.assertEqual(metrics["active"], 0)


if __name__ == "__main__":
    unittest.main()
