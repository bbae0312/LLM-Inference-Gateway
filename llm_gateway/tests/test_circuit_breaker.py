import asyncio
import unittest

from llm_gateway.router import (
    AllProvidersUnavailable,
    ProviderRejected,
    ProviderResult,
    ProviderUnavailable,
    Router,
    StreamChunk,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class ScriptedProvider:
    def __init__(self, name, outcomes, *, started=None, release=None):
        self.name = name
        self.outcomes = list(outcomes)
        self.calls = 0
        self.started = started
        self.release = release

    async def generate(self, prompt):
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if self.started and self.calls == 3:
            self.started.set()
            await self.release.wait()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def stream(self, prompt):
        self.calls += 1
        for chunk in self.outcomes:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


class CircuitBreakerTests(unittest.IsolatedAsyncioTestCase):
    def test_default_clock_does_not_require_running_loop(self):
        router = Router(
            (ScriptedProvider("primary", [ProviderResult("ok", "primary")]),),
            circuit_failure_threshold=1,
        )
        self.assertTrue(router.circuit_breaker.allow("primary"))

    async def test_opens_skips_and_allows_one_concurrent_probe(self):
        clock = FakeClock()
        started = asyncio.Event()
        release = asyncio.Event()
        primary = ScriptedProvider(
            "primary",
            [
                ProviderUnavailable("down"),
                ProviderUnavailable("still down"),
                ProviderResult("recovered", "primary"),
            ],
            started=started,
            release=release,
        )
        backup = ScriptedProvider(
            "backup",
            [ProviderResult("fallback", "backup")],
        )
        router = Router(
            (primary, backup),
            attempt_timeout=1,
            circuit_failure_threshold=2,
            circuit_recovery_timeout=10,
            clock=clock,
        )

        self.assertEqual((await router.generate("one")).provider, "backup")
        self.assertEqual((await router.generate("two")).provider, "backup")
        self.assertEqual(primary.calls, 2)

        clock.now = 11
        probe = asyncio.create_task(router.generate("probe"))
        await started.wait()
        self.assertEqual((await router.generate("parallel")).provider, "backup")
        self.assertEqual(primary.calls, 3)

        release.set()
        self.assertEqual((await probe).provider, "primary")
        self.assertEqual(primary.calls, 3)

    async def test_provider_rejection_does_not_open_circuit(self):
        clock = FakeClock()
        primary = ScriptedProvider(
            "primary",
            [ProviderRejected("bad request")],
        )
        router = Router(
            (primary,),
            attempt_timeout=1,
            circuit_failure_threshold=1,
            circuit_recovery_timeout=10,
            clock=clock,
        )

        with self.assertRaises(ProviderRejected):
            await router.generate("invalid")
        self.assertTrue(router.circuit_breaker.allow("primary"))
        self.assertEqual(
            router.circuit_breaker.snapshot()["providers"]["primary"]["failures"],
            0,
        )

    async def test_partial_stream_does_not_retry_and_duplicate_text(self):
        primary = ScriptedProvider(
            "primary",
            [
                StreamChunk("once", "primary", True),
                ProviderUnavailable("connection lost"),
            ],
        )
        backup = ScriptedProvider(
            "backup",
            [StreamChunk("duplicate", "backup", True, done=True)],
        )
        router = Router(
            (primary, backup),
            attempt_timeout=1,
            circuit_failure_threshold=1,
        )

        emitted = []
        with self.assertRaises(AllProvidersUnavailable):
            async for chunk in router.stream("stream"):
                emitted.append(chunk.text)

        self.assertEqual(emitted, ["once"])
        self.assertEqual(backup.calls, 0)


if __name__ == "__main__":
    unittest.main()
