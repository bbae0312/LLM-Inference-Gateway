"""Model routing with a timeout per attempt."""
import asyncio
from contextlib import aclosing
import math
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ProviderResult:
    text: str
    provider: str
    simulated: bool = True
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None



@dataclass(frozen=True)
class StreamChunk:
    text: str
    provider: str
    simulated: bool
    done: bool = False
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ProviderUnavailable(Exception):
    """A transient provider failure eligible for fallback."""


class ProviderRejected(Exception):
    """A non-transient upstream request failure."""


class AllProvidersUnavailable(Exception):
    """No configured provider could serve the request."""


class Provider(Protocol):
    name: str

    async def generate(self, prompt: str) -> ProviderResult: ...


@dataclass
class MockProvider:
    name: str
    delay: float = 0.0
    unavailable: bool = False

    async def generate(self, prompt: str) -> ProviderResult:
        await asyncio.sleep(self.delay)
        if self.unavailable:
            raise ProviderUnavailable(self.name)
        return ProviderResult(f"Mock response to: {prompt}", self.name)



    async def stream(self, prompt: str):
        result = await self.generate(prompt)
        yield StreamChunk(
            text=result.text,
            provider=result.provider,
            simulated=True,
            done=True,
        )


class Router:
    def __init__(self, providers: tuple[Provider, ...], attempt_timeout: float = 0.5):
        if not providers or not math.isfinite(attempt_timeout) or attempt_timeout <= 0:
            raise ValueError("a provider and positive timeout are required")
        self.providers = providers
        self.attempt_timeout = attempt_timeout

    async def generate(self, prompt: str) -> ProviderResult:
        for provider in self.providers:
            try:
                return await asyncio.wait_for(
                    provider.generate(prompt), timeout=self.attempt_timeout
                )
            except (ProviderUnavailable, TimeoutError):
                continue
        raise AllProvidersUnavailable()


    async def stream(self, prompt: str):
        loop = asyncio.get_running_loop()

        for provider in self.providers:
            emitted = False
            deadline = loop.time() + self.attempt_timeout

            try:
                async with aclosing(provider.stream(prompt)) as chunks:
                    while True:
                        remaining = deadline - loop.time()

                        if remaining <= 0:
                            raise TimeoutError()

                        try:
                            chunk = await asyncio.wait_for(
                                anext(chunks),
                                timeout=remaining,
                            )
                        except StopAsyncIteration:
                            raise ProviderUnavailable(
                                "Incomplete stream"
                            ) from None

                        if not chunk.text and not chunk.done:
                            continue

                        emitted = True
                        yield chunk

                        if chunk.done:
                            return

            except (ProviderUnavailable, TimeoutError):
                if emitted:
                    raise AllProvidersUnavailable(
                        "Stream interrupted after output"
                    ) from None

        raise AllProvidersUnavailable()
