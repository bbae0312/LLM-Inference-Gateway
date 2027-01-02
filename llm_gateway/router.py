"""Model routing with optional per-provider circuit breakers."""
import asyncio
from contextlib import aclosing
import math
from time import monotonic
from dataclasses import dataclass
from typing import Callable, Protocol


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


@dataclass
class _CircuitState:
    failures: int = 0
    opened_at: float | None = None
    probe_in_flight: bool = False


class CircuitBreaker:
    """Keep repeatedly failing providers out of the hot path.

    The breaker is local to one Router process. Once a provider reaches the
    threshold, the recovery window permits exactly one probe.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] | None = None,
    ):
        if (
            failure_threshold < 1
            or not math.isfinite(recovery_timeout)
            or recovery_timeout <= 0
        ):
            raise ValueError(
                "threshold must be positive and recovery timeout must be finite"
            )
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock or monotonic
        self._states: dict[str, _CircuitState] = {}

    def allow(self, provider: str) -> bool:
        state = self._states.setdefault(provider, _CircuitState())
        if state.opened_at is None:
            return True
        if self._clock() - state.opened_at < self.recovery_timeout:
            return False
        if state.probe_in_flight:
            return False
        state.probe_in_flight = True
        return True

    def success(self, provider: str) -> None:
        self._states[provider] = _CircuitState()

    def failure(self, provider: str) -> None:
        state = self._states.setdefault(provider, _CircuitState())
        state.probe_in_flight = False
        state.failures += 1
        if state.failures >= self.failure_threshold:
            state.opened_at = self._clock()

    def snapshot(self) -> dict[str, object]:
        now = self._clock()
        return {
            "enabled": True,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_seconds": self.recovery_timeout,
            "providers": {
                name: {
                    "failures": state.failures,
                    "open": (
                        state.opened_at is not None
                        and now - state.opened_at < self.recovery_timeout
                    ),
                    "probe_in_flight": state.probe_in_flight,
                }
                for name, state in self._states.items()
            },
        }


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
    def __init__(
        self,
        providers: tuple[Provider, ...],
        attempt_timeout: float = 0.5,
        circuit_failure_threshold: int = 0,
        circuit_recovery_timeout: float = 30.0,
        clock: Callable[[], float] | None = None,
    ):
        if not providers or not math.isfinite(attempt_timeout) or attempt_timeout <= 0:
            raise ValueError("a provider and positive timeout are required")
        self.providers = providers
        self.attempt_timeout = attempt_timeout
        self.circuit_breaker = (
            CircuitBreaker(
                circuit_failure_threshold,
                circuit_recovery_timeout,
                clock,
            )
            if circuit_failure_threshold
            else None
        )

    async def generate(self, prompt: str) -> ProviderResult:
        attempted = False
        for provider in self.providers:
            if self.circuit_breaker and not self.circuit_breaker.allow(provider.name):
                continue
            attempted = True
            try:
                result = await asyncio.wait_for(
                    provider.generate(prompt),
                    timeout=self.attempt_timeout,
                )
            except (ProviderUnavailable, TimeoutError):
                if self.circuit_breaker:
                    self.circuit_breaker.failure(provider.name)
                continue
            else:
                if self.circuit_breaker:
                    self.circuit_breaker.success(provider.name)
                return result
        if not attempted:
            raise AllProvidersUnavailable("All providers are circuit-open")
        raise AllProvidersUnavailable()

    async def stream(self, prompt: str):
        loop = asyncio.get_running_loop()
        attempted = False
        for provider in self.providers:
            if self.circuit_breaker and not self.circuit_breaker.allow(provider.name):
                continue
            attempted = True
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
                            raise ProviderUnavailable("Incomplete stream") from None

                        if not chunk.text and not chunk.done:
                            continue

                        emitted = True
                        yield chunk
                        if chunk.done:
                            if self.circuit_breaker:
                                self.circuit_breaker.success(provider.name)
                            return

            except (ProviderUnavailable, TimeoutError):
                if self.circuit_breaker:
                    self.circuit_breaker.failure(provider.name)
                if emitted:
                    raise AllProvidersUnavailable(
                        "Stream interrupted after output"
                    ) from None

        if not attempted:
            raise AllProvidersUnavailable("All providers are circuit-open")
        raise AllProvidersUnavailable()
