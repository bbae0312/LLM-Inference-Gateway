"""A local inference API with explicit mock and Ollama modes."""
import os
import asyncio
import json
import math
from contextlib import AsyncExitStack, aclosing
from collections import Counter
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .limits import Admission, Overloaded, RequestBudget, RequestExpired
from .metrics import LatencyHistogram
from .ollama import OllamaProvider
from .router import AllProvidersUnavailable, MockProvider, ProviderRejected, Router


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4096)


class GenerateResponse(BaseModel):
    text: str
    provider: str
    simulated: bool
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float
    queue_ms: float


def configured_router():
    mode = os.getenv("GATEWAY_MODE", "mock")
    circuit_failure_threshold = int(os.getenv("GATEWAY_CIRCUIT_FAILURE_THRESHOLD", "0"))
    circuit_recovery_timeout = float(os.getenv("GATEWAY_CIRCUIT_RECOVERY_SECONDS", "30"))
    if mode == "mock":
        return Router(
            (MockProvider("primary"), MockProvider("backup")),
            circuit_failure_threshold=circuit_failure_threshold,
            circuit_recovery_timeout=circuit_recovery_timeout,
        ), mode
    if mode != "ollama":
        raise ValueError("GATEWAY_MODE must be mock or ollama")
    primary = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    fallback = os.getenv("OLLAMA_FALLBACK_MODEL")
    models = [primary]
    if fallback and fallback != primary:
        models.append(fallback)
    providers = tuple(OllamaProvider(model, max_tokens=int(os.getenv("GATEWAY_MAX_TOKENS", "128")))
                      for model in models)
    return Router(
        providers,
        attempt_timeout=float(os.getenv("GATEWAY_ATTEMPT_TIMEOUT", "60")),
        circuit_failure_threshold=circuit_failure_threshold,
        circuit_recovery_timeout=circuit_recovery_timeout,
    ), mode


def create_app(router: Router | None = None, *, concurrency=2, queue_size=8,
               queue_timeout=15.0, request_timeout=None) -> FastAPI:
    if request_timeout is not None and (
        not math.isfinite(request_timeout) or request_timeout <= 0
    ):
        raise ValueError("request_timeout must be finite and positive")
    mode = "custom"
    if router is None:
        router, mode = configured_router()
    admission = Admission(concurrency, queue_size, queue_timeout)
    outcomes = Counter()
    providers = Counter()
    latency = {
        "generate": {key: LatencyHistogram() for key in ("queue_ms", "latency_ms")},
        "stream": {key: LatencyHistogram() for key in ("queue_ms", "latency_ms", "ttft_ms")},
    }

    def record_success(route, provider, **timings):
        # Record once at completion, even after multiple provider attempts.
        outcomes["succeeded"] += 1
        providers[provider] += 1
        for key, value in timings.items():
            if value is not None:
                latency[route][key].observe(value)
        return timings

    app = FastAPI(title="LLM Gateway (local experiment)")

    @app.get("/health")
    async def health():
        return {"status": "ok", "mode": mode}

    @app.get("/metrics")
    async def metrics():
        return {
            "requests": outcomes["received"],
            "succeeded": outcomes["succeeded"],
            "overloaded": outcomes["overloaded"],
            "unavailable": outcomes["unavailable"],
            "rejected": outcomes["rejected"],
            "cancelled": outcomes["cancelled"],
            "deadline_exceeded": outcomes["deadline_exceeded"],
            "active": admission.active,
            "waiting": admission.waiting,
            "providers": dict(providers),
            "success_latency": {
                route: {key: histogram.snapshot() for key, histogram in group.items()}
                for route, group in latency.items()
            },
            "config": {"concurrency": concurrency, "queue_size": queue_size,
                       "queue_timeout_seconds": queue_timeout,
                       "request_timeout_seconds": request_timeout,
                       "attempt_timeout_seconds": router.attempt_timeout,
                       "circuit_breaker": (
                           router.circuit_breaker.snapshot()
                           if router.circuit_breaker
                           else {"enabled": False}
                       ),
                       "providers": [{"name": provider.name,
                                      "max_tokens": getattr(provider, "max_tokens", None)}
                                     for provider in router.providers]},
        }

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(request: GenerateRequest):
        outcomes["received"] += 1
        start = perf_counter()
        try:
            async with RequestBudget(request_timeout).enforce():
                async with admission.acquire() as wait_ms:
                    result = await router.generate(request.prompt)
        except RequestExpired:
            outcomes["deadline_exceeded"] += 1
            raise HTTPException(504, "Request deadline exceeded") from None
        except asyncio.CancelledError:
            outcomes["cancelled"] += 1
            raise
        except Overloaded:
            outcomes["overloaded"] += 1
            raise HTTPException(429, "Gateway at capacity") from None
        except AllProvidersUnavailable:
            outcomes["unavailable"] += 1
            raise HTTPException(503, "No provider available") from None
        except ProviderRejected:
            outcomes["rejected"] += 1
            raise HTTPException(502, "Provider rejected request") from None
        timings = record_success("generate", result.provider, queue_ms=wait_ms,
                                 latency_ms=(perf_counter() - start) * 1000)
        return GenerateResponse(
            text=result.text, provider=result.provider, simulated=result.simulated,
            model=result.model, prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens, **timings,
        )


    @app.post("/generate/stream")
    async def generate_stream(request: GenerateRequest):
        def event(name, data):
            return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        async def events():
            outcomes["received"] += 1
            start = perf_counter()
            first = None
            completed = False

            try:
                budget = RequestBudget(request_timeout)
                async with AsyncExitStack() as stack:
                    async with budget.enforce():
                        wait_ms = await stack.enter_async_context(admission.acquire())
                    async with aclosing(router.stream(request.prompt)) as chunks:
                        while True:
                            # A timeout spanning yield can cancel the ASGI sender.
                            async with budget.enforce():
                                chunk = await anext(chunks, None)
                            if chunk is None:
                                raise AllProvidersUnavailable("Incomplete stream")
                            if chunk.text:
                                if first is None:
                                    first = perf_counter()

                                yield event("token", {
                                    "text": chunk.text,
                                    "provider": chunk.provider,
                                    "simulated": chunk.simulated,
                                })

                            if chunk.done:
                                end = perf_counter()

                                timings = record_success(
                                    "stream", chunk.provider, queue_ms=wait_ms,
                                    latency_ms=(end - start) * 1000,
                                    ttft_ms=(first - start) * 1000 if first is not None else None,
                                )
                                completed = True

                                yield event("done", {
                                    "provider": chunk.provider,
                                    "model": chunk.model,
                                    "simulated": chunk.simulated,
                                    "prompt_tokens": chunk.prompt_tokens,
                                    "completion_tokens": chunk.completion_tokens,
                                    **timings,
                                })
                                return

            except RequestExpired:
                outcomes["deadline_exceeded"] += 1
                yield event("error", {
                    "code": 504,
                    "message": "Request deadline exceeded",
                })

            except Overloaded:
                outcomes["overloaded"] += 1
                yield event("error", {
                    "code": 429,
                    "message": "Gateway at capacity",
                })

            except AllProvidersUnavailable:
                outcomes["unavailable"] += 1
                yield event("error", {
                    "code": 503,
                    "message": "Generation unavailable or interrupted",
                })

            except ProviderRejected:
                outcomes["rejected"] += 1
                yield event("error", {
                    "code": 502,
                    "message": "Provider rejected request",
                })

            except (asyncio.CancelledError, GeneratorExit):
                if not completed:
                    outcomes["cancelled"] += 1
                raise

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app(concurrency=int(os.getenv("GATEWAY_CONCURRENCY", "2")),
                 queue_size=int(os.getenv("GATEWAY_QUEUE_SIZE", "8")),
                 queue_timeout=float(os.getenv("GATEWAY_QUEUE_TIMEOUT", "15")),
                 request_timeout=(float(os.environ["GATEWAY_REQUEST_TIMEOUT"])
                                  if "GATEWAY_REQUEST_TIMEOUT" in os.environ else None))
